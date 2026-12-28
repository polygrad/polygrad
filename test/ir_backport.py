"""Locked CPU IR reference: C argument packing and signed C lowering."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


CASES = {"grad_exp2_sum", "exp2_1d", "cross_entropy_nonlast_axis"}
PIN = "c93099d08dd844e304a6aceeaf74ef57faa5d2ed"
SECONDARY = "PG-DIV-067"
RENDERER = Path("tinygrad/renderer/cstyle.py")
RENDERER_PIN_SHA256 = '94cb5f11f5944ee1304f6144aa5e97421839c4d75d50889441eeb66b74e372a2'
SIGNED_RENDERER_SHA256 = 'eed1e9a4b4a58a868b65b92cd78d72a9e0784a80c287d4bf84ded3fe222c6762'
SIGNED_RENDERER = b"""# Polygrad PG-DIV-067: explicit fixed-width signed C arithmetic. This is an
# approved local contract, not an upstream backport. Only Clang uses this
# matcher in the scoped composite CPU reference.
def pg_signed_arithmetic(x: UOp):
  direct = x.op in (Ops.ADD, Ops.SUB, Ops.MUL)
  if x.op is Ops.SHL:
    direct = x.src[0].vmin >= 0 and 0 <= x.src[1].vmin == x.src[1].vmax < x.dtype.bitsize
  # Validate raw/declared bounds anywhere in the ancestry. The pin retains
  # mathematical bounds for computed unsigned nodes; those are normalized
  # typed values, unlike raw constants or declared source/range bounds.
  sources = (Ops.CONST, Ops.PARAM, Ops.BUFFER, Ops.RANGE, Ops.SPECIAL)
  valid = all(not s.overflows(s.dtype) for s in x.backward_slice
              if s.op in sources and s.dtype in dtypes.ints+(dtypes.bool,))
  if direct and valid and not x.overflows(x.dtype): return None
  wide = dtypes.ulong if x.dtype == dtypes.long else dtypes.uint
  return x.replace(src=tuple(s.cast(wide) for s in x.src)).cast(x.dtype)

pg_signed_c = PatternMatcher([
  (UPat((Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.MULACC), dtype=dtypes.sints, name="x"), pg_signed_arithmetic),
])

"""


def require_abi(register):
    if register["schema_version"] != 1 or register["reference"]["commit"] != PIN:
        raise ValueError("wrong locked pin for CPU IR")
    rows = [e for e in register["entries"] if e["id"] == "PG-DIV-135"]
    if len(rows) != 1 or rows[0]["status"] != "approved" or not {"codegen", "renderer-source"} <= set(rows[0]["stages"]):
        raise ValueError("PG-DIV-135 lacks codegen approval for CPU argument packing")


def before_packing(ast, renderer, stock):
    """Compare the same program before the renderer-specific argument loads."""
    from tinygrad.codegen import do_to_program, pack_args
    from tinygrad.renderer.cstyle import ClangRenderer
    if type(renderer) is not ClangRenderer or not renderer.packed_args:
        raise ValueError("expected the pinned Clang calling convention")
    # to_program's cache key omits packed_args. Do not mix the two programs.
    direct = copy.copy(renderer)
    direct.packed_args = False
    program = do_to_program(ast, direct)
    if program.arg != stock.arg or pack_args(program.src[0], program.arg.params) is not stock.src[0]:
        raise ValueError("repacking the pre-ABI kernel did not reproduce stock Tinygrad")
    return program


def require_approval(register):
    require_abi(register)
    signed = [entry for entry in register["entries"] if entry["id"] == "PG-DIV-067"]
    if (len(signed) != 1 or signed[0]["status"] != "approved"
            or not {"codegen", "renderer-source"} <= set(signed[0]["stages"])):
        raise ValueError("PG-DIV-067 lacks codegen approval for signed C lowering")


def apply_signed_renderer(source):
    if hashlib.sha256(source).hexdigest() != RENDERER_PIN_SHA256:
        raise ValueError("PG-DIV-067 pinned cstyle.py hash mismatch")
    anchor = b"class ClangRenderer(CStyleLanguage):\n"
    patched = source.replace(anchor, SIGNED_RENDERER + anchor, 1)
    start = patched.index(anchor)
    patched = patched[:start] + patched[start:].replace(
        b"  extra_matcher = PatternMatcher([", b"  extra_matcher = pg_signed_c + PatternMatcher([", 1)
    if hashlib.sha256(patched).hexdigest() != SIGNED_RENDERER_SHA256:
        raise ValueError("PG-DIV-067 secondary cstyle.py hash mismatch")
    return patched


def require_pin(pin_root, revision):
    git = ["git", "-C", str(pin_root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--", "tinygrad"], text=True)
    if head != revision or dirty:
        raise ValueError(f"exact CPU IR requires clean tinygrad {revision}, found {head}\n{dirty}".rstrip())


def reference_reports(pin_root, driver, register, cases, optimize):
    if not cases or not set(cases) <= CASES:
        raise ValueError(f"case outside the {SECONDARY} exact-IR scope")
    require_approval(register)
    # Export the immutable tree so the secondary has neither primary bytecode
    # nor other local files. Run the same case builders in a fresh interpreter.
    archive = subprocess.check_output(["git", "-C", str(pin_root), "archive", "--format=zip", PIN, "tinygrad"])
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
            snapshot.extractall(tmp)
        renderer = Path(tmp) / RENDERER
        renderer.write_bytes(apply_signed_renderer(renderer.read_bytes()))
        # Tinygrad writes DEBUG diagnostics to stdout, including at shutdown.
        output = Path(tmp) / "reports.json"
        command = [sys.executable, str(driver), "--emit-reference-ir", tmp, str(output),
                   "opt" if optimize else "no-opt", *cases]
        subprocess.run(command, check=True)
        return json.loads(output.read_text())
