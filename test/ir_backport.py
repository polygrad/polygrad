"""Locked CPU IR reference: PG-DIV-061 upstream rule plus PG-DIV-067 signed C lowering."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


CASES = {"grad_exp2_sum", "exp2_1d", "cross_entropy_nonlast_axis"}
PIN = "6f87158d77f66a36d5f8bbe915170b24e2acabe8"
UPSTREAM = "9972be777071b1a306143e1ca79eb393ba554b26"
SYMBOLIC = Path("tinygrad/uop/symbolic.py")
PIN_SHA256 = "7fcd572df15f36f1b646c2d362be1c763dc31b286868b5e9e2dd107afb968a5b"
BACKPORT_SHA256 = "96f3f4957ce8a08998471441e7be9fcaf0459cdbb0bbb5784f2caa53a442bda2"

SECONDARY = "PG-DIV-061 + PG-DIV-067"
RENDERER = Path("tinygrad/renderer/cstyle.py")
RENDERER_PIN_SHA256 = '280382aa501da70938f54d19bf5295f9b354b9fbbf3b9aa152b6521ecb70ca82'
SIGNED_RENDERER_SHA256 = '2745a78b6a874c302fe64f5e30761721833779101ccdf26e1d516a3b28f405bf'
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
  return UOp(x.op, wide, tuple(s.cast(wide) for s in x.src), x.arg).cast(x.dtype)

pg_signed_c = PatternMatcher([
  (UPat((Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.MULACC), dtype=dtypes.sints, name="x"), pg_signed_arithmetic),
])

"""


def require_approval(register):
    rows = [entry for entry in register["entries"] if entry["id"] == "PG-DIV-061"]
    if (register["schema_version"] != 1 or register["reference"]["commit"] != PIN or len(rows) != 1
            or rows[0]["status"] != "approved" or rows[0]["kind"] != "upstream_backport"
            or "codegen" not in rows[0]["stages"] or UPSTREAM not in rows[0]["upstream_commits"]):
        raise ValueError("PG-DIV-061 lacks codegen approval for the locked pin and upstream rule")
    signed = [entry for entry in register["entries"] if entry["id"] == "PG-DIV-067"]
    if (len(signed) != 1 or signed[0]["status"] != "approved"
            or not {"codegen", "renderer-source"} <= set(signed[0]["stages"])):
        raise ValueError("PG-DIV-067 lacks codegen approval for signed C lowering")


def backport_symbolic(source):
    if hashlib.sha256(source).hexdigest() != PIN_SHA256:
        raise ValueError("PG-DIV-061 pinned symbolic.py hash mismatch")
    start = source.index(b"  # x*0 -> 0 or 0*x -> 0\n")
    end = source.index(b"  # *** cast/bitcast ***\n", start)
    rule = b'  (UPat.var("x", dtypes.ints+(dtypes.weakint,dtypes.bool)) * 0, lambda x: x.const_like(0)),\n'
    patched = source[:start] + rule + source[end:]
    if hashlib.sha256(patched).hexdigest() != BACKPORT_SHA256:
        raise ValueError("PG-DIV-061 secondary symbolic.py hash mismatch")
    return patched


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
        path = Path(tmp) / SYMBOLIC
        path.write_bytes(backport_symbolic(path.read_bytes()))
        renderer = Path(tmp) / RENDERER
        renderer.write_bytes(apply_signed_renderer(renderer.read_bytes()))
        # Tinygrad writes DEBUG diagnostics to stdout, including at shutdown.
        output = Path(tmp) / "reports.json"
        command = [sys.executable, str(driver), "--emit-reference-ir", tmp, str(output),
                   "opt" if optimize else "no-opt", *cases]
        subprocess.run(command, check=True)
        return json.loads(output.read_text())
