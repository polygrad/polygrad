"""Exact CPU codegen reference for the multiply-by-zero rule in PG-DIV-061."""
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


def require_approval(register):
    rows = [entry for entry in register["entries"] if entry["id"] == "PG-DIV-061"]
    if (register["schema_version"] != 1 or register["reference"]["commit"] != PIN or len(rows) != 1
            or rows[0]["status"] != "approved" or rows[0]["kind"] != "upstream_backport"
            or "codegen" not in rows[0]["stages"] or UPSTREAM not in rows[0]["upstream_commits"]):
        raise ValueError("PG-DIV-061 lacks codegen approval for the locked pin and upstream rule")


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


def require_pin(pin_root, revision):
    git = ["git", "-C", str(pin_root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--", "tinygrad"], text=True)
    if head != revision or dirty:
        raise ValueError(f"exact CPU IR requires clean tinygrad {revision}, found {head}\n{dirty}".rstrip())


def reference_reports(pin_root, driver, register, cases, optimize):
    if not cases or not set(cases) <= CASES:
        raise ValueError("case outside the PG-DIV-061 exact-IR scope")
    require_approval(register)
    # Export the immutable tree so the secondary has neither primary bytecode
    # nor other local files. Run the same case builders in a fresh interpreter.
    archive = subprocess.check_output(["git", "-C", str(pin_root), "archive", "--format=zip", PIN, "tinygrad"])
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
            snapshot.extractall(tmp)
        path = Path(tmp) / SYMBOLIC
        path.write_bytes(backport_symbolic(path.read_bytes()))
        # Tinygrad writes DEBUG diagnostics to stdout, including at shutdown.
        output = Path(tmp) / "reports.json"
        command = [sys.executable, str(driver), "--emit-reference-ir", tmp, str(output),
                   "opt" if optimize else "no-opt", *cases]
        subprocess.run(command, check=True)
        return json.loads(output.read_text())
