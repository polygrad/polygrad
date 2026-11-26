"""Exercise additive ABI changes without requiring two Polygrad checkouts."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from bench_cpu_tiles import common_bindings


class TestCommonBindings(unittest.TestCase):
    def test_select_one_package_for_both_libraries(self):
        with tempfile.TemporaryDirectory() as work:
            libraries = []
            for name, symbols in (("parent", ["old"]), ("head", ["old", "added"])):
                root = Path(work) / name
                package = root / "py/polygrad"
                package.mkdir(parents=True)
                library = root / "build/libpolygrad.so"
                library.parent.mkdir()
                code = "\n".join(f"int {s}(void) {{ return 1; }}" for s in symbols)
                subprocess.run([*shlex.split(os.getenv("CC", "cc")), "-shared", "-fPIC", "-x", "c",
                                "-", "-o", str(library)], input=code, text=True, check=True)
                (package / "__init__.py").write_text(
                    "import ctypes, os\nfrom types import SimpleNamespace\n"
                    "lib = ctypes.CDLL(os.environ['POLY_LIB'])\n"
                    f"lib.{symbols[-1]}\n_ffi = SimpleNamespace(get_lib=lambda: lib)\n")
                libraries.append(library)

            args = SimpleNamespace(baseline=libraries[0], candidate=libraries[1], pythonpath=None)
            parent_bindings = Path(work) / "parent/py"
            self.assertEqual(common_bindings(args, os.environ), parent_bindings)
            args.baseline, args.candidate = args.candidate, args.baseline
            self.assertEqual(common_bindings(args, os.environ), parent_bindings)
            args.pythonpath = Path(work) / "head/py"
            with self.assertRaisesRegex(ValueError, "undefined symbol: added"):
                common_bindings(args, os.environ)


if __name__ == "__main__":
    unittest.main()
