"""Contract checks for the renderer diagnostic. No optional framework install required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import bench_renderers as bench
from tinygrad_wasm import distinct_symbols


class RendererTests(unittest.TestCase):
    def test_export_name_collisions_keep_each_body_and_call(self):
        x, y = "void r(int a) { f(a); }", "void r(int a) { g(a); }"
        z = "void r_1(int a) {}"
        calls = [(name, [i], None, None) for i, name in enumerate(("r", "r", "r_1", "r", "r"))]
        functions, resolved, changes = distinct_symbols(calls, [x, y, z, y, x])
        self.assertEqual(functions, {"r": x, "r_2": y.replace("r(", "r_2("), "r_1": z})
        self.assertEqual([c[0] for c in resolved], ["r", "r_2", "r_1", "r_2", "r"])
        self.assertEqual([c[1:] for c in resolved], [c[1:] for c in calls])
        self.assertEqual(changes, {"r": ["r", "r_2"]})
        with self.assertRaises(ValueError):
            distinct_symbols(calls, [x])
        with self.assertRaises(RuntimeError):
            distinct_symbols(calls[:1], [z])

    def test_all_workloads_detect_stale_replays(self):
        for case, shapes in bench.SHAPES.items():
            with self.subTest(case=case):
                first, second = bench.fixtures(case)
                for inputs, ref in (first, second):
                    self.assertEqual([x.shape for x in inputs], shapes)
                    self.assertTrue(all(x.dtype == np.float32 for x in inputs))
                    self.assertEqual(ref.dtype, np.float64)
                    bench.check(ref.astype(np.float32), ref)
                with self.assertRaises(AssertionError):
                    bench.check(first[1].astype(np.float32), second[1])

    def test_custom_controls_have_identical_inputs_and_oracles(self):
        for a, b in (("muladd", "custom"), ("rmsnorm", "rms_custom")):
            for (xs, ref), (ys, other) in zip(bench.fixtures(a), bench.fixtures(b), strict=True):
                for x, y in zip(xs, ys, strict=True):
                    np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(ref, other)

    def test_invalid_outputs(self):
        ref = np.ones(2, dtype=np.float64)
        for actual in (ref, np.ones((1, 2), np.float32), np.array([1., np.nan], np.float32),
                       np.array([np.inf, 1.], np.float32)):
            with self.assertRaises(ValueError):
                bench.check(actual, ref)

    def test_reports_failed_worker_and_reverses_order(self):
        def run_one(args, name, case, folder):
            if name == "pg-x86":
                raise RuntimeError("no x86")
            return dict(median_us=3, scope="python_jit", max_abs_err=0)

        with tempfile.TemporaryDirectory(dir=bench.ROOT / "temp") as tmp:
            out = Path(tmp) / "run"
            argv = ["bench_renderers.py", "--output", str(out), "--pairs", "2", "--case", "tail",
                    "--backend", "pg-x86", "--backend", "pg-clang"]
            with patch.object(bench.sys, "argv", argv), patch.object(bench, "run_one", run_one), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bench.main(), 1)
            rows = json.loads((out / "report.json").read_text())["rows"]
            self.assertEqual([r["backend"] for r in rows], ["pg-x86", "pg-clang", "pg-clang", "pg-x86"])
            self.assertEqual([r.get("error") for r in rows], ["no x86", None, None, "no x86"])


if __name__ == "__main__":
    unittest.main()
