"""Negative controls for the exact-IR gate. Use the same runner as the gate."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest.mock import patch

import ir_backport
import test_tinygrad_parity as parity


class TestBackportIR(unittest.TestCase):
    def test_exact_pin_in_scoped_case_never_uses_secondary(self):
        case = "exp2_1d"
        builder = parity.CASES[case]
        report = parity.extract_tinygrad_kernels(parity.schedule_tinygrad_case(builder))
        report["data"] = parity.evaluate_tinygrad_case(builder)
        argv = ["parity", "--runner", str(parity.ROOT / "build/polygrad_parity_runner"), "--mode", "full", case]
        with (patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()),
              patch.object(parity, "run_polygrad_case", return_value=report),
              patch.object(ir_backport, "reference_reports") as secondary):
            self.assertEqual(parity.main(), 0)
        secondary.assert_not_called()

    def test_unrelated_opcode_and_bad_values_still_fail(self):
        run = parity.run_polygrad_case
        register = json.loads((parity.ROOT / "test/fixtures/parity_divergences.json").read_text())
        scoped = ir_backport.reference_reports(parity.TG_ROOT, parity.ROOT / "test/test_tinygrad_parity.py",
                                               register, ["exp2_1d"], True)["exp2_1d"]

        def corrupt(runner, case, *args, **kwargs):
            report = run(runner, case, *args, **kwargs)
            if case == "grad_exp2_sum":
                report["data"][0] += 1
            elif case in {"vecadd", "exp2_1d"}:
                # Isolate a wrong opcode even if the primary and secondary
                # controls currently have different instruction counts.
                if case == "exp2_1d":
                    report.update(scoped)
                # Preserve the op count and every structural field.
                ops = report["kernels"][0]["ops"]
                ops[ops.index("ADD")] = "SUB"
            return report

        argv = ["parity", "--runner", str(parity.ROOT / "build/polygrad_parity_runner"),
                "--mode", "full", "neg_1d", "vecadd", "grad_exp2_sum", "exp2_1d"]
        output = io.StringIO()
        with (patch.object(sys, "argv", argv), contextlib.redirect_stdout(output), patch.dict(os.environ, DEBUG="2"),
              patch.object(parity, "run_polygrad_case", side_effect=corrupt),
              patch.object(ir_backport, "reference_reports", wraps=ir_backport.reference_reports) as secondary):
            self.assertEqual(parity.main(), 1)
        secondary.assert_called_once()
        self.assertEqual(secondary.call_args.args[-2:], (["exp2_1d"], True))
        self.assertIn("vecadd: kernel 0 first op mismatch", output.getvalue())
        self.assertIn("exp2_1d: PG-DIV-067 secondary: kernel 0 first op mismatch", output.getvalue())
        self.assertIn("grad_exp2_sum: first mismatch at index", output.getvalue())

    def test_registry_must_approve_exact_stage_and_abi(self):
        registry = (parity.ROOT / "test/fixtures/parity_divergences.json").read_text()
        for field, value in (("status", "open_debt"), ("stages", ["value"]), ("stages", ["codegen"]), ("stages", ["renderer-source"])):
            with self.subTest(field=field):
                register = json.loads(registry)
                row = next(r for r in register["entries"] if r["id"] == "PG-DIV-135")
                row[field] = value
                with self.assertRaisesRegex(ValueError, "lacks codegen approval"):
                    ir_backport.require_approval(register)
        register = json.loads(registry)
        register["reference"]["commit"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "locked pin"):
            ir_backport.require_approval(register)

    def test_signed_lowering_requires_its_own_approval_and_scope(self):
        registry = (parity.ROOT / "test/fixtures/parity_divergences.json").read_text()
        for field, value in (("status", "open_debt"), ("stages", ["value"]),
                             ("stages", ["codegen"]), ("stages", ["renderer-source"])):
            with self.subTest(signed_field=field, value=value):
                register = json.loads(registry)
                row = next(r for r in register["entries"] if r["id"] == "PG-DIV-067")
                row[field] = value
                with self.assertRaisesRegex(ValueError, "PG-DIV-067 lacks codegen approval"):
                    ir_backport.require_approval(register)
        register = json.loads(registry)
        register["entries"] = [r for r in register["entries"] if r["id"] != "PG-DIV-067"]
        with self.assertRaisesRegex(ValueError, "PG-DIV-067 lacks codegen approval"):
            ir_backport.require_approval(register)
        with self.assertRaisesRegex(ValueError, "outside.*exact-IR scope"):
            ir_backport.reference_reports(parity.TG_ROOT, parity.ROOT / "test/test_tinygrad_parity.py",
                                          json.loads(registry), ["vecadd"], True)

    def test_source_and_transformed_hashes_are_locked(self):
        renderer = (parity.TG_ROOT / ir_backport.RENDERER).read_bytes()
        with self.assertRaisesRegex(ValueError, "pinned cstyle.py hash"):
            ir_backport.apply_signed_renderer(renderer + b"\n")
        with patch.object(ir_backport, "SIGNED_RENDERER_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "secondary cstyle.py hash"):
                ir_backport.apply_signed_renderer(renderer)

    def test_argument_packing_cannot_change_arithmetic(self):
        renderer = parity.ClangRenderer(parity._cpu_target())
        linear = parity.CASES["vecadd"]()[0].schedule_linear()
        ast, = (c.src[0] for c in linear.src if c.src[0].op is parity.Ops.SINK)
        stock = parity.to_program(ast, renderer)
        direct = ir_backport.before_packing(ast, renderer, stock)
        self.assertIn("REFPARAM", parity._program_linear_ops(stock))
        self.assertNotIn("REFPARAM", parity._program_linear_ops(direct))
        with patch("tinygrad.codegen.pack_args", return_value=direct.src[0]):
            with self.assertRaisesRegex(ValueError, "repacking"):
                ir_backport.before_packing(ast, renderer, stock)

    def test_truncated_reference_cannot_match(self):
        report = {"n_kernels": 1, "kernels": [{"ops": ["ADD"]}]}
        truncated = {"n_kernels": 1, "kernels": []}
        for left, right in ((report, truncated), (truncated, report)):
            self.assertFalse(parity.compare_kernel_reports(left, right)[0])


if __name__ == "__main__":
    unittest.main()
