#!/usr/bin/env python3
"""Compare executable model compatibility artifacts against pinned Tinygrad."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "compare_tensor_graphs", ROOT / "test" / "compare_tensor_graphs.py"
)
graph_compare = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(graph_compare)


def compare_values(name, tinygrad, polygrad, findings):
    if isinstance(tinygrad, dict):
        if set(tinygrad) != set(polygrad):
            findings.append(f"{name}: keys differ")
            return
        for key in sorted(tinygrad):
            compare_values(f"{name}.{key}", tinygrad[key], polygrad[key], findings)
        return
    ta, pa = np.asarray(tinygrad), np.asarray(polygrad)
    if ta.shape != pa.shape:
        findings.append(f"{name}: shape {ta.shape} != {pa.shape}")
    elif ta.dtype.kind not in "iufc" or pa.dtype.kind not in "iufc":
        if not np.array_equal(ta, pa):
            findings.append(f"{name}: differs")
    elif not np.isfinite(ta).all() or not np.isfinite(pa).all():
        findings.append(f"{name}: non-finite value")
    elif not np.allclose(ta, pa, rtol=1e-5, atol=1e-6):
        findings.append(
            f"{name}: max_abs={float(np.max(np.abs(ta-pa)))}"
            if ta.size else f"{name}: differs"
        )


def compare_case(name, tc, pc, entries):
    findings = []
    for field in ("surface", "state_names", "state_shapes", "jit_count"):
        if tc[field] != pc[field]:
            findings.append(f"{field}: differs")
    graph_findings = graph_compare.compare_graph(name, tc["forward_graph"], pc["forward_graph"])
    reviewed = graph_compare.reviewed_graph_pair(
        entries, name, "graph", tc["forward_graph"], pc["forward_graph"]
    )
    # Only the exact reviewed topology pair is allowed; values remain checked.
    if not reviewed:
        findings.extend(f"forward_graph:{row['kind']}:{row['path']}" for row in graph_findings)
    for field in ("forward", "loss", "grads", "updated", "jit"):
        compare_values(field, tc[field], pc[field], findings)
    result = {"passed": not findings, "findings": findings}
    if graph_findings and reviewed:
        result["graph_divergence"] = reviewed
    return result


def compare_uops(reference, candidate, entries):
    if not reference or not candidate or reference.keys() != candidate.keys():
        raise RuntimeError("UOp contract sets differ")
    reviewed = {}
    for name, graph in reference.items():
        if graph == candidate[name]:
            continue
        entry = graph_compare.reviewed_graph_pair(entries, f"uop.{name}", "tensor", graph, candidate[name])
        if not entry:
            raise RuntimeError(f"UOp contracts differ: {name}")
        reviewed[name] = entry
    return reviewed


def public_inventory(reference, candidate):
    # A wider signature may accept all reference calls. Keep the inventory
    # separate from both the explicit signature checks and runtime comparisons.
    common = reference.keys() & candidate.keys()
    return {
        "missing": sorted(reference.keys() - candidate.keys()),
        "polygrad_only": sorted(candidate.keys() - reference.keys()),
        "different": {k: {"tinygrad": reference[k], "polygrad": candidate[k]}
                      for k in sorted(common) if reference[k] != candidate[k]},
        "same_signature": sorted(k for k in common if reference[k] == candidate[k] and reference[k].startswith("(")),
        "shared_attributes": sorted(k for k in common if reference[k] == candidate[k] == "attribute"),
        "uninspectable": sorted(k for k in common if reference[k] == candidate[k] == "uninspectable"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tinygrad")
    parser.add_argument("polygrad")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tg = json.loads(Path(args.tinygrad).read_text())
    pg = json.loads(Path(args.polygrad).read_text())
    commit = subprocess.run(
        ["git", "-C", ROOT / "references" / "tinygrad_latest", "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if tg["reference_commit"] != commit or pg["reference_commit"] != commit:
        raise RuntimeError("stale compatibility source lock")
    if tg["schema_version"] != 1 or pg["schema_version"] != 1:
        raise RuntimeError("unsupported compatibility artifact schema")
    if set(tg["cases"]) != set(pg["cases"]):
        raise RuntimeError("compatibility case sets differ")
    if not tg.get("signatures") or not pg.get("signatures"):
        raise RuntimeError("missing public API signatures")
    mismatches = []
    for name in sorted(tg["signatures"].keys() | pg["signatures"].keys()):
        expected, actual = tg["signatures"].get(name), pg["signatures"].get(name)
        if expected != actual:
            mismatches.append(f"{name}: tinygrad {expected}, polygrad {actual}")
    if mismatches:
        raise RuntimeError("public API signatures differ\n" + "\n".join(mismatches))
    entries = graph_compare.validate_register(
        graph_compare.load(ROOT / "test/fixtures/parity_divergences.json"),
        ROOT / "references/tinygrad_latest",
    )

    reviewed = compare_uops(tg.get("uop_contracts"), pg.get("uop_contracts"), entries)
    report = {"schema_version": 1, "reference_commit": commit, "cases": {},
              "matching_signatures": len(tg["signatures"]),
              "tensor_api": public_inventory(tg["tensor_api"], pg["tensor_api"]),
              "matching_uop_contracts": len(tg["uop_contracts"]) - len(reviewed),
              "uop_divergences": reviewed,
              "uop_api": public_inventory(tg["uop_api"], pg["uop_api"]),
              "summary": {"pass": 0, "fail": 0}}
    for name in sorted(tg["cases"]):
        result = compare_case(name, tg["cases"][name], pg["cases"][name], entries)
        report["cases"][name] = result
        report["summary"]["pass" if result["passed"] else "fail"] += 1

    Path(args.output).write_text(json.dumps(report, sort_keys=True) + "\n")
    print(f"matching public API signatures: {report['matching_signatures']}")
    print(f"tinygrad compatibility: {report['summary']['pass']} pass, "
          f"{report['summary']['fail']} fail")
    if report["summary"]["fail"]:
        name = next(name for name, row in report["cases"].items() if not row["passed"])
        print(f"first failure: {name}: {report['cases'][name]['findings'][0]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
