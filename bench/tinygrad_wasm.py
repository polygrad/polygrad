"""Audit Tinygrad's C export names before timing Wasm. See bench/README.md."""
from collections import defaultdict
import json
import re
from unittest.mock import patch


def distinct_symbols(statements, sources):
    """Match each call to the body rendered for it, preserving identical repeats."""
    reserved = {name for name, *_ in statements}
    variants = defaultdict(dict)
    functions, calls = {}, []
    for (name, *args), source in zip(statements, sources, strict=True):
        bodies = variants[name]
        if source not in bodies:
            symbol = name
            if bodies:
                suffix = len(bodies)
                while (symbol := f"{name}_{suffix}") in reserved:
                    suffix += 1
                reserved.add(symbol)
            # Tinygrad emits one C function per program. Fail on unfamiliar output.
            code, count = re.subn(r"\b" + re.escape(name) + r"(?=\s*\()", symbol, source)
            if count != 1:
                raise RuntimeError(f"expected exactly one definition for {name}")
            functions[symbol] = code
            bodies[source] = symbol
        calls.append((bodies[source], *args))
    return functions, calls, {n: list(v.values()) for n, v in variants.items() if len(v) > 1}


def export_wasm(model, inputs, folder, *, distinct):
    from extra import export_model as exporter

    # compile_net indexes functions by name and loses earlier definitions on
    # collisions. Observe each original program in this isolated worker only.
    render, emit = exporter.to_program, exporter.export_model_clang
    sources, collisions = [], {}

    def record(*args, **kwargs):
        program = render(*args, **kwargs)
        sources.append(program.src[2].arg)
        return program

    def audit(functions, statements, *args, **kwargs):
        raw = emit(functions, statements, *args, **kwargs)
        unique, calls, names = distinct_symbols(statements, sources)
        if not names:
            if unique != functions:
                raise RuntimeError("export disagrees with rendered programs")
            return raw
        collisions.update(names)
        (folder / "upstream.c").write_text(raw[0])
        (folder / "collisions.json").write_text(json.dumps(names, indent=2))
        if not distinct:
            raise RuntimeError(f"Tinygrad export reused symbols for different bodies: {names}")
        return emit(unique, calls, *args, **kwargs)

    with patch.object(exporter, "to_program", record), patch.object(exporter, "export_model_clang", audit):
        source, _ = exporter.export_model(model, "wasm", *inputs)
    if not sources:
        raise RuntimeError("no Tinygrad programs captured")
    return source, collisions
