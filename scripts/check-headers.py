#!/usr/bin/env python3
"""Check C/C++ header usability and the core -> FFI dependency boundary."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ("polygrad.h", "tensor.h", "frontend.h", "model.h", "nn/nn.h", "nn/optim.h", "models/layers.h", "models/models.h", "models/transformer.h")
OWNERS = ("core.h", "mixin/elementwise.h", "mixin/movement.h", "mixin/creation.h",
          "mixin/composite.h", "mixin/gradient.h", "uop/ops.h", "placer.h", "device.h", "engine/jit.h",
          "engine/schedule.h", "engine/realize.h", "schedule/schedule.h",
          "models/mlp.h", "models/gpt2.h", "models/qwen3.h",
          "models/hf_loader.h", "loaders/gguf_loader.h", "loaders/onnx_loader.h")


def check_api_owners():
    """The umbrella exposes owners; it must not become another declaration list."""
    umbrella = (ROOT / 'src/polygrad.h').read_text()
    core = (ROOT / 'src/core.h').read_text()
    tensor = (ROOT / 'src/tensor.h').read_text()
    layers = (ROOT / 'src/models/layers.h').read_text()
    removed = r'poly_(?:param|input|output|target|aux|alias|register_(?:buffer(?:_by_id)?|existing_buffer|entrypoint)|ctx_(?:get(?:_entry)?|named_\w+|entrypoint_\w+|(?:is|set)_trainable)|model_from_(?:ctx|sinks))'
    for name in ('core.h', 'model.h', 'frontend.h'):
        declarations = re.sub(r'/\*.*?\*/', '', (ROOT / 'src' / name).read_text(), flags=re.S)
        assert not re.search(r'\b' + removed + r'\s*\(', declarations), f'removed registry API in {name}'
    assert not re.search(r'\bpoly_(linear|layernorm|rmsnorm|embedding)\(', layers), 'removed ctx-global layer helpers'
    assert '#include "core.h"' in umbrella, 'polygrad.h must expose the shared core header'
    assert not re.search(r'\bpoly_\w+\s*\(', umbrella), 'declarations belong to domain headers'
    assert not re.search(r'^#\s*include\s*"', core, re.M), 'core.h must not depend on domain headers'
    assert 'struct PolyTensor {' not in core and 'struct PolyUOp {' not in core
    assert not re.search(r'\bpoly_tensor_\w+\s*\(', re.sub(r'/\*.*?\*/', '', core, flags=re.S))
    assert 'poly_tensor_gelu(' in tensor and 'poly_tensor_relu(' in tensor
    assert not re.search(r'^PolyUOp\s*\*\s*poly_(?!tensor_)', tensor, re.M), 'raw graph API in tensor.h'
    assert '_by_id(' not in tensor, 'dtype-ID adaptation belongs to frontend.h'
    for owner in ('uop/ops.h', 'mixin/elementwise.h', 'mixin/movement.h',
                  'mixin/creation.h', 'mixin/composite.h', 'mixin/gradient.h', 'tensor.h'):
        text = (ROOT / 'src' / owner).read_text()
        assert not re.search(r'#include "(?:\.\./)?polygrad.h"', text), owner
        if owner != 'tensor.h':
            declarations = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
            # Shape metadata conversion keeps the shared poly_shape_* namespace.
            assert not re.search(r'^PolyUOp\s*\*\s*poly_(?!uop|shape_)', declarations, re.M), owner


def main():
    check_api_owners()
    transformer_header = (ROOT / "src/models/transformer.h").read_text()
    assert not re.search(r'\b(?:ModelTransformer\w*|model_transformer_build)\b', transformer_header), \
        'private Transformer construction leaked into the public runtime API'
    # The Transformer is a client of Model, not a friend of its representation.
    model_api = (ROOT / "src/model.h").read_text() + (ROOT / "src/models/layers.h").read_text()
    transformer = (ROOT / "src/models/transformer.c").read_text()
    calls = set(re.findall(r'\b(poly_model_\w+)\s*\(', transformer))
    declared = set(re.findall(r'\b(poly_model_\w+)\s*\(', model_api))
    assert calls <= declared, f"Transformer uses undeclared Model API: {calls - declared}"
    assert not re.search(r'\bmodel_(?:state_version|entry_view|binding_dim|single_control|is_idle|ready|error)\s*\(', transformer)
    assert not re.search(r'#include\s+"[^"]*(?:ctx|model_internal)\.h"', transformer)
    (ROOT / 'temp').mkdir(exist_ok=True)
    # A linkable core must also run independently of Model/codec objects. Two
    # fresh processes exercise ASLR-independent UOp content keys, not pointers.
    with tempfile.TemporaryDirectory(prefix='core-header-', dir=ROOT / 'temp') as directory:
        executable = Path(directory) / 'core'
        unit = '''#include "polygrad.h"
#include "frontend.h"
#include "uop/ops.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
  if (poly_get_proc_address("poly_model_call") != NULL) return 2;
  if (poly_get_proc_address("poly_tensor_abs") != (PolyProc)poly_tensor_abs) return 3;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3));
  size_t size = 0;
  unsigned char *key = poly_uop_key(ctx, sum, &size);
  if (!key || !size) return 1;
  for (size_t i = 0; i < size; i++) printf("%02x", key[i]);
  free(key);
  poly_ctx_destroy(ctx);
  return 0;
}
'''
        subprocess.run(shlex.split(os.getenv('CC', 'cc')) + ['-std=c11', '-Isrc', '-x', 'c', '-',
                       '-Lbuild', '-lpolygrad-core-check', f'-Wl,-rpath,{ROOT / "build"}', '-o', str(executable)],
                       input=unit, text=True, cwd=ROOT, check=True)
        first = subprocess.check_output([executable])
        assert first and first == subprocess.check_output([executable]), 'process-dependent UOp key'
    sources = {p: p.read_text() for p in (ROOT / "src").rglob("*")
               if p.suffix in (".c", ".h")}
    # One generic JSON entry; typed constructors make context choice explicit.
    model_headers = '\n'.join(s for p, s in sources.items()
                              if p.parent.name == 'models' and p.suffix == '.h')
    for kind in ('mlp', 'tabm', 'nam', 'gpt2', 'qwen3', 'llama', 'sequential', 'graph'):
        assert not re.search(r'\bpoly_' + kind + r'(?:_from_json(?:_into)?)?\s*\(', model_headers), kind
        assert not re.search(r'\bpoly_' + kind + r'_from_(?:hf|gguf)\w*\s*\(', model_headers), kind
    for path, source in sources.items():
        if path.name not in ("frontend.c", "frontend.h"):
            assert not re.search(r'#\s*include\s*["<](?:[^">]*/)?frontend(?:_internal)?\.h[">]', source), path
    adapters = re.findall(r'^(?:PolyUOp \*|PolyTensor \*|int |void |uint32_t )(poly_\w+)\(',
                          sources[ROOT / "src/frontend.c"], re.M)
    for path, source in sources.items():
        if path.suffix == ".c" and path.name != "frontend.c":
            for name in adapters:
                assert not re.search(r'\b' + name + r'\(', source), f"{path} calls FFI adapter {name}"
    # These public entry headers must not duplicate declarations. Including an
    # owner is sufficient; repeating a signature risks C/C++ linkage drift.
    seen = {}
    for header in (*PUBLIC[:3], *OWNERS[:7], "engine/jit.h", "schedule/schedule.h"):
        for name in re.findall(r'^\w[^\n;{}]*\b(poly_\w+)\([^;{]*;',
                               (ROOT / "src" / header).read_text(), re.M):
            assert name not in seen, f"{name}: {seen.get(name)}, {header}"
            seen[name] = header
    count = 0
    for compiler, language, standard in ((os.getenv("CC", "cc"), "c", "c11"),
                                          (os.getenv("CXX", "c++"), "c++", "c++17")):
        for headers in [(h,) for h in PUBLIC + OWNERS] + [PUBLIC, tuple(reversed(PUBLIC))]:
            unit = "".join(f'#include "{h}"\n' for h in headers)
            if headers == ("polygrad.h",):
                # Context controls must be usable without compiler-owner headers.
                unit += "size_t (*cache_len)(PolyCtx *) = poly_schedule_cache_len;\n"
                unit += "int (*cache_clear)(PolyCtx *) = poly_schedule_cache_clear;\n"
                unit += "int (*abi_version)(void) = poly_abi_version;\n"
                # Reshape borrows shape metadata and must accept read-only arrays.
                unit += "PolyTensor *(*tensor_reshape)(PolyCtx *, PolyTensor *, const int64_t *, int) = poly_tensor_reshape;\n"
                unit += "PolyUOp *(*uop_reshape)(PolyCtx *, PolyUOp *, const int64_t *, int) = poly_uop_reshape;\n"
            subprocess.run(shlex.split(compiler) + [f"-std={standard}", "-Werror",
                           "-Isrc", "-x", language, "-fsyntax-only", "-"],
                           input=unit, text=True, cwd=ROOT, check=True)
            count += 1
    print(f"Headers: {count} C/C++ checks passed; core-only link and process-stable key; "
          "unique public declarations; no core FFI includes")


if __name__ == "__main__":
    main()
