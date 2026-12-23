# Comparing CPU and Wasm renderers

`bench_renderers.py` compares FP32 model operations and custom UOp kernels
with two alternating sets of resident inputs. It checks every result against
float64 NumPy, including capture and warmup. A wrong device, wrong result,
missing code dump, incomplete Wasm trace or failed worker fails the run.
This is a local diagnostic. It sets no release performance thresholds.

## Run

Use an x86-64 Linux host with Polygrad's native and Wasm build prerequisites,
Clang, NumPy, Node, Emscripten and an independent Tinygrad source checkout.
Use a fresh output directory for each run. The build does not download Tinygrad.

```sh
make test-bench-renderers
git clone --depth 1 https://github.com/tinygrad/tinygrad.git references/tinygrad_head
make bench-renderers RENDERER_ARGS='--output temp/renderers-current --pairs 2'
```

For the repository's [pinned Tinygrad](../test/fixtures/parity_divergences.json),
use `--tinygrad references/tinygrad_latest`. To measure selected cases after
building, run the script directly. Pin it to an available CPU on an idle host.

```sh
taskset -c 0 python bench/bench_renderers.py --output temp/reductions \
  --backend pg-x86 --backend tg-x86 --case tail --case rmsnorm --case rms_custom --pairs 4
```

Each round runs one fresh process per workload and backend. Odd rounds
reverse backend order. For native before/after runs use `--polygrad-lib` to
choose an ABI-compatible shared library. The Python wrapper stays fixed.
Run both orders, compare medians across processes and inspect variability.
The defaults are 40 warmups and 41 samples per timing pass.

## Measurements

| Backends | Timed region |
| --- | --- |
| `pg-clang`, `tg-clang` | Python TinyJit replay on the native Clang backend |
| `pg-x86`, `tg-x86` | Python TinyJit replay using the direct x86-64 renderer |
| `pg-wasm` | Ordered launches from the Wasm JIT trace with default kernel selection |
| `pg-wasm-generic` | Same trace collection with kernel providers disabled |
| `tg-wasm-distinct` | One call to the Tinygrad export compiled with `-O3 -msimd128`, with the symbol check below |
| `tg-wasm` | Strict upstream export, requested explicitly. Rejects symbol collisions before compilation |

Native runs disable Polygrad kernel providers to isolate generated code.
`median_us` includes the Python call and dispatch. A separate pass enables
`DEBUG=2` and measures the change in each framework's
`GlobalCounters.time_sum_s`. This yields `kernel_us` for all kernels in
one replay. The frameworks instrument their runtimes differently.

For Wasm, Node times the calls with inputs already in linear memory.
Polygrad executes every launch in the recorded order, including repeated
uses of one kernel. The [Tinygrad exporter](https://github.com/tinygrad/tinygrad/blob/887cec58786a79bf2d70631ebed7eb8f7af9107a/extra/export_model.py)
emits C with one network entry point. LLVM may combine its calls. Wasm
results include different dispatch costs. Keep them separate from native
JIT and native kernel measurements. All timings exclude setup, compilation,
input allocation and output readback.

## Tinygrad Wasm export difference

The [pin](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/extra/export_model.py#L37-L45)
and [887cec58](https://github.com/tinygrad/tinygrad/blob/887cec58786a79bf2d70631ebed7eb8f7af9107a/extra/export_model.py#L38-L49)
key C definitions by function name. Two reductions of the same shape can
have different bodies with one name. In `softmax` and `attention` this loses
the first reduction. Packed arguments can hide the error from the C compiler.

The default `tg-wasm-distinct` worker [checks the original rendered bodies](tinygrad_wasm.py)
before export. For collisions it gives each distinct definition its own name,
preserves repeated calls and arguments, and saves `upstream.c`, `net.c` and
`collisions.json`. The console and `renamed_symbols` report the change. All
other exports use the original C unchanged. The adapter runs only in the
benchmark subprocess and leaves the reference checkout untouched. Recheck
with `--backend tg-wasm --case softmax --case attention` on reference updates.

## Workloads and evidence

- `muladd` and `custom` compute the same multiply-add with Tensor and UOp
  graphs. `rmsnorm` and `rms_custom` compare Tensor RMS normalization with
  a custom reduction that stores one inverse RMS per row.
- `dot127`, `dot128`, `tail` and `gemm` exercise odd and aligned reductions.
  `softmax`, `swiglu`, `projection` and `attention` cover individual
  transformer operations. See [SHAPES](bench_renderers.py) for exact sizes.
- `report.json` contains revisions, tool versions, file hashes, shapes, raw
  timings, maximum absolute errors and provider selections. Tolerance is
  `2e-5 + 2e-5 * abs(reference)` per element. A missing Git revision means
  the checkout lacked its own Git metadata. Hashes identify the local builds.
- Inspect `<round>/<case>/<backend>/worker.log` and the generated C, binary
  or Wasm files. With GNU objdump installed, each x86 binary has an Intel
  syntax disassembly. Dumps include capture-time compilations. Use the
  replay counts in the report to determine actual launches.
