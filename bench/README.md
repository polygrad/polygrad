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

## Optional comparisons

To compare the Node APIs, install [JAX-JS](https://github.com/ekzhang/jax-js)
and [TensorFlow.js Wasm](https://github.com/tensorflow/tfjs/blob/master/tfjs-backend-wasm/README.md)
in a local directory. These packages are only needed for their respective
workers. Use `--js-deps` to change the npm prefix. The following uses Node 24.

```sh
mkdir -p temp/renderer-deps
npm install --prefix temp/renderer-deps --ignore-scripts --no-audit --no-fund --save-exact \
  @jax-js/jax@0.1.30 @tensorflow/tfjs@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0
make bench-renderers RENDERER_ARGS='--output temp/renderer-api --backend pg-wasm-api --backend jax-wasm --backend tfjs-wasm --pairs 4 --seed 42'
```

For independent value and gradient checks, install PyTorch in the Python environment.
The [gradient check](check_renderer_gradients.py) compares both input banks
with float64 NumPy and float64 PyTorch, then compares derivatives with
PyTorch autograd using a seeded upstream gradient for each output. It tests
every input of the 15 differentiable cases. The two custom UOp kernels
provide forward results only.
The [Node worker](check_wasm_gradients.mjs) uses the same Polygrad workloads
as the timed runs. It checks eager gradients in the Wasm CPU runtime with
kernel selection enabled or disabled.

```sh
make test-renderer-gradients
make test-renderer-gradients RENDERER_GRAD_BACKENDS='tg-clang tg-x86 pg-clang pg-x86' \
  RENDERER_ARGS='--seed 20261223 --tinygrad references/tinygrad_latest'
make test-renderer-gradients RENDERER_GRAD_BACKENDS='pg-wasm pg-wasm-generic'
```

## Measurements

| Backends | Timed region |
| --- | --- |
| `pg-clang`, `tg-clang` | Python TinyJit replay on the native Clang backend |
| `pg-x86`, `tg-x86` | Python TinyJit replay using the direct x86-64 renderer |
| `pg-wasm` | Ordered launches from the Wasm JIT trace with default kernel selection |
| `pg-wasm-generic` | Same trace collection with kernel providers disabled |
| `tg-wasm-distinct` | One call to the Tinygrad export compiled with `-O3 -msimd128`, with the symbol check below |
| `tg-wasm` | Strict upstream export, requested explicitly. Rejects symbol collisions before compilation |
| `pg-wasm-api`, `jax-wasm`, `tfjs-wasm` | Public Node API from resident inputs through synchronous output readback |

Native runs disable Polygrad kernel providers to isolate generated code.
`median_us` includes the Python call and dispatch. A separate pass enables
`DEBUG=2` and measures the change in each framework's
`GlobalCounters.time_sum_s`. This yields `kernel_us` for all kernels in
one replay. The frameworks instrument their runtimes differently.

For `wasm_launches`, Node times the calls with inputs already in linear memory.
Polygrad executes every launch in the recorded order, including repeated
uses of one kernel. The [Tinygrad exporter](https://github.com/tinygrad/tinygrad/blob/de04bef64717e64cbc1eb4cece95312c40bc61fc/extra/export_model.py)
emits C with one network entry point. LLVM may combine its calls. Wasm
results include different dispatch costs. Keep them separate from native
JIT and native kernel measurements. Both native and raw Wasm timings exclude
setup, compilation, input allocation and output readback.

The [public API workers](wasm_frameworks.mjs) report `wasm_api_readback`.
Polygrad and JAX-JS replay JITs. TensorFlow.js runs eager operations inside
`tf.tidy` with one Wasm thread. Timings include the framework's output
handling and `toArray()` or `dataSync()`. Correctness checks run outside the
timer. For `custom` and `rms_custom` the other two frameworks use equivalent
Tensor expressions. Only Polygrad runs the UOp kernels in this comparison.

## Wasm softmax

Compare the default [predefined kernel](../src/kernels/portable.c) with
selection disabled on the same inputs. `pg-wasm-api` includes readback.

```sh
make bench-renderers RENDERER_ARGS='--output temp/softmax --case softmax --case softmax_shift --case attention --backend pg-wasm --backend pg-wasm-generic --backend pg-wasm-api --pairs 4 --warmup 50 --samples 61'
```

For `softmax` (64 × 511) and `softmax_shift` (8 × 257), check for
`softmax_simd128` and one launch in the `pg-wasm` results. The
[matcher](../src/kernels/match.c) requires the exact max shift and reciprocal
sum over the same last axis. Fixed FP32 outputs with 32 to 4,096 columns
and 2,048 to 8,388,608 elements qualify. A view may need a separate
contiguous copy. The [attention case](#wasm-attention) uses the same
kernel when it already needs to store probabilities.

[PG-DIV-112](../test/fixtures/parity_divergences.json) specializes
[Tinygrad's xexp2](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/codegen/decomp/transcendental.py#L193-L218)
for nonpositive arguments and reuses its polynomial. Each SIMD lane
accumulates a compensated sum. A scalar tail handles up to three remaining
columns. The final reduction combines lanes as `(s0+s2)+(s1+s3)`.
The [Wasm tests](../js/test/test_jit.js) check a dominant logit followed
by 4,095 small contributions, nonfinite rows, underflow and JIT replay.

On one Linux x86-64 CPU core with Node 24.13.1 and Emscripten 5.0.1,
the 64 × 511 case went from three launches to one. Twelve alternating
pairs against `5908377d` gave these medians, with 100 warmups and 201
samples per process. Speedups are medians of the within-pair ratios.

| Scope | Before | After | Speedup |
|---|---:|---:|---:|
| Wasm launches | 382.9 µs | 102.2 µs | 3.73× |
| JIT replay with readback | 449.3 µs | 156.6 µs | 2.86× |

First use can cost more. Across eight fresh Node processes per build,
the median first `jit(x)` call including readback on 64 × 511 took 76 ms
before and 101 ms after. Runtime creation and input realization were
outside the timer. Measure first use separately for one-shot workloads
and compare with `create({ kernels: false })`.

### SIMD range reduction

The [predefined kernel](../src/kernels/portable.c) keeps the truncated
exponent in FP32. For finite inputs the maximum shift and underflow
clamp bound it to integers from −150 through 0. Adding the exponent bias
and the first scale factor's offset gives 41 through 191. FP32 spacing
at 2²³ is one, so adding 2²³ puts that integer exactly in the low bits.
A shift then constructs the scale factor. This removes two conversions
from the vector loop and preserves the split scaling for subnormals.

The following incremental results compare against `18065109`, which
already used one softmax launch. On one Linux x86-64 CPU core with Node
24.13.1, eight alternating pairs used seed 25226, 80 warmups and 101
samples per process. Times are medians across processes. Ratios are
medians within pairs. The API timings include output readback.

| Case | Scope | Before | After | Speedup |
|---|---|---:|---:|---:|
| 64 × 511 | Wasm launches | 102.2 µs | 82.9 µs | 1.23× |
| 64 × 511 | JIT with readback | 159.0 µs | 143.7 µs | 1.10× |
| 8 × 257, shifted | Wasm launches | 6.84 µs | 5.73 µs | 1.19× |
| Attention | Three Wasm launches | 218.5 µs | 208.8 µs | 1.04× |

Run the same cases in both builds, alternating the order of the builds
and using a fresh output directory for each run.

```sh
make bench-renderers RENDERER_ARGS='--output temp/wasm-simd --case softmax --case softmax_shift --case attention --backend pg-wasm --backend pg-wasm-api --backend pg-wasm-generic --warmup 80 --samples 101 --seed 25226'
```

The two standalone kernels improved in all eight pairs. The paired
speedups for generic execution ranged from 0.99× to 1.00×. All 17
workloads produced identical output bits to the previous build with
kernel selection both enabled and disabled.

### Loop-invariant broadcasts

The [Wasm renderer](../src/renderer/wasm.c) reuses SIMD broadcasts of
floating-point literals consumed by a vector expression in a loop.
It fills the vector local at the scalar definition, after conversion to
the requested precision. Loads and changing values keep their original
evaluation order. The [regression test](../test/test_wasm.c) checks the
placement of FP32 and FP64 broadcasts and executes both loops in Node.

For 64 × 511 softmax the emitted module grew from 1,778 to 1,866 bytes.
Node 24.13.1 on Linux x86-64 emitted one `vbroadcastss` for the row maximum
in the hot exponent loop, down from 14 broadcasts. The polynomial and
compensated sum are unchanged.

These are launch times against `6a7c9882` on one CPU core. Use the command
above with seed 25227. Eight alternating process pairs used 80 warmups
and 101 samples. Times are medians across processes and speedups are
medians of paired ratios.

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| 64 × 511 softmax | 82.5 µs | 59.9 µs | 1.38× |
| 64 × 511 softmax, providers disabled | 375.9 µs | 331.7 µs | 1.13× |
| 8 × 257 shifted softmax | 5.66 µs | 4.21 µs | 1.34× |
| Attention | 200.9 µs | 190.7 µs | 1.05× |

Both standalone kernels improved in all eight pairs. All 17 workloads
matched the earlier build bit for bit with kernel selection on and off.
The [browser timing controls](../README.md#interpret-the-timing-controls)
were inconclusive on this host. These results apply to Node.

### Synchronous readback

For a tensor that already has a buffer identity, the [JS frontend](../js/src/tensor.js)
can borrow its wrapper during synchronous readback. The core already
[preserves that identity](../src/mixin/elementwise.c) when making a tensor
contiguous. Realization, device checks and the copy into caller-owned
storage still run. [Async reads](../js/test/test_async_lifecycle.js)
keep a separate owner so they can finish after the caller invokes
`dispose()`.

Using the same Node setup and seed as above, a separate eight-pair run
of `pg-wasm-api` against `6a7c9882` measured the two changes together.

| JIT replay with output readback | Before | After | Speedup |
|---|---:|---:|---:|
| 64 × 511 softmax | 145.1 µs | 105.6 µs | 1.37× |
| 8 × 257 shifted softmax | 37.7 µs | 25.5 µs | 1.51× |
| Attention | 265.2 µs | 249.1 µs | 1.06× |

All eight pairs improved for each case. With identical Wasm binaries,
the JS change alone gave a paired speedup of 1.14× on 64 × 511.
Median first use for that shape was about 100 ms in both builds.

## Wasm attention

[PG-DIV-111](../test/fixtures/parity_divergences.json) stores the
[pinned softmax](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/mixin/op.py#L660-L688)
result once before the product with batched values. The
[Wasm provider](../src/kernels/portable.c) selects fixed FP32 products with
at least 32 keys, 32 value columns and 4,096 to 8,388,608 probabilities.
At this shared storage boundary, the [selector](../src/kernels/select.c)
can use the compensated softmax kernel. Wider rows above 4,096 keys and
normalized exponentials without the exact max shift keep the original
arithmetic. The score producer retains its shape through materialization
so the compiler can still tile the query rows.

```sh
make bench-renderers RENDERER_ARGS='--output temp/attention --case attention --case softmax --backend pg-wasm --backend pg-wasm-api --backend pg-wasm-generic --warmup 80 --samples 101 --seed 25225'
```

For `attention` the report should show both `softmax_av_materialize`
and `softmax_simd128` on the enabled path. The 48 KiB table covers two
batches, four heads, 32 queries and 48 keys. On one Linux x86-64 CPU core
with Node 24.13.1 and Emscripten 5.0.1, the number of launches fell
from five to three. Eight alternating before/after pairs against
`c27a1702` gave these medians. Speedups use the median within-pair ratio.

| Scope | Before | After | Speedup |
|---|---:|---:|---:|
| Wasm launches | 413.8 µs | 216.7 µs | 1.93× |
| JIT replay with readback | 515.0 µs | 289.7 µs | 1.76× |

Maximum absolute error against float64 NumPy was below 7 × 10⁻⁸.
The paired launch ratios for generic attention and standalone softmax
were within 1% of one. These are local warm timings. Recheck on the target
engine before extending the bounds.

## Wasm renderer

The [binary renderer](../src/renderer/wasm.c) counts direct uses as in
[Tinygrad](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/cstyle.py#L203-L242).
It omits scalar lane extractions and addresses consumed entirely by SIMD
packs or folded loads. Compare `artifacts` in the same benchmark with kernel
selection on and off. For the query-key product above, `kernel0.wasm` went
from 10,603 to 7,929 bytes, eliminating 224 lane extractions and 56 integer
adds. The renderer change alone left the output bits identical on both
input banks across all 17 fixtures in both modes. Smaller modules did
not consistently improve warm replay times.

For packed floating-point selections the renderer also recognizes
[Tinygrad's ordered maximum](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/codegen/decomp/op.py#L89)
and the corresponding minimum. Wasm [pseudo-maximum and pseudo-minimum](https://github.com/WebAssembly/simd/blob/main/proposals/simd/SIMD.md#pseudo-maximum)
select their first operand on a tie or unordered comparison. Keeping
the false arm first preserves signed zeros and NaNs. A pack that mixes
the two orders still needs its comparison mask. The [renderer tests](../test/test_wasm.c)
execute both paths in Node for FP32 and FP64.

## Tinygrad Wasm export difference

The [pin](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/extra/export_model.py#L37-L45)
and [de04bef6](https://github.com/tinygrad/tinygrad/blob/de04bef64717e64cbc1eb4cece95312c40bc61fc/extra/export_model.py#L38-L49)
key C definitions by function name. Two reductions of the same shape can
have different bodies with one name. In `softmax`, `softmax_shift` and `attention` this loses
the first reduction. Packed arguments can hide the error from the C compiler.

The default `tg-wasm-distinct` worker [checks the original rendered bodies](tinygrad_wasm.py)
before export. For collisions it gives each distinct definition its own name,
preserves repeated calls and arguments, and saves `upstream.c`, `net.c` and
`collisions.json`. The console and `renamed_symbols` report the change. All
other exports use the original C unchanged. The adapter runs only in the
benchmark subprocess and leaves the reference checkout untouched. Recheck
with `--backend tg-wasm --case softmax --case softmax_shift --case attention` on reference updates.

## Workloads and evidence

- `muladd` and `custom` compute the same multiply-add with Tensor and UOp
  graphs. `rmsnorm` and `rms_custom` compare Tensor RMS normalization with
  a custom reduction that stores one inverse RMS per row.
- `dot127`, `dot128`, `tail` and `gemm` exercise odd and aligned reductions.
  `softmax`, `swiglu`, `projection` and `attention` cover individual
  transformer operations. `ffn` combines three projections and a SiLU gate.
- `strided` reduces a non-final axis after broadcasting. `batched` broadcasts
  transposed weights. `softmax_shift` includes ties and shifts of ±10,000.
  `rms_small` includes zeros and rows dominated by epsilon. See
  [SHAPES](bench_renderers.py) for all 17 sizes.
- `report.json` contains revisions, tool versions, file hashes, shapes, raw
  timings, input fingerprints, maximum absolute errors and provider selections.
  Every backend must use the same two distinct input banks per case. Tolerance is
  `2e-5 + 2e-5 * abs(reference)` per element. A missing Git revision means
  the checkout lacked its own Git metadata. Hashes identify the local builds.
- Inspect `<round>/<case>/<backend>/worker.log`. Native and raw Wasm workers
  also save generated C, binary or Wasm files. With GNU objdump installed, each x86 binary has an Intel
  syntax disassembly. Dumps include capture-time compilations. Use the
  replay counts in the report to determine actual launches.
