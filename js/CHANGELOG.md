# Changelog

## 0.9.0

Upgrade custom native addons and Wasm builds with the JavaScript package.
The bindings require C ABI 110 and frontend revision 1.

- Updated the Tinygrad reference to v0.15.0. Conditional kernel loops
  (`BACKEDGE`) remain unsupported.
- **Behavior change** for integer tensors. With a zero divisor,
  `floorDiv` returns zero and `mod` returns the numerator. The smallest
  signed integer divided by `-1` wraps to itself with remainder zero.
  These operations no longer raise an execution error.
- Fixed ascending `uint64` sort, `argsort` and smallest-`k` selection when
  the axis length is not a power of two. Padding could replace real values
  and give incorrect indices.
- After `replace()`, two former views can hold independent weights even
  when their new initializers are equal. Updating one leaves the other
  unchanged. Existing views keep the old value.
- X86 now rejects custom kernels that store a value of the wrong dtype.
  Use an explicit `cast` for numeric conversion or `bitcast` to preserve bits.
- Keep reshaped gradients independent when clipping one of them. Views
  of the same result still share storage. Register weights before building
  the loss to distinguish separate parameters with equal initializers.
- Adam, AdamW and LAMB reject nonfinite or negative betas and values
  that round to 1 or higher in FP32 before updating state. Values near
  1 (around 0.999999 and above) can still distort early updates.
- Fixed a WebGPU crash in asynchronous JIT backward passes with detached
  parameters. WebGPU now masks excess threads for static grids such as
  65,537 elements that cannot be split evenly.
- Repeated calls to a precompiled function now return independent results.
  Bound scalar arguments update on JIT replay.
- WebGPU now splits combined reductions when the kernel would exceed
  the device's storage buffer limit.
- Fixed large float32 sums, means and gradients that could stop accumulating
  at 16,777,216 when no exact split was available. WebGPU uses float32
  partial sums, so rounding can still vary by device.
- A single float32 sum can now use a padded split from 32,768 terms
  by default. For multiple outputs the padding threshold remains
  16,777,216 terms per result. Uneven row and column means below that
  threshold can still accumulate rounding error.
- Fixed nonfinite sigmoid gradients and `binaryCrossEntropy` at saturation.
  Some single-layer FP16 loss and gradient workloads can run slower.
- Fixed FP16 division by tiny nonzero values and large scalar constants.
  CUDA rounds the quotient once. Long chains of tensor divisions can run slower.
- Preserve separate multiplications when combining scale factors would
  produce a subnormal value, zero or infinity, including in WebGPU shaders.
- Adam, AdamW and LAMB promote FP16 gradients before computing FP32
  moments. They combine FP32 divisions when the denominator stays in the
  normal range, which can change rounding. LARS and LAMB compute FP16
  parameter and update norms in FP32.
- Saved programs with integer division or remainder use PGPM 11. The
  portable model format is unchanged.

## 0.8.3

Upgrade custom native addons and Wasm builds together with the JavaScript
package. The bindings require frontend revision 1 and C ABI 109.

- Round large signed and unsigned 64-bit integers correctly when converting
  to float32, including on WebGPU and the interpreter. Fix X86 conversions
  from uint64 to float32 and float64. The extra rounding steps can slow
  uint64 casts on X86 and 64-bit integer casts with forced CPU emulation
  (`EMULATED_DTYPES=long`).
- Preserve explicit negative-zero fills in floating-point padding and
  conditional selection.
- Allow assignment of a weak integer tensor after broadcasting when promotion
  preserves the destination dtype. Concrete dtype mismatches still fail.
- Fix a deadlock when independent runtimes submit multithreaded CPU or X86
  kernels at the same time.
- Fix invalid CPU code and incorrect loop ordering for partial intermediates
  left by PCONTIG, including chained matrix products and pooling after a sum.
  These cases can now use an extra kernel and temporary buffer.
- Fix full sums and means of repeated tensors. Compare computed floating-point
  values with their own stored maximum or minimum during backward so rounding
  differences cannot erase the winning gradient. In a 512 × 256 float32
  polynomial followed by a maximum, the extra 512 KiB temporary made warm
  gradient runs 15–38% slower on a Ryzen 7 5800HS and 20% slower on an
  RTX 3060 Laptop. The cost depends on the expression and memory layout.
- Preserve gradients through nested pending assignments, slices and transfers.
  Call `backward()` before reading the written tensor or loss. Reading first
  can silently lose a gradient. For example, after `b.assign(batch)` with a
  live, realized input, reading the loss first can leave `batch.grad` unset
  even when the weight gradients are correct.
- Rebind contiguous slices to the current JIT input on replay.
- Reject tensors from other runtimes before passing their handles to the
  core, even when separate Wasm instances use the same numeric address.
- Keep Tensor owners alive while WebGPU JIT capture is suspended.
- Bind nested JIT inputs by path. Returned inputs and views use the current
  call's storage. Replayed retained handles can be disposed independently.
- Fix JIT capture when a matrix product and another operation share a
  slice, including slices reinterpreted with `bitcast`. Report unresolved
  call arguments separately from empty captures.
- Fix invalid Wasm generated for some matrix products after flattening
  higher-dimensional tensors.
- Preserve pre-write values for eager gradients through in-place updates
  and custom backward callbacks. Build the gradient before realizing the
  write. JIT and Model capture now explain when an out-of-place expression
  is required.
- Preserve storage during device placement, optimizer updates and rollback
  after a failed Model import.
- Keep valid lanes in padded, unrolled reductions and avoid checked integer
  division and remainder faults in inactive lanes. Recompute cached searches
  when padding or search limits change.
- Return false for floating-point `<=` and `>=` when either operand is NaN.
- Check the installed guide's prediction examples with TypeScript. Document
  npm 12 installer approval and CPU selection when WebGPU has no adapter.

Short Node Wasm runs pinned to one CPU core can take longer. On one machine,
100 training steps took 2.1% longer overall than in 0.8.2, while steady
steps ran 6.1% faster (median of 12 paired runs).

## 0.8.2

**Review saved Models before sharing them.** In 0.7.2, 0.8.0 and 0.8.1,
calling a child Model during capture could include unused child state in
the parent checkpoint, including training observations. Inspect the saved
parent's bindings and the contents of its `__model.*` buffers locally.
Rebuild affected exports from the original callable with 0.8.2 and verify
the new bundle. Resaving an old bundle preserves its named state.

- Retain child state required by the parent's returned outputs and effects.
  For prediction-only exports, return just the prediction from the parent.
  Restricting the public entrypoint alone still keeps other returned outputs.
- Traverse deep realization graphs iteratively, reuse shared gradient work
  and reject unresolved device identities before publishing outputs.
- Use `rt.clearCaches()` on an idle runtime to release schedules and
  compiled kernels. WebGPU pipelines stay alive while another owner needs them.
- Queue async device calls across Wasm runtimes sharing a module. Await
  pending calls before synchronous operations that require an idle runtime.
  Use `createAsync()` for independent modules.
- Try experimental `create({ partition: 'cost' })` for kernel boundaries
  and `rt.tune = 'static'` for loop prediction. Set a budget from 1
  to 8 to time alternatives against the heuristic. WebGPU timing requires
  `timestamp-query`. The defaults remain `base` and `heuristic`.
  Positive `rt.beam` takes precedence over tuning. Changing reduction
  order can change rounding.
- Guard padded reductions that already have fill masks and preserve valid
  lanes in padded matrix products, including CUDA Tensor Core paths.

## 0.8.1

- Use `Context({ TRAINING: 1 }, fn)` for a synchronous training loop or
  `await ContextAsync({ TRAINING: 1 }, fn)` for an async loop. Both restore
  the previous mode on success or error. `TRAINING.value` and
  `Tensor.training` share one boolean per runtime and accept true, false,
  1 or 0.
- Use `Tensor.tidy()` to release temporary tensors at the end of a
  callback. Returned tensors and gradients on existing inputs survive.
  `Tensor.tidyAsync()` tracks tensors created before the first `await`
  and releases temporaries when the callback finishes.
- Return the original tensor from `backward()` after accumulating gradients.
- Declare async optimizer steps, neural network layers, Model parameter
  groups, buffer inspection and checkpoint loading in TypeScript. Tensor
  construction accepts `isParam` and `is_param`. Set shape with `reshape()`.
- Install a bundled Node addon on Linux x64 with glibc 2.28 or newer.
  The installer verifies the addon in a child process. The npm download
  grows by about 1.6 MB. Browser bundles exclude the native addon.
- If the addon is missing or incompatible, the installer tries a source
  build with up to eight jobs based on available CPUs and memory. If the
  build fails, the package uses Wasm. Set `npm_config_build_from_source=true`
  to request a build or `POLYGRAD_SKIP_NATIVE=1` for a Wasm-only install.
- On Linux, automatic CPU selection uses Wasm when Node cannot find a C
  compiler. Native CPU kernels still need Clang or GCC at runtime.
- Preserve the bundled C sources when another dependency is named `src`.
- Remove the obsolete `loaders/import_error.h` header from the extension SDK.

## 0.8.0

This release introduces runtime errors for integer division or remainder with a
zero divisor or the dtype's signed minimum and -1 as operands, tightens Model
checkpoint replacement to require complete persistent
state, adds `webgpuSubmissionPolicy`, resolves browser CommonJS imports without
custom aliases, and fixes WebGPU, compiler, and residency defects.

- **Migration for batched matrices.** In JavaScript, `x.T` and
  `x.transpose()` now swap axes 0 and 1, matching Tinygrad. Shape
  `(2, 3, 4)` becomes `(3, 2, 4)`. Use `x.transpose(-2, -1)` to swap
  the last two axes. The default call now raises on scalars and vectors.
- Add `maskedSelect`, `nonzero` and `multinomial`. Pass a fixed size to
  the first two methods during JIT capture. On WebGPU, use
  `maskedSelectAsync` and `nonzeroAsync` for data-dependent lengths.
- Accept a final `{dtype}` option in `Tensor.einsum` and a dtype argument
  in `constLike`.
- Enable fused updates for SGD, Adam, AdamW, LARS and LAMB with `{fused: true}`.
  LARS and LAMB then share one trust ratio across parameters, which can
  change training results. Separate updates remain the default.
- Preserve the grouping of floating-point sums and products in generated
  CPU C, CUDA, HIP and WebGPU code. This avoids overflow caused by rewriting
  `a * (b * c)` as `(a * b) * c`. Rounding and performance can change.
- Retry a kernel once without optional optimizations if automatic scheduling
  exceeds the 65,535-instruction limit. Explicit schedules stay unchanged.
  If the kernel still exceeds the limit, `LINEAR_CAPACITY_EXCEEDED` reports
  the instruction count and device.
- Fix CUDA misaligned-address errors on offset tensor views, including
  sliced gradients in fused Adam. CUDA checks addresses on each launch.
  A program that sees both aligned and offset data may compile a second
  variant the first time the alignment changes. Warm up both alignments
  before a latency-sensitive workload that uses both.
- Build CUDA Graph dependencies once when creating the graph. Replay
  updates buffer addresses and scalar arguments without rebuilding the
  dependency list.
- Fix a crash in native CPU kernels built with GCC 11 when a tensor view
  starts at an offset that lacks vector alignment.
- Speed up repeated calls to some float32 softmax and activation kernels
  on AVX2 CPUs by letting Clang vectorize independent outputs. Compiling
  a new kernel can take longer. The reduction order stays unchanged.
- Fix native DISK transfers of transposed, padded and strided views.
  Failed transfers could append zeros to the source file. Unsupported
  operations now fail before allocating temporary storage on that file.
- Add Tensor methods and `linalg` functions for SVD, symmetric
  eigendecomposition, pivoted LU, determinants, pseudoinverses, norms,
  rank, condition numbers and Newton–Schulz iteration. Gradients of
  individual singular vectors and eigenvectors require separated values.
- Change `lstsq` to apply the relative cutoff to singular values directly.
  Earlier versions applied it to their squares. A float32 diagonal system
  with entries 1 and 0.001 now retains both directions by default.
  `lstsq` and `pinv` default to `1e-5` for float32 and `1e-12` for
  float64. For consistent rank estimates, set the same tolerance on
  `matrixRank({rtol: t, atol: 0})` and both solvers.
- Use `x.qr({stable: true})` to scale columns before QR on extreme
  inputs. The default QR algorithm is unchanged.
- Models containing precompiled function calls need a runtime that can
  place those calls. Older readers can fail at placement. Extensions
  importing the new functions require a runtime exporting them, even
  though the native ABI remains 109.
- Replace the legacy Model and import error records with shared diagnostics.
  Native callers can copy the error and check whether a failed operation may
  have written output before deciding to retry.
- Fix a compiler crash in reservoir updates. A statically masked read can
  yield zero while still preserving required writes in the value or index.
- Avoid the partial-sum buffer and second kernel when the compiler proves
  that a large gather selects at most one element per output. The proof adds
  scheduling time. Direct reads can preserve negative zero and NaN bits that
  a sum would change. This can change the sign of a subsequent reciprocal.
  To restore the original split policy, set `POLY_GATHER_COLLAPSE=0` before
  native runtime creation or pass `env: { POLY_GATHER_COLLAPSE: '0' }` at Wasm
  startup.
- Support an explicit dtype in `softmax`, `logSoftmax` and `softmin`.
  Subtract the maximum before casting to match Tinygrad v0.14.0.
- Ship TypeScript declarations for CommonJS, ESM, browser and async entry
  points. Browser Model loaders accept bytes. Node also accepts file paths.
- Share leading-singleton broadcasting normalization across `Tensor.assign` and
  all optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`, `LARS`, `LAMB`) while
  preserving `expand()` left-padding and transactional optimizer validation.
  Scalar parameters updated with `(1,)` learning rates now emit shape-matched
  in-place `STORE` updates without an extra copy kernel.
- Print each compiled kernel source once at `POLY_DEBUG=4` or with
  `POLY_DUMP_KERNELS=1`. Levels 5 and 6 also show the input graph;
  `POLY_DUMP_GRAPHS=1` shows all rewrite passes. `DEBUG_LINEARIZE=1` prints
  finalized linear order. Internal linearizer/backend progress requires
  `POLY_DUMP_LINEAR=1`, and detailed codegen traces require
  `POLY_TRACE_CODEGEN_KERNEL`.
- Validate runtime options and native ABI before context creation. Release
  contexts and Wasm initialization allocations when startup fails.
- Add `debug`, `maxKernelBuffers` and `transcendental` runtime properties backed
  by C compiler policy shared within the native library or Wasm module. Honor
  `MAX_KERNEL_BUFFERS` with `POLY_MAX_KERNEL_BUFFERS` precedence.
- Implement `TRANSCENDENTAL=2` for SIN/EXP2/LOG2/SQRT with separate matcher,
  program and BEAM cache entries. Forced SIN on WebGPU remains unsupported
  because its decomposition introduces uint64 operations that WGSL cannot
  render, matching pinned Tinygrad.
- Fix `split` and `chunk` handling of oversized, empty and invalid sizes,
  preventing silent truncation and loops for zero or negative split sizes.
- Preserve caller-owned realized buffer residency when `Model` construction
  rejects a named state binding before snapshotting.
- Reserve one WebGPU storage-buffer slot in the scheduler when a kernel carries
  a checked integer division or remainder, keeping shaders within the baseline
  8-buffer WebGPU limit.
- Preserve floating sort values and stable indices for NaNs, signed zeros and ties.
  Large floating sorts combine compare-exchange steps to reduce intermediate writes.
  Correct off-axis integer sort indices and X86 negation of zero.
  For floating `acosh`, inputs below -1 return NaN in the forward pass and
  the same backward result as Tinygrad and PyTorch. The gradient at -1 is +infinity.
- Lower bounded 64-bit masked gather indices correctly on WebGPU and other devices
  using integer emulation. This fixes top-k threshold sampling at width 1,024.
- Reject foreign scalar reads on the synchronous JavaScript JIT author stack.
- Report live integer division/remainder by zero and signed minimum/-1 as
  runtime errors. Failed output storage and aliases remain unusable; untouched
  inputs and fresh work can continue in the same runtime. No rollback is promised.
- Preserve signed wrapping before comparisons and widening, including fused,
  JIT and Model execution. Keep triangular-mask index offsets mathematical
  at signed and unsigned limits. Work around an NVRTC 12.8 narrow-negation cast bug.
- Compute the last update for each destination of a wide irregular ONNX ScatterND
  on device. This avoids oversized WebGPU shaders and preserves duplicate-index ordering.
- Reduce compilation time and peak memory for large kernels with few loops by
  sizing control-flow tables to their loop counts and using a stable merge sort.
- Preserve embedded NUL when encoding and decoding text, and leading U+FEFF in Wasm decoding.
- Keep independently initialized parameters in separate storage during
  realization. Updating one LSTM weight could overwrite another when training
  with Adam in eager or JIT mode.
- Fix a one-byte stack overrun when parsing a rank-64 `einsum` operand.
- Prevent integer wraparound in `sinh`, `cosh`, `asinh`, `acosh`, `atanh`,
  `softsign`, and `hardswish` on integer and boolean inputs. Correct `binaryCrossEntropy`
  for integer and boolean targets.
- Fix `isclose` for mixed signed and unsigned integers and for floating-point
  comparisons against the minimum signed integer. Adjacent large integers
  remain distinguishable at zero tolerance.
- Browser bundlers now resolve CommonJS `require('polygrad')` and its async
  entry point to the packaged browser bundles without custom aliases.
- Allow independent CUDA runtimes on different host threads, synchronizing
  initialization and restoring the caller's CUDA context after each operation.
- Keep CPU compiled-library handles valid after failed symbol lookup or
  allocation, release handles that could not enter the cache, and preserve valid
  disk entries when wrapper allocation fails.
- Promote integer and boolean `logsigmoid` and BCE-with-logits inputs before
  negation, avoiding wrapped values and boolean inversion.
- Compute integer-input `logaddexp` in floating point before subtraction to
  prevent wrapped differences and incorrect results.
- Preserve small nonzero `logsigmoid` and `softplus` tails with stable `log1p`
  formulas, including curvature at zero and nonfinite inputs. Shorten the shared
  `log1p` series while retaining its value and derivative error bounds.
  Specialize softplus's known zero operand to reduce forward and gradient work.
- Preserve staged Model `NO_SAVE` and `OPTIM` export policies through construction
  and composition. Reject bundle selections that omit state required for reload.
- Fix WebGPU failures when tensors and their slices share GPU storage,
  including in-place updates and JIT replay.
- Require complete persistent state for explicit Model checkpoint replacement,
  including auxiliary and optimizer buffers. Report the missing or mismatched
  tensor before writes; retain legacy bundle-loading behavior.
- Reject checkpoint export when persistent state cannot be encoded, instead of
  silently omitting weights. Unsupported FP8 state now produces an explicit error.
  JSON allocation failures also propagate, and the reserved Safetensors state
  name `__metadata__` is rejected during export.
- Return computed NaN/Infinity losses from Model training methods. Execution
  errors remain failures; a nonfinite loss can follow an applied update.
- Fix the linear Model and custom-loop training examples to use floating-point
  parameters and enable training during optimizer steps. Test learned outputs
  and bundle reloads on native Node and Wasm, and the browser Model quickstart.
- Fix WebGPU reads hanging after creating a sync CPU runtime. Shared Wasm
  runtimes retain their GPU initializer, and readback failures reject reliably.
- Add `webgpuSubmissionPolicy: 'separate-fresh'` for separate dispatch submissions
  and fresh readback storage. The default remains `'batched-reuse'`; measure both
  on your workload and browser before choosing. On one Chromium 145 / RTX 3060
  Laptop setup, batched MLP time to a readable result fell from 2.85 to 1.50 ms,
  while eight calls sharing one readback were about 8% slower per call.
- Extend native CPU matmul coverage with `kernels: true` to common output
  widths such as 32, 256 and 1024. New shapes have a work threshold; larger new
  shapes require a single CPU worker. Existing 4x24 selection stays unchanged.

- Honor explicit JavaScript backward seeds, including vector outputs and custom gradients.
- Preserve float16 rounding when a constant `where` result is widened in a fused kernel.
- Keep zero and non-finite inputs observable in floating self-division,
  multiplication by zero and self-subtraction. WebGPU arithmetic still follows
  its backend limits.
- Preserve input gradients for training dropout at `p=1`, without consuming RNG.
- Allow zero-width `unfold` windows on an empty axis.

- Reduce JIT replay overhead by using shared C input validation. Preserve shape,
  dtype, device and alias checks, including asynchronous capture and disposal.
  Realize lazy inputs together and retain detailed mismatch errors.

- Fix wide integer shifts, wrapping-cast comparisons and nested division. Avoid a
  CPU crash when an INT_MIN remainder is narrowed with a proven-negative divisor.
- Keep reduction results correct for wrapping or fractional indices, and preserve
  integer power result widths.
- Fix comparisons of stored FP8 NaNs, a regression introduced in 0.7.2.
- Make WebGPU floating-point inequality recognize NaN operands.
- Fix lost masks and ordering dependencies in custom UOp kernels. Correct value
  bitcasts and STACK indexing, and prevent an interpreter crash when a reduction
  supplies an index. Ordinary Tensor padding is unaffected.
- Known custom-kernel limitation: value folding can discard writes reachable only
  through that value. Keep required writes as explicit kernel SINK dependencies.

- Fix CUDA Model calls that could return wrong values or fail with an illegal
  memory access when unused buffer arguments leave gaps.

- Known CUDA issue: NVRTC 12.0, 12.2 and 12.5 can miscompile signed integer
  add-then-compare expressions. Use NVRTC 12.8 or newer (12.6/12.7 untested).
  Release preflight now checks this minimum. Set `POLY_DEBUG=1` to see the
  loaded NVRTC version and library path.

- Fix wrong signed-integer comparisons caused by overflowing compiler rewrites,
  and include zero in the bounds of masked reads.
- Stop gradients through integer and boolean casts, and fix mixed bool/float
  concatenation.
- Preserve stores around gated and empty loops, including symbolic loop bounds.
  Saved BEAM schedules are invalidated and retuned on their next use.
- Keep compiler passes enabled for empty custom-kernel option lists, honor explicit
  options, and support bound scalar arguments alongside buffer arguments.
- Reject non-finite literal-to-integer casts and remove undefined conversions
  from the C constant evaluator.

- Snapshot captured Model parameters and auxiliary state so later author Tensor
  writes or disposal cannot change the Model. Preserve aliases within each capture.

- Avoid initializing CUDA while capturing CPU-only JIT work.

- Support R-only QR with bounded row counts and fixed columns, including saved
  Models, and expose QR to C extension authors.
- Release partial QR outputs if allocation of the output pair fails.

- Add uncentered RMSprop with optional momentum and coupled weight decay.
- Add optimizer and OptimizerGroup disposal, preserving parameters, gradients
  and caller-supplied learning-rate Tensors while releasing owned state.
- Allow runtime-bound JIT and compile calls with no Tensor arguments for
  updates to retained state.
- Compose Models with bounded symbolic input and output dimensions when
  bounds and shared dimension identities match. Named state stays fixed-shape.
- Allow masked Tensor indexing graphs that use the Invalid sentinel, matching
  pinned tinygrad while preserving final-kernel validation.
- Fix incorrect results and failures in dynamic-shape Models on Wasm and WebGPU.
- Add typed-array arguments to extension methods, preserving integer precision
  and output mutations across native and Wasm execution.
- Allow synchronous extension authoring during async JIT warmup and capture.
- Remove disposed Tensor wrappers from runtime tracking to prevent JIT capture
  failures after long-running workloads.
- Expose active WebGPU per-buffer allocation limits through `runtime.caps.limits`.
- Allow training Models to call child Models with frozen state while gradients
  flow through the child inputs.
- Preserve symbolic batch sizes and right-hand-side column counts in triangular
  solves, and construct Cholesky graphs one column at a time.
- Fix GPU errors in vector scaling and normalization when the scale comes
  from a reduction such as a sum of squares.
  Previously cached CUDA, HIP and WebGPU BEAM schedules are retuned on next
  use when `BEAM_COMPARE` is enabled (the default).
- Preserve admitted JIT calls through reset and disposal. Reject overlapping
  direct JIT calls and unrelated same-Runtime work during capture; independent
  Runtimes remain usable.
- Reject new Tensor operations immediately after disposal while allowing
  admitted async calls to finish. Awaited disposal completes cleanup, and repeated
  disposal preserves completion for Tensor, UOp, compiled JIT and extension owners.
- Add shared Model/Tensor lifecycle regressions for native, Node Wasm and browser
  CPU/WebGPU, covering pending disposal/reset, concurrency and failure cleanup.
- Reject malformed PGIR kernel option counts and clean up partial imports,
  including IR inside Model bundles.
- Evaluate closed ONNX Loop carries of any shape once per iteration during
  import while retaining named-state reads in exported models. Initializers and
  generated checkpoint/readback data share the importer's 1 GiB data budget.
- Make INTERP float-to-integer casts wrap finite values at every integer width
  and reject infinities and NaNs, matching the pinned Python interpreter backend.

This release requires C ABI 109. Rebuild native extensions against the new
headers. The saved model formats are unchanged.

## 0.7.2 (2026-10-27)

- Backport fixes for narrow unsigned arithmetic, singleton strided assignment,
  lazy-view writes and partial-store gradients. Correct reversed, broadcast and
  rolled self-assignments; some overlapping updates now require an extra copy.
- Use scalar alignment for CPU vector loads and stores to support offset views.
- Emit more compact WebGPU shaders following pinned tinygrad, with bounded
  expression depth for browser compilers. Fix unsigned constants, symbolic
  bitcasts and shape-dependent operation estimates.
- Reject GPU schedules with duplicate shared-memory writers, including unsafe
  candidates encountered during BEAM search.

- Fix large-input `atan`, near-zero `log1p`/`expm1`, and broadcast Boolean
  reductions. Add Tensor `log_erfcx` and `ndtri_exp` and their gradients.
- Marshal borrowed C strings between Wasm extension and core heaps.
- Make runtime disposal wait for pending checkpoint reads on CPU as well as
  WebGPU; imports reject if the runtime closes before completion.
- Apply the same metadata validation to C setters and bundle restoration,
  rejecting duplicate keys, embedded NUL, nonfinite numbers and trailing text.

- Enable custom UOp FP32 matmul kernels by default on Wasm only; opt out with
  `create({kernels: false})` or `POLY_KERNELS=0`. Matmul kernels with contiguous
  K rows use four partial sums with strict multiply/add and may round differently;
  bias/activation may execute separately.
  Remove renderer matmul/reduction shortcuts and relaxed multiply-add fallback.
  Generic lowering retains target-level SIMD packing and unaligned coalescing.
- Reduce Wasm renderer allocations and vectorize mixed float/integer expressions.
  Add structural guards for generated kernels, dispatches, frontend crossings and
  exported allocations, independently of timing qualification.
- Add managed extension methods with strings, owned objects and ordered cleanup.
  The SDK supports borrowed Models and optional native execution imports; Wasm
  rejects native-only imports and keeps asynchronous frontend execution.
- Add `Model.setMetadata` / `getMetadata` with protected owner namespaces and
  exact finite binary64 bundle round trips. Reject duplicate metadata keys and
  embedded NUL; raw IR omits application metadata.
- Fix computed-state shapes during composition, integer dot output dtype,
  native CPU BF16 rounding, and interpreter floating-point rounding and scalar
  bindings. Diagnose malformed integer environment settings before using defaults.
  Report requested UOp source counts when the 65,535 limit is exceeded.
- Fix WebGPU NaN self-comparisons through bit classification. Batch Model output
  readbacks and overlap checked execution with mapping while preserving failure
  handling. Reuse bounded staging storage.
- Reduce JIT/frontend metadata queries, buffer-view resolution and LINEAR scratch
  allocations. Cache recursive UOp digests and release gradient traversal storage.
- Fix HIP initialization, FP16 intrinsic selection, transfers and launch limits;
  HIP remains excluded from this release's acceptance matrix.

- Forward Node's environment to the Wasm core and accept compiler settings through
  `create({env})` and `createAsync({env})` in browsers and Node Wasm. Synchronous
  runtimes share startup settings; async modules initialize independently.

- Package a C graph-author SDK for native and Wasm extensions. Separate
  construction compatibility from the core ABI while preserving existing
  authors and rejecting incompatible contracts or missing required imports.

- Add Tensor `erfc`, `erfinv`, `ndtri`, `digamma` and `lgamma` methods backed by
  the shared C implementation, plus stable normal log-CDF `logNdtr` (`log_ndtr`).

- Improve error-function and inverse-normal accuracy, including small tail
  probabilities and center gradients. Fix log-gamma higher derivatives and
  negative arguments, and improve digamma precision in the shared C core.

- Add `Model.fromHFAsync` for safetensors URLs, Blobs and range readers, with
  cancellation, strict HTTP range validation and tensor-sized staging.

- Fix X86 index crashes and incorrect selections, padded constants and native
  half-cast rounding using upstream corrections shared with Python and C.
- Fix infinite log reductions, activation edge cases, max-gradient tie counts
  and integer variance. Preserve view assignments and correct repeated-axis
  einsum and single-element aligned interpolation.
- Backport tinygrad #18278 to preserve accumulator storage in emulated-float
  reductions, fixing invalid graphs in BF16 attention and looped max/min.
- Add Qwen3.5 text-backbone prefill and preserve F32/F16/BF16 checkpoint weights.
- Add composite Qwen3.5 text/image import, language heads and cached on-device
  sampling, including packed vision with explicit image-grid specialization.
- Add a public composition example for projected token embeddings and query/
  document masking, validated on native CPU and browser WebGPU against
  Perplexity's reference pipeline using the original checkpoint files.
- Fix negative-value sorting and padded pooling in finite-only FP8 formats.
- Add `nn.gatedDeltaRule` for causal chunked attention with explicit state.
- Report `RangeError` when concatenating scalar tensors.
- Fix training captured at batch size one when later batches can be larger.
- Improve native CPU tiling and multithreading for bounded batches, avoiding
  worker wake-ups for small runtime batches.

- Respect process CPU affinity and container CPU quotas for CPU and X86 workers.
- Add compiled partial-batch dropout and optional numerical embeddings to TabM.
  Saved models preserve training random state; inference shares parameters
  without dropout.
- Add `Model.setOptimizerGroups` and `setOptimizerGroupsAsync` for learning-rate
  and weight-decay schedules that preserve optimizer moments.
  Loaded grouped checkpoints reject training until their groups are reapplied.
- Preserve symbolic extents when concatenating Tensors.
- Fix WebGPU readback of float32 slices with nonzero buffer offsets.
- Validate padding and pooling arrays consistently across native and Wasm;
  support 64-dimensional padding and preserve large int64 padding values.
- Release temporary arrays and partial Tensor results when binding calls fail.
- Preserve long identifiers and expressions in generated CPU and GPU kernels;
  reject missing operands instead of emitting fabricated values.
- Support all 64 dimensions in native reductions and validate reduction axes
  consistently across native and Wasm bindings.
- Reject lossy integer arguments consistently in native and Wasm bindings.
- Synchronize shared compiler-setting access across native threads.
- Generate shared native/Wasm bindings from C declarations; use shared C
  gradient discovery and variance. Integer variance values now follow the
  reference accumulator rules. Add `Tensor.manualSeed` as a camelCase alias.
- Reject incomplete or misspelled weight checkpoints before changing parameters.
  Use `writeBuffer` for partial updates.
- Reject float bitwise operands and unsupported interpreter operations in C.
- Use shared C implementations for `relu`, `floor`, `ceil`, `leakyRelu`,
  `mish` and `hardswish`, with integer precision and scalar-promotion tests.
- Match reference scalar promotion and broadcasting in softplus/logaddexp.
- Share remaining activation, comparison, clamp, triangular, repeat and layernorm
  construction with the C core, including optional and Tensor parameters.
- Use shared Tensor concatenation so equal-width inputs retain the reference
  graph instead of creating redundant intermediate storage.
- Reject unsupported or misspelled TabM options instead of silently ignoring them.
- Add Whisper HF import and a Model factory with internal attention caches,
  prefill, decode and on-device sampling. Audio preprocessing remains external.
- Fix assigning realized data to an unrealized Tensor expression without
  aliasing the source. Adjust WebGPU matrix-vector tiles for small outputs;
  large outputs and short reductions retain their existing schedules.

- Correct TabM batches, member losses, initialization and independent output
  heads; classification averages probabilities. New TabM parameter names/shapes
  and seeded values change; saved graphs retain their original behavior.
- MLP, NAM and TabM support partial batches and multi-quantile pinball loss.
- Add `Model.setLearningRate(lr)` and `setLearningRateAsync(lr)` without resetting
  optimizer moments or rebuilding the graph. Training storage follows placement.

- Inline existing Models during authoring capture, sharing weights across
  repeated calls and retaining Tensor slicing/sampling in the combined graph.
  Preserve child placement when the runtime's default device changes.

- Add `Tensor.sampleLogits({temperature, topK, keepdim})` for on-device
  sampling with the runtime RNG. Top-k keeps threshold ties, avoids sorting
  small vocabularies and uses block candidates for large vocabularies.
- Measure WebGPU search candidates under calibrated queued load with rotating
  scratch storage; reject failed final candidates before caching a choice.

- Compare tuned kernels with the default schedule before caching the selection;
  `runtime.beamCompare = 0` disables the comparison.

- Reject invalid WebGPU pipelines and use supported workgroup limits for tuning.
- Batch WebGPU dispatches without hiding validation errors or changing results.
  Submit long batches incrementally to overlap encoding with GPU execution.
- Avoid redundant snapshots when passing independent Tensors to a Model.
- Reduce repeated-call collection overhead when other large models stay loaded.
- Import regular ONNX ScatterND writes without expanding index arrays or storing
  lookup maps; bound host evaluation for irregular computed maps.

- Reduce ONNX decoder compilation memory for ScatterND overwrites with constant
  unique indices. Optimized models store one four-byte source index per
  destination element or slice; dynamic indices and reductions are unchanged.
  Temporary index readbacks are freed after each map, keeping larger imports
  within the memory budget.

- Reduce Model import overhead by deduplicating ownership roots and freezing
  ONNX initializers in one batch.

- Avoid repeatedly scanning unaffected Tensor graphs during realization,
  reducing large-model import overhead without changing computed values.

- Match Transformers checkpoint precedence in `Model.planHF`: prefer a single
  file over an index within each format, while preferring safetensors overall.
- Avoid repeated traversal of unrelated model graphs when reclaiming temporary
  Tensor storage, without delaying reclamation or changing output ownership.
- Fix Model calls, host-buffer copies and release, and kernel loading above
  2 GiB of Wasm memory.
- Support long ONNX identifiers, format versions through 13 and bounded static
  loops with fixed-shape carried values. Unsupported format features,
  runtime-dependent loops and scan outputs are rejected.
- Increase the graph-rewrite worklist limit to match tinygrad for large imports.

- Add `Model.planHF` for deterministic checkpoint selection before downloading.
  It shares filename and shard validation with Python's loader.

- `Model.fromHF` accepts supported PyTorch ZIP state dictionaries as weight bytes
  on Node and Wasm, without executing Python code.

Known limits: large FP32 reductions remain sensitive to accumulation order,
including on WebGPU. Explicit `kernels: false` Qwen batch was about 23% slower
in a matched diagnostic against the previous renderer-shortcut build; this is
not a universal timing estimate. Token-call timing remains inconclusive.

WebGPU calls with host readback can be slower than 0.7.1: batched MLP was
about 2x slower in matched Chrome runs, while Qwen FFN was faster. This remains
a workload- and browser-dependent performance limitation.

## 0.7.1 (2026-10-08)

- Models saved with 0.7.1 cannot be loaded by 0.7.0. Loading models saved by
  0.7.0 remains supported; existing graph-author extensions remain compatible.

- Add EmbeddingGemma 2 builders and HF import for text, image and audio embeddings,
  with config-based modality selection and portable Model bundles. Mismatched
  image/audio token counts are rejected before inference and after reload.

- CLIP zero projections now return finite zero embeddings and logits instead
  of NaNs, using the shared Tensor normalization with epsilon 1e-12.

- Fix `Tensor.tanh()` accuracy near zero through the shared C implementation
  on native and Wasm backends, including its gradients.

- Fix native direct-X86 execution of kernels with more than 16 arguments.
  The CPU, Wasm and WebGPU calling paths are unchanged.

## 0.7.0 (2026-10-06)

- Restore Tensor roots after failed realization, allowing compilation failures to be retried; reject reads after reported failures that may have partially written storage. Release cancelled JIT capture handles.
- Dispose private gradients without waiting for garbage collection; explicitly accessed gradients remain caller-owned.

- Add `function` capture through the existing C API, integer Tensor helpers, `kaimingUniform`, reversed sub/mod/div and UOp contiguous/logicalNot. Match pinned equality topology. Keep division's rounding argument in position two; reverse is position three.

- Fix repeated eager training retaining optimizer history under `until_realize` on native, Wasm and WebGPU, including view writes and indirect realization; preserve portable gradient export and `always` retention.
- Fix large indexed reads retaining dense reduction loops on native, Wasm and WebGPU; restore pinned Tinygrad load-collapse behavior without disabling reduction splitting.
- Fix construction of large Tensor sorts on native and Wasm backends by expanding the core's internal shape workspace; the sort graph is unchanged.
- `kernels: true` can lower FP32 masked interval sums to direct loops; portable Models and gradients keep ordinary Tensor operations. Empty, overlapping and clipped intervals preserve mask semantics.
- Preserve Tensor materialization boundaries in portable Models; support the existing C sort constructor in extension bindings.
- Add Runtime.loadExtension for native addons and separate Wasm graph authors, with generated imports, ownership checks and matching ABI108.
- Preserve portable gradient roots and detailed Wasm Model errors; test extension gradient checkpoints and rollback in the browser suite.
- Add Graph state, controls and simultaneous writes, plus Model.call/callAsync(..., {readback: false}) for device-resident iteration.
- Fix Wasm scheduling failures when aggregate temporary sizes exceed 4 GiB but their lifetimes permit a smaller reused arena.
- Fix Tensor.round() arithmetic promotion for integer inputs.
- Extend ONNX import with constant Range, empty intermediates and graph-inferred output dimensions; raise the node limit to 4,096.
- Add Tensor.interpolate(size, {mode:'bicubic'}) with gradients and optional alignCorners; no antialiasing.
- Add DINOv2 input_image_size for a fixed input resolution, interpolating positions in the graph without changing checkpoint weights.
- Support bounded multi-axis Model inputs, including shared dimensions, with stride-aware transfers and portable signatures. State remains fixed-shape.
- Validate byte-level BPE in Tokenizer.fromJSON and honor explicit merge ranks. Reject unsupported stages with specific errors; {strict:false} can skip NFC with a warning. GGUF BPE is unchanged.
- Remove JavaScript's 4,096-token encode and 8,192-byte decode truncation limits on both native and Wasm runtimes.

## 0.6.0

- Fix Wasm/WebGPU kernel argument addressing above 2 GiB, including large Qwen3 loads.
- Fix float64 sine range reduction in shared codegen, preserving the full
  significand and covering finite double exponents without native-sine bypasses.
  Make Wasm scalar float-to-integer casts nontrapping, matching SIMD casts.
- Make CUDA graph-cache ownership weak while live JIT graphs retain their scratch
  buffers. Avoid temporary owning UOps during JavaScript JIT input inspection.
- Add `models.Transformer.fromGGUF` for validated cached generation; generic
  `Model.fromGGUF` remains unchanged.
- Require C ABI107/PGIR22 (reads PGIR19). Add Model integer controls and transient
  state, with admission before mutation.
- Add the `kernels: true` runtime option for CPU, Wasm SIMD128 and tiled WebGPU GEMM.
- Remove context-registry native/Wasm adapters; see the root changelog's C
  migration table. `POLY_KERNELS` is sampled once per runtime.
- Add `Model.fromONNX()` for fixed or explicitly specialized inference graphs.
- Remove ordinary WebGPU per-dispatch waits. Decompose Wasm transcendentals and
  retain eligible four-lane accumulators as vectors without reordering reductions.
- Fuse sampling with decode and specialize full prefill chunks. Qwen3 GGUF import
  accepts `cacheCapacity` and `prefillChunkSize` for cached Transformer use.
- Add `models.Transformer` for cached C-backed generation, including WebGPU.
  `reset()`/`resetAsync()` clear KV without rewinding sampling. Bundles preserve
  RNG state and start with empty KV. Constructor options accept `modelType`.

## 0.5.2 (2026-09-19)

This release requires C ABI101; PGIR19 and PGPM10 are unchanged. Intermediate
ABI numbers below describe development checkpoints, not package requirements.

- Reject duplicate checkpoint weights without rejecting unknown GPT-2/Qwen3
  weights. Successful imports no longer print diagnostics unless debugging is enabled.

- Preserve execution of imported programs with incomplete optional estimates;
  missing counter metadata no longer makes successful execution report failure.

- Reduce native, Wasm and WebGPU replay allocation churn through shared
  estimate preparation, fixed launch metadata and device-name scratch storage.
  Dynamic bindings and Asyncify execution contracts are unchanged.

- Preserve wide integer UOp constants converted from Numbers in native and
  Wasm runtimes without an overflowing int64 cast.
- Cache shared-core CUDA graph estimates while preserving changing symbolic
  bindings, reducing native CUDA JIT replay overhead without changing public APIs.
- Add shared-core CLIP, ViT, DINOv2 and DINOv3 ViT builders and HF imports.
  Qwen3 owns its rotary tables; newly imported models need only token input x.

- Require ABI101 for shared Model AUX helpers and removal of unused C layer
  constructors. Import-only model calls report the supported loader, including
  Async calls. Shared AUX copying is instrumented for Wasm suspension.

- Bind C ABI100's scoped UOp names in native and Wasm backends. JavaScript
  method names are unchanged; dtype-ID adapters delegate to typed C APIs.

- Consolidate C construction at ABI97: use poly_model_from_config for JSON or
  the existing typed poly_mlp_into/poly_gpt2_into/poly_qwen3_into entries. Explicit
  NULL requests an owned context. Remove per-type JSON/no-context aliases and
  their empty headers. Add the registry-discovered DistilGPT2 six-block preset,
  reusing GPT-2 topology and checkpoint mapping with no frontend factory code.

- Share Tensor cross-entropy and Model losses in C; consolidate activation and
  initialization helpers. Replace the separate import registry with model-type
  capabilities exposed by models.list(). Reject mismatched checkpoint shapes;
  only GPT-2 position tables opt into leading-axis cropping. ABI96 replaces
  poly_model_family_name with poly_model_type_name and adds capability queries.

- Sequential/Graph accept typed and bounded-leading-dimension inputs plus shared
  embedding, normalization, RoPE, attention, cast and permute components (ABI95).
  WebGPU construction uses the existing Async factories and shared C path.

- Shared C family dispatch (ABI94), GPT2 exposure and tagged Model configurations.
  Checkpoint-required models reject execution/export before complete weight
  initialization. Canonical bundle re-save and named input/objective diagnostics.

- Uniform Model `place`/`placeAsync` preserve exact native CPU identities through
  C ABI93. Wasm maps plain CPU to WASM, not CPU ordinals; invalid placement rejects.

- Fix interpreter numeric STORE conversion and Wasm scalar conversions; reject
  mismatched vector stores. Preserve batched Model module cuts across placement
  and export/import on native, Wasm and browser runtimes.

- Reclaim retired storage on subsequent readback without scanning on every
  JIT replay. Cover direct and final-view disposal in native, Wasm and browser
  tests, preserving deferred release during asynchronous work.
- Avoid shared-core collection on already-backed Tensor realization. Add a
  shared native/Wasm/browser JIT-plus-readback regression.
- Stop shared-core shape inference at cached ancestors, avoiding repeated
  traversal of retained graphs without changing logical-policy behavior.
- Keep native N-API callback references per worker environment. Preserve loaded
  Linux addon code needed by thread-local cleanup after workers exit.
- Fix shared CPU compiler cache races across worker runtimes.
- Fix NaN simplification, RNG policy transitions and invalid padded integer
  division/remainder on the shared core path.
- Clarify GCC/Clang requirements and worker runtime ownership.

## 0.5.1 (2026-09-17)

C ABI92 and artifact formats are unchanged. Wasm/INTERP mixed-dtype raw stores
remain a known limitation; portable custom kernels must cast explicitly.

- Reject unknown Tensor constructor options, including the previously ignored
  `shape`; use `.reshape(...)` instead. No new shaping API.
- Fix native CPU custom-kernel vector stores that could reinterpret integer
  bits as floats. Explicit UOp casts remain supported.
- Correct runnable Node/browser examples and keep the frontend guide detailed.

## 0.5.0 (2026-09-16)

Node and browser packages use version 0.5.0 with C ABI92, PGIR19 and PGPM10.
Registered parity debts remain open. Intermediate ABI/format versions below
describe individual development changes, not the final package requirements.

- Fix symbolic empty CPU-alias construction on Wasm and unsigned heap addresses
  above2GB. Model interpreter storage no longer retains a redundant host shadow.
  Browser Qwen acceptance uses explicit async invocation and declared inputs.
- Await WebGPU device-map placement through Asyncify before releasing argument
  storage or admitting subsequent runtime work, matching uniform placement.

- Route Tensor attention and dropout through shared C NN owners on native/Wasm
  (ABI92), preserving training/GQA/mask options and RNG semantics. Fix C model
  half-precision SDPA, Llama's omitted HF epsilon and rejected-bias status.

- Add queued importWeightsAsync with owned checkpoint bytes and reject synchronous
  WebGPU replacement. Await bound-program import readback. Ordinary C Model storage
  no longer requires persistent host shadows; raw C family initializers remain explicit.

- Release internal Tensor readback temporaries on success and failure, including
  batched/async reads, without relying on garbage collection or disposing inputs.

- Llama HF loading accepts either stored name of tied embedding/head weights;
  shared native/Wasm/WebGPU regressions cover head-only archives. ABI91 unchanged.

- Add models.Llama/LlamaAsync backed by the shared C builder and HF loader.
  Verify fixed-window logits, scaled RoPE and tied state on Node/Wasm/WebGPU.
  Requires ABI91; cached generation is not included.

- Reject truncated or allocation-failed IR metadata imports while preserving
  existing Runtime owners. Verify repeated import reclamation on native, Wasm
  and WebGPU, and owned output lifetime after Model disposal.

- Fix chained view assignment through pending writes without buffer identity.
  Preserve Tinygrad's read-order semantics across logical policies and frontends.
  Reject malformed PARAM slots during metadata collection without dropping the
  pre-lowering or cached-CALL safety checks. ABI/artifact versions unchanged.

- Reject foreign Tensor realization before reading handles across native/Wasm
  runtimes. Shared core fixes preserve no-kernel typed views of realized storage;
  WebGPU buffer-offset limitations remain unchanged.

- Capture shared-state Model evaluation/training forwards, including BatchNorm
  and private RNG. Restore authoring roots/modes and reject asynchronous execution
  inside capture. C ABI90; optimizer configuration remains explicit on load.

- Model.fit/fitAsync supports bounded batch sizes, explicit remainder:'keep',
  and device Tensor datasets. Keep slices inside the existing async queue and
  release current-batch handles on success or failure; no host dataset readback.

- Reject empty Model input rows before other input writes. Check Wasm Model
  entrypoint/loss/output allocations and release partial marshalling on failure.

- Preserve symbolic dimensions in Tensor.empty and Model signatures; calls and
  training steps bind concrete leading extents. Keep owned outputs stable across
  calls and portable imports. Route mean through C. Require ABI89/PGIR19.

- Accept Model host inputs as {data, shape}, validating dimensions in C before
  writes. Add fit batchSize for ordered host datasets, explicit remainder drop,
  integer epoch validation, and fitAsync for WebGPU with whole-loop ownership.
  Flat TypedArray calls remain supported. Require C ABI88.

- Model call/forward and Async variants accept Tensor inputs and return owned
  device Tensor snapshots. Mixed arrays/Tensors are supported; array-only calls
  are unchanged. Share training admission and preserve queued input lifetime on
  WebGPU. Require C ABI87.

- Family factories and HF/GGUF loaders use their bound Runtime context.
  Reject pending async work before synchronous Wasm construction; preserve
  interpreter staging and deferred WebGPU placement. Reclaim construction Tensor
  handles and reject zero-head transformer configurations. Require C ABI 86.

- Portable Model.load/fromBundle/fromIR use their bound Runtime's C context.
  Imports keep independent state and tied aliases; WebGPU retains synchronous
  staging and deferred placement. Reject busy fromIR calls. Require C ABI 85.

- Add Node Model.save(path, options), saveAsync(path, options) and Model.load(path)
  alongside byte APIs. Browser paths reject without filesystem dependencies.
  Add metadata-only Model.summary and reject declared async author/loss callbacks
  before invocation. Exercise named-output linear examples across native/Wasm.

- new Model(source, options) accepts functions/objects with forward(inputs);
  tagged Sequential/Graph configurations dispatch to existing C family builders.
  fromCallable/fromCallableAsync replace trace/traceAsync. Object state collection
  uses getStateDict unless params overrides it. Remove state; isParam=false in
  params selects AUX. Add bundle save/load/saveAsync and optimizer string names.

- Use explicit device options, then POLY_DEV, then DEV. Remove POLY_DEVICE and
  reject unsupported target fields. Node-Wasm imports BEAM/NOOPT once per module
  without resetting existing runtime policy; POLY_DEBUG overrides DEBUG.

- Add Tensor.const for scalars/UOps; explicit UOp dtype requests cast the graph.
  Empty DISK storage retains its full identity without host I/O, including in
  Wasm graph construction. File execution remains native-only. Require C ABI84;
  package0.5.0 unchanged. Reject failed UOp casts rather than constructing zero.

- Count cold-WebGPU snapshot writes exactly once, matching warm writes;
  failed replacement preserves both storage and cumulative transfer counters.

- Protect JIT replay inputs aliasing captured outputs through the shared C core.
  Reject capture-time Tensor host reads, including async and batched readback.

- Require C ABI83 across native and Wasm; remove the no-op cache-flush binding.
  `canRun` rejects operation-specific probe budgets as not evaluated.

- Fix shared-core bitcast-view assignment on native/Wasm. WebGPU unaligned
  offset views remain unsupported; test rejection separately from aligned execution.

- Add `runtime.clearScheduleCache()` across native and Wasm. Clearing releases
  schedule-cache ownership without collecting or clearing other caches. Reject
  disposed/closing runtimes and pending WebGPU work; live Model/JIT owners stay.

- Add RMSNorm, Embedding, Dropout, BatchNorm, Conv1d/ConvTranspose1d/2d,
  InstanceNorm, LSTMCell and LARS/LAMB/Muon. Linear/normalization/LSTM and
  optimizer graphs use shared C programs on native and Wasm backends.
- Preserve Tensor learning-rate handles, require training mode before optimizer
  effects, and honor AdamW's weight_decay spelling. Add named state loading
  and preserve root/underscore paths in state discovery.
- Route LayerNorm/GroupNorm/BatchNorm through shared C programs with actual
  bound reduction denominators. Allocate empty
  Tensor storage before readback; initial bytes are unspecified. Reject
  unsupported Model optimizer kinds without replacing existing state.

- Fix native X86 non-finite isclose results in the shared encoder; verify both
  equalNan settings in the shared frontend suite. Wasm/WebGPU encoding is
  unchanged, and WebGPU's documented non-finite limitation remains explicit.

- Fix the shared native X86 renderer's gated vector-address selection,
  restoring GPT-2 forward/training; browser/Wasm execution is unchanged.

- Honor the CPU→Wasm alias in Model.place and Model.setDeviceMap, matching
  Tensor placement. Preserve exact graph device names and reject unsupported
  explicit targets. Correct shared tests to distinguish aliases from backends.

- Add real-WebGPU controls for rejected Model calls/writes and JIT callback failures during disposal. Verify queue recovery, unchanged state after invalid writes, and released async leases. Runtime behavior is unchanged.

- Core: complete half LOG2/SIN and integer late rewrites; remove the unsupported non-uint64 THREEFRY branch and reject failed kernel CALL publication. Shared C/Wasm execution path retained; no JS API, ABI or package-version change.

- Core: preserve complete ordered loop dependencies and extraction metadata; reject failed compiler replacements. Eleven graph/failure controls pass in sanitized Wasm, with affected Node CPU/CUDA/Wasm and browser/WebGPU coverage. No JS API or package-version change.

- Core: correct symbolic indexing, scalar staging and movement coordinate arity. Shared Node/Wasm/WebGPU execution coverage uses the existing C/UOp interface; this does not add symbolic bounds to JS Tensor.shrink. ABI and package versions unchanged.

- Core: correct FUNCTION gradient/shape publication, movement admission, symbolic flatten and UNSHARD dtype forwarding. Shared Node, Wasm and WebGPU gradient/Model checks pass. No new JS API or package-version change.

- Core: preserve root gradient seeds, tuple slots, symbolic reshape dimensions and reverse COPY devices; propagate target-walk allocation failure. Affected Node, Wasm and browser/WebGPU controls pass. ABI and package versions unchanged.

- Add UOp.bind with signed64 BigInt/safe-Number admission and require core ABI80. Preserve wide scalar execution in native/Wasm and integer diagnostics on wasm32; WebGPU retains 32-bit scalar uniforms. Package version unchanged.

- Core: share scratch timing buffers between BEAM and postcompile local-workgroup selection. Preserve the fixed-workgroup WebGPU path and waited Asyncify execution. No JS API or package-version change.

- Core: correct launch admission, CALL access metadata and waited execution accounting; reject overflowing lane-binding storage. No JS API or package-version change.

- Preserve long scalar bounds in UOp diagnostics without a fixed-buffer overflow in the C formatter.

- Add pg.uop.variable with typed scalar bounds through the shared C constructor. BigInt endpoints preserve wide integers in Node and Wasm; UOp string output exposes core metadata. Require ABI79 and graph formats PGIR18/PGPM10. Package version and runtime integer-binding limits are unchanged.

- Core: correct derived uint64 bounds and exact-interval allocation-failure cleanup, verified in native and sanitized Wasm builds. No JS API or package-version change.

- Fix shared INTERP scalar reads, CUDA scalar argument packing, and JIT input-preparation failure handling. Node, Wasm and real WebGPU checks pass; package version unchanged.

- Fix shared runtime buffer allocation/COPY semantics and wasm32 arena alignment. Add strict arena/runtime sanitizer coverage; Node, Wasm and real WebGPU copy/lifecycle checks pass. Package version unchanged.

- Correct shared compiler launch-limit and reduction-matcher admission; discard incomplete range-shrink decisions on inspection failure. Node, Wasm and real WebGPU checks pass; package version unchanged.

- Follow Tinygrad v0.14.0 core contracts; fix concatenation through vector gated loads and Wasm SIMD scalar-predicate selection. Node/Wasm/browser regressions cover the repaired path. Package version unchanged.

- Reject unsupported Tensor device names before construction, cloning or transfer; unknown names and unsupported accelerator ordinals no longer fall through to AUTO. Python already rejects these requests. No multi-GPU support is implied.

- Native and Wasm adapters require C ABI78 for exact LOCAL stage integer metadata. Portable/bound graph formats are PGIR17/PGPM9; older versions are rejected. Package version remains0.4.2.

- Correct shared schedule slot bounds, graph count admission, buffer-limit failure propagation, and precompiled STORE-value dependencies in native and Wasm cores. ABI/package versions unchanged.

- Stop retaining CPU shadows during buffer readback; returned arrays remain independent copies. Reject invalid transfer extents and missing allocator callbacks. Range-cache allocation failure now follows the existing fatal-OOM policy instead of overflowing or reporting an empty range set. ABI/package versions unchanged.

- Add isolated tarball-install checks for native execution, actual compiler failure with Wasm fallback, Model roundtrips and installed export resolution. Runtime APIs and package version unchanged.

- Fix shared reduction lowering: preserve complete loop tuples and outer dependencies, discover mergeable ENDs from the graph, preserve cloned range metadata, and fail cleanly on local scratch allocation failure. Grouped reductions no longer bypass LOCAL staging when non-group loop counts exceed Tensor rank. LOCAL stage integer identity remains registered parity debt; ABI and package versions are unchanged.

- Shared compiler fixes preserve exact ordering and failure propagation, literal LOCAL admission and SHRINK reindex topology across native/Wasm. Native X86 hexadecimal compilation matches byte/whitespace and strict error semantics. ABI and package version unchanged.

- Add C-backed `runtime.ignoreBeamCache` with live/idle and int32 validation in Node and Wasm (ABI77; package version unchanged).

- Fix Wasm execution of scalar runtime arguments: load the int value from the shared C runner argument rather than passing its address to the kernel.

- Expose runtime.beam through the native/Wasm C compiler (ABI76; package version unchanged). WebGPU searches use optional device timestamps; ordinary execution remains available without that feature. Shared scheduler fixes honor explicit options and preserve symbolic divisible bounds.

- Require ABI75 for transactional C buffer attachment. Wasm host writes reject allocation failure before address-zero access; cold WebGPU registration preserves the previous binding on failure. TypedArray inputs still copy. Package version unchanged.

- UOp.device and Tensor.device expose exact physical metadata, including arrays and null for deviceless expressions (ABI74), retaining the Wasm CPU alias. Fix deviceless assign/index/gather/scatter admission through the C owner; remove duplicate result-device inference. Package version unchanged.

- Shared native/Wasm lowering avoids undefined float64/FP8-FNUZ arithmetic and rejects range scratch allocation failure without changing PCONTIG or retaining partial compiler state.

- Preserve full native DISK paths and filename case in Tensor transfer; chained file copies and readback use C storage. Match configured dtype composites and reject unsafe buffer-copy callbacks (ABI73). Wasm retains its CPU execution alias and requires host-provided bytes for file input.

- Expose runtime.defaultFloat/defaultInt through shared native/Wasm C policy. Fix float shifts, range overflow admission, unknown rand options and integer/bool randn output (ABI72; package version unchanged).

- Expose runtime.noopt through native/Wasm compiler policy and cache keys. Fix scalar reduction axes and virtual weak realization; add shared C einsum scalar/ellipsis/uppercase construction and accumulation.

- Shared C avgPool2d, maxPool2d ceil/indices, maxUnpool2d, interpolate, convTranspose2d, and Tensor.invalids for native/Wasm.

- Add Tensor.setitem through the shared C indexing owner, writable grad references, and binaryCrossEntropy reduction selection. Preserve paired/scalar indexing, ordered duplicate writes, detached write aliases and weak RHS admission. Retain both int64 words in Wasm dimension/stride marshalling and shape reads.

- Add shared C pointwise math/comparisons, copysign/lerp, weighted binaryCrossEntropyLogits and nllLoss reductions on native and Wasm. Correct narrow casts/intermediate arithmetic in Wasm/WebGPU, and negative float-to-narrow conversion in INTERP. WGSL divergence PG-DIV-008 fixes the pinned renderer's lost narrowing without changing Tensor graphs.

- Add C-backed all/any/cumsum/cumprod/cummax/cummin across native, Wasm and WebGPU. Fix product/nested-scan gradients and interpreter IF masks. WGSL NaN truthiness remains a documented backend limitation shared with the pin.

- Reject out-of-bounds shrink through shared C validation on native, Wasm and browser paths; match boolean minimum's XOR graph without changing unary min.

- Use the shared C min reduction for integer boundaries and positional/options axes. Preserve NaN for scalar negative fractional powers and exact 64-bit minimum storage across native, Wasm and browser execution.

- Add maxShape/maxNumel, optional null shrink axes, shrinkTo/padTo, and identity-preserving full slices and empty-axis flip across native, Wasm and browser backends.

- Add Tensor.elementSize/isFloatingPoint metadata queries; weak dtypes reject storage-width queries without materialization.

- Construct null as scalar zero; support Number/BigInt integer-list encoding with width truncation. Reject ragged lists, nonfinite integer-list values and weak storage before import.

- Fix copyFrom on fresh host inputs, logical='never' and pending assignments; preserve current storage identity. Add copyFromAsync with input snapshots and runtime-lifetime protection for WebGPU materialization.

- Core: preserve weak-lowering resource/address tags and discard tags on fresh committed literals, matching the pinned graph rules.

- Core: correct requested UNSHARD boundaries, virtual/ALU output admission, and training-marker/shared-parent call construction; preserve fresh Model initializer import through explicit storage.

- Core: preserve invalid markers during promotion/lowering and correct UNSHARD/MSELECT storage-identity queries.

- Add C-backed `models.Sequential/Graph` and `SequentialAsync/GraphAsync` factories; WebGPU construction keeps Runtime ownership admitted until Model publication.

- Rename Instance to Model without compatibility aliases; keep training on Model (introduced in ABI68).
- Add named copied reads/exact typed writes, binding/entrypoint metadata and one-time trace/traceAsync capture. Queued writes snapshot caller bytes.
- WebGPU fromTensors/fromBindingsAsync/traceAsync initialize the device and retain construction ownership through Asyncify snapshot work.
- Fix tied-parameter freeze/unfreeze, selected-objective training/cache behavior, uniform placement and persistent AUX export.

## 0.4.2 (2026-07-06)

### Added
- Like/normal factories, product/log reductions, normalization, exact GELU, shape helpers, padding modes and sparse-loss options across Python/JS with shared C owners.
- Sync-first default JavaScript API: `require('polygrad').Tensor`, synchronous `create(...)`, synchronous CPU/native/WASM readback, and explicit `createAsync(...)` / `toArrayAsync()` paths.
- Split browser bundles: `polygrad.sync.*` for normal sync startup and `polygrad.async.*` for explicit async WASM startup.
- Package export tests covering Node CJS, Node ESM, browser-condition imports, sync browser subpaths, and async subpaths.

### Fixed
- WebGPU initialization is lazy and happens at async realization/readback rather than runtime construction.
- WebGPU `caps.f16` now reflects `shader-f16` support after lazy device initialization.
- C WASM tests probe Node relaxed-SIMD execution instead of hardcoding a V8 flag, and WASM matmul emits relaxed-madd with the correct `(lhs * rhs) + acc` operand order on the ABT path.

## 0.4.0 (2026-07-05)

### Added
- `Tensor.customKernel(...)` with public UOp helpers, grouped stores, reductions, comparisons, unary ops, compile/JIT replay, and repeated input mutation coverage.
- Structured tensor APIs for gather/scatter, sort/argsort/topk, linalg solve helpers, typed readback, and stable input updates.
- Browser/WebGPU, JS WASM, native CPU/x86, and native CUDA coverage for common tensor and custom-kernel paths.
- Browser and Node benchmarks for jax-js WASM comparisons, matmul, model-shaped kernels, and Qwen3 smoke tests.

### Changed
- C ABI71 includes the Tensor extensions and compiler-policy accessors; package versions remain unchanged.
- `create({ core: 'native', device })` now honors the requested device in runtime construction and instance placement.
- Browser/WebGPU continues through the unified C WASM runtime path rather than separate JavaScript executors.

### Fixed
- Select rounded division after promotion; preserve uint64 scalar/full literals, STACK alias gradients, and strong-typed storage when cloning weak computations. Reject invalid factory shapes and avoid narrowing movement sizes/offsets to int32.
- CUDA compiled replay now rebinds custom-kernel producer outputs for downstream compiled consumers.
- WebGPU WGSL rendering now handles `COPY`/`UNROLL`-wrapped multi-output custom-kernel stores and selects the correct lane for unrolled/vector values.
- WASM and x86 lowering fixes for larger custom-kernel reductions and vector/lane rendering.
- `canRun()` now reports sort, argsort, and topk support consistently with direct execution.

## 0.3.0

### Changed
- Aligns the npm package with the current shared C core generation and Python frontend release.
- Ships the unified realization/runtime path, Instance/model/optimizer APIs, and updated browser/WASM artifacts.

## 0.2.0

Merged `polygrad` (WASM) and `polygrad-node` (koffi FFI) into a single package.

### Breaking changes

- Package entry point is now `await polygrad.create()` returning a `PolyRuntime`.
  The old `init()` + global `Tensor` export is removed.
- Native backend uses Node-API (N-API) instead of koffi. No runtime dependency on koffi.
- `Instance` API (model loading, training, weight I/O) is deferred to 0.3.0.

### New

- `polygrad.create({ target, device })` -- async factory returning `PolyRuntime` with runtime-bound `Tensor`.
- Backend auto-detection: native (N-API addon) preferred, WASM fallback.
- `POLY_TARGET` and `POLY_DEVICE` env vars to force runtime selection (`POLY_BACKEND` still works as a compatibility alias for `POLY_TARGET`).
- Best-effort native build on install (never breaks `npm install`).
- Browser support via dedicated browser bundles in `dist/polygrad.js` and `dist/polygrad.mjs`.

### Target selection

| Environment | `target: 'auto'` | `target: 'native'` | `target: 'wasm'` | `device` |
|---|---|---|---|---|
| Node.js with addon | Native | Native | WASM | `cpu` today |
| Node.js without addon | WASM | Error | WASM | `cpu` today |
| Browser | WASM | Error | WASM | `cpu` today |

## 0.1.0

Initial release as two separate packages (`polygrad` + `polygrad-node`).
