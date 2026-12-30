# Changelog

## 0.9.0

If you set `POLY_LIB`, update the shared library with the package. Rebuild
native extensions for C ABI 110. The frontend revision remains 1.

- Updated the Tinygrad reference to v0.15.0. Conditional kernel loops
  (`BACKEDGE`) remain unsupported.
- **Behavior change** for integer tensors. With a zero divisor, `//`
  returns zero and `%` returns the numerator. The smallest signed integer
  divided by `-1` wraps to itself with remainder zero. These operations
  no longer raise an execution error.
- Fixed ascending `uint64` sort, `argsort` and smallest-`k` selection when
  the axis length is not a power of two. Padding could replace real values
  and give incorrect indices.
- After `replace()`, two former views can hold independent weights even
  when their new initializers are equal. Updating one leaves the other
  unchanged. Existing views keep the old value.
- Python `pad` and `pad_to` now convert integer fills on floating tensors
  without wrapping them to signed 64 bits first.
- X86 now rejects custom kernels that store a value of the wrong dtype.
  Use an explicit `cast` for numeric conversion or `bitcast` to preserve bits.
- Keep reshaped gradients independent when clipping one of them. Views
  of the same result still share storage. Register weights before building
  the loss to distinguish separate parameters with equal initializers.
- Adam, AdamW and LAMB reject nonfinite or negative betas and values
  that round to 1 or higher in FP32 before updating state. Values near
  1 (around 0.999999 and above) can still distort early updates.
- Repeated calls to a precompiled function now return independent results.
  Bound scalar arguments update on JIT replay. Nested precompiled calls,
  `svd()` and custom kernel gradients work inside functions.
- Fixed nonfinite sigmoid gradients and `binary_crossentropy` at saturation.
  Some single-layer FP16 loss and gradient workloads can run slower.
- Fixed large float32 sums, means and gradients that could stop accumulating
  at 16,777,216 when no exact split was available.
- A single float32 sum can now use a padded split from 32,768 terms
  by default. For multiple outputs the padding threshold remains
  16,777,216 terms per result. Uneven row and column means below that
  threshold can still accumulate rounding error.
- Fixed FP16 division by tiny nonzero values and large scalar constants.
  CUDA rounds the quotient once. Long chains of tensor divisions can run slower.
- Preserve separate multiplications when combining scale factors would
  lose precision in the subnormal range, underflow to zero or overflow.
- Adam, AdamW and LAMB promote FP16 gradients before computing FP32
  moments. They combine FP32 divisions when the denominator stays in the
  normal range, which can change rounding. LARS and LAMB compute FP16
  parameter and update norms in FP32.
- Saved programs with integer division or remainder use PGPM 11. The
  portable model format is unchanged.

In the Python CPU benchmark with 96 or 256 parameter tensors, the first
SGD or Adam step took 3–7% longer than in 0.8.2. Steps four through six
were 10–83% faster. Including startup, six training iterations took up
to 6.3% longer (SGD with 96 tensors, median of six paired runs).

## 0.8.3

If you set `POLY_LIB`, update the shared library with the package. The
bindings require frontend revision 1 and C ABI 109.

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
- Rebind contiguous slices to the current JIT input on replay. Keep Python
  Tensor owners alive through capture when garbage collection runs.
- Preserve pre-write values for eager gradients through in-place updates
  and custom backward callbacks. Build the gradient before realizing the
  write. JIT and Model capture now explain when an out-of-place expression
  is required.
- Use the actual gradient dtype for mixed-dtype seeds so `item()` and
  `numpy()` agree.
- Update symbolic output sizes on JIT replay. Bind nested tensor inputs by
  path, including dictionary keys and dataclass fields. Returned inputs and
  views refer to the current call's storage.
- Fix JIT capture when a matrix product and another operation share a
  slice, including slices reinterpreted with `bitcast`. Report unresolved
  call arguments separately from empty captures.
- Restore nested `Context` settings on exit. `Context(JIT=0)` runs the
  original function without advancing capture or replay.
- Preserve storage during device placement, optimizer updates and rollback
  after a failed Model import.
- Preserve valid lanes in padded, unrolled reductions. Avoid checked integer
  division and remainder faults in inactive lanes. Recompute cached searches
  when padding or search limits change.
- Return false for floating-point `<=` and `>=` when either operand is NaN.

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
- Use `rt.clear_caches()` on an idle runtime to release schedules and
  compiled kernels while keeping live Models and JIT captures usable.
- Reduce TinyJit replay work for positional tensors and literal views
  while retaining buffer, view, variable and duplicate-input checks.
- Try experimental `create(partition="cost")` for kernel boundaries and
  `Context(POLY_TUNE="static")` for loop prediction. Set a budget from
  1 to 8 to time alternatives against the heuristic. The defaults remain
  `base` and `heuristic`. Positive `BEAM` takes precedence over tuning.
  Changing reduction order can change rounding.
- Guard padded reductions that already have fill masks and preserve valid
  lanes in padded matrix products, including CUDA Tensor Core paths.

## 0.8.1

- Import `TRAINING` directly from `polygrad`. It refers to the same flag
  as `polygrad.helpers.TRAINING`.
- Remove the obsolete `loaders/import_error.h` header from the packaged
  extension SDK. It declared functions removed in 0.8.0. Use the diagnostic
  API in `core.h` for model import errors. The C ABI stays at 109.

## 0.8.0

This release introduces runtime errors for integer division or remainder with a
zero divisor or the dtype's signed minimum and -1 as operands, tightens Model
checkpoint replacement to require complete persistent
state, speeds up NumPy readback and JIT input validation, and fixes compiler,
math, and residency defects.

- **Migration for batched matrices.** In Python, `x.T` and
  `x.transpose()` now swap axes 0 and 1, matching Tinygrad. Shape
  `(2, 3, 4)` becomes `(3, 2, 4)`. Use `x.transpose(-2, -1)` to swap
  the last two axes. The default call now raises on scalars and vectors.
- Add `Tensor.nonzero`, `masked_select` and `multinomial`. Pass `size=` to
  the first two methods during JIT capture to avoid a host read.
- Accept `dtype=` in `einsum` and `const_like`, and Tinygrad keyword names
  on binary operations, losses, `nn.Embedding` and `nn.state.TensorIO`.
- Add `nn.state.safe_save`, `Device.default`, `Device.get_available_devices`
  and the `PYTHON` device alias for `HOST`.
- Add `Tensor.from_blob` for writable, aligned CPU storage. Keep the
  allocation alive through all views, deferred operations and JIT replays.
- Expand UOp traversal, inspection, substitution and kernel construction.
  Use `UOp.substitute(..., enter_calls=True)` to rewrite call bodies.
  Add `UOp.quick_gelu`, `swish`, `tan` and `isfinite`.
- Support JIT closures without Tensor arguments and reduce replay overhead
  when no explicit variables are passed.
- Enable fused updates for SGD, Adam, AdamW, LARS and LAMB with `fused=True`.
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
- Add Tensor methods and `polygrad.linalg` functions for SVD, symmetric
  eigendecomposition, pivoted LU, determinants, pseudoinverses, norms,
  rank, condition numbers and Newton–Schulz iteration. Gradients of
  individual singular vectors and eigenvectors require separated values.
- Change `lstsq` to apply the relative cutoff to singular values directly.
  Earlier versions applied it to their squares. A float32 diagonal system
  with entries 1 and 0.001 now retains both directions by default.
  `lstsq` and `pinv` default to `1e-5` for float32 and `1e-12` for
  float64. For consistent rank estimates, set the same tolerance on
  `matrix_rank(rtol=t, atol=0)` and both solvers.
- Use `x.qr(stable=True)` to scale columns before QR on extreme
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
  Set `POLY_GATHER_COLLAPSE=0` before import for the default runtime, or
  before creating a new runtime, to use the original split policy.
- Support an explicit dtype in `softmax`, `log_softmax` and `softmin`.
  Subtract the maximum before casting to match Tinygrad v0.14.0.
- Accept positional device and dtype in `Tensor`, the `x=` operand in
  `matmul` and positional dtype in `arange`, `linspace`, `eye` and `full`.
  Keep `matmul(other=...)` for existing callers. Add `allclose`, `nbytes`,
  `empty_like`, `randn_like` and `var_mean`.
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
- Defer default C context allocation until frontend imports succeed and release
  contexts when runtime initialization fails.
- Connect `Context(DEBUG=..., MAX_KERNEL_BUFFERS=..., TRANSCENDENTAL=...)` to C
  compiler policy shared by native contexts and restore settings on scope exit.
  Honor `MAX_KERNEL_BUFFERS`
  with `POLY_MAX_KERNEL_BUFFERS` precedence.
- Implement `TRANSCENDENTAL=2` for SIN/EXP2/LOG2/SQRT with separate matcher,
  program and BEAM cache entries. Forced SIN on WebGPU remains unsupported
  because its decomposition introduces uint64 operations that WGSL cannot
  render, matching pinned Tinygrad.
- Preserve Python Tensor aliases and parameter identity for `//=`, `**=`,
  `&=`, `|=`, `^=`, `<<=`, `>>=` and `@=` by routing updates through `assign`.
- Evaluate Python boolean UOps by value and reject unresolved symbolic booleans
  instead of treating a live C handle as true.
- Fix `split` and `chunk` handling of oversized, empty and invalid sizes,
  preventing silent truncation and preserving pinned Tinygrad's return types.
- Preserve caller-owned realized buffer residency when `Model` construction
  rejects a named state binding before snapshotting.
- Return `NULL` cleanly on allocation failure in `poly_model_config_new` and
  `poly_model_config_from_json`.
- Preserve floating sort values and stable indices for NaNs, signed zeros and ties.
  Large floating sorts combine compare-exchange steps to reduce intermediate writes.
  Correct off-axis integer sort indices and X86 negation of zero.
  For floating `acosh`, inputs below -1 return NaN in the forward pass and
  the same backward result as Tinygrad and PyTorch. The gradient at -1 is +infinity.
- Lower bounded 64-bit masked gather indices correctly on WebGPU and other devices
  using integer emulation. This fixes top-k threshold sampling at width 1,024.
- Isolate Python JIT authors, training-mode overrides and context teardown across independent runtimes. Interrupted captures release their native owner.
- Release dead Python Tensor registry entries during collection and repair the CIFAR example's learning-rate schedule.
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
- Encode strings containing embedded NUL through the length-aware C tokenizer.
- Keep independently initialized parameters in separate storage during
  realization. Updating one LSTM weight could overwrite another when training
  with Adam in eager or JIT mode.
- Fix a one-byte stack overrun when parsing a rank-64 `einsum` operand.
- Prevent integer wraparound in `sinh`, `cosh`, `asinh`, `acosh`, `atanh`,
  `softsign`, and `hardswish` on integer and boolean inputs. Correct `binary_crossentropy`
  for integer and boolean targets.
- Fix `isclose` for mixed signed and unsigned integers and for floating-point
  comparisons against the minimum signed integer. Adjacent large integers
  remain distinguishable at zero tolerance.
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
- Require complete persistent state for explicit Model checkpoint replacement,
  including auxiliary and optimizer buffers. Report the missing or mismatched
  tensor before writes; retain legacy bundle-loading behavior.
- Reject checkpoint export when persistent state cannot be encoded, instead of
  silently omitting weights. Unsupported FP8 state now produces an explicit error.
  JSON allocation failures also propagate, and the reserved Safetensors state
  name `__metadata__` is rejected during export.
- Extend opt-in AVX2 matmul coverage to common output widths such as 32, 256
  and 1024. New shapes have a work threshold; larger new shapes require a
  single CPU worker. Existing 4x24 selection stays unchanged.
- Reduce `numpy()` overhead through shared C readback preparation while
  preserving independent output copies and JIT capture restrictions.

- Preserve float16 rounding when a constant `where` result is widened in a fused kernel.
- Keep zero and non-finite inputs observable in floating self-division,
  multiplication by zero and self-subtraction. WebGPU arithmetic still follows
  its backend limits.
- Preserve input gradients for training dropout at `p=1`, without consuming RNG.
- Allow zero-width `unfold` windows on an empty axis.

- Reduce JIT replay overhead by using shared C input validation. Preserve shape,
  dtype, device, alias and symbolic-binding checks. Realize lazy inputs together
  and report expected/received signatures when a call is rejected.
- Read Tensor.item() scalars without constructing a NumPy array.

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
- Load sliced and stepped PyTorch checkpoint views correctly in Python.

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
  Python module-level JIT still requires Tensor arguments.
- Compose Models with bounded symbolic input and output dimensions when
  bounds and shared dimension identities match. Named state stays fixed-shape.
- Allow masked Tensor indexing graphs that use the Invalid sentinel, matching
  pinned tinygrad while preserving final-kernel validation.
- Add typed buffer arguments to extension methods with dtype, length, alignment
  and writable-overlap checks.
- Allow training Models to call child Models with frozen state while gradients
  flow through the child inputs.
- Preserve symbolic batch sizes and right-hand-side column counts in triangular
  solves, and construct Cholesky graphs one column at a time.
- Fix GPU errors in vector scaling and normalization when the scale comes
  from a reduction such as a sum of squares.
  Previously cached CUDA, HIP and WebGPU BEAM schedules are retuned on next
  use when `BEAM_COMPARE` is enabled (the default).
- Reject malformed PGIR kernel option counts before allocation and release only
  parsed options on failure, including IR inside Model bundles.
- Evaluate closed ONNX Loop carries of any shape once per iteration during
  import. Exported models retain named-state reads; initializers and generated
  checkpoint/readback data share the importer's 1 GiB data budget.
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
- Apply the same metadata validation to C setters and bundle restoration,
  rejecting duplicate keys, embedded NUL, nonfinite numbers and trailing text.

- Add managed C extension methods with strings, owned objects and ordered
  cleanup. The installed SDK supports borrowed Model arguments and optional
  native Model execution imports without frontend evaluator callbacks.
- Add `Model.set_metadata` / `get_metadata` with owner keys, protected core
  namespaces and exact finite binary64 bundle round trips. Reject duplicate
  metadata keys and embedded NUL; raw IR omits application metadata.
- Fix computed-state shapes during composition, integer dot output dtype,
  CPU BF16 rounding, and interpreter floating-point rounding and scalar bindings.
  Diagnose malformed integer environment settings before using defaults.
  Report requested UOp source counts when the 65,535 limit is exceeded.
- Reduce repeated metadata queries, buffer-view resolution and LINEAR temporary
  allocations. Batch output reads, cache recursive UOp digests, and release
  temporary gradient traversal storage.
- Fix HIP initialization, FP16 intrinsic selection, transfers and launch limits;
  HIP remains excluded from this release's acceptance matrix.

- Package headers and `python -m polygrad.sdk` for building C graph authors
  without a checkout. Separate construction compatibility from the core ABI,
  while preserving existing authors and rejecting missing required imports.

- Add Tensor `erfc`, `erfinv`, `ndtri`, `digamma` and `lgamma` methods backed by
  the shared C implementation, plus stable normal log-CDF `log_ndtr` and gradients.

- Improve error-function and inverse-normal accuracy, including small tail
  probabilities and center gradients. Fix log-gamma higher derivatives and
  negative arguments, and improve digamma precision in the shared C core.

- Read local safetensors checkpoints one tensor at a time; add `load_hf_sources`
  for caller-owned seekable files and upload directly to device storage.

- Fix X86 index crashes and incorrect selections, padded constants and native
  half-cast rounding using upstream corrections shared with JavaScript and C.
- Fix infinite log reductions, activation edge cases, max-gradient tie counts
  and integer variance. Preserve view assignments and correct repeated-axis
  einsum and single-element aligned interpolation.
- Backport tinygrad #18278 to preserve accumulator storage in emulated-float
  reductions, fixing invalid graphs in BF16 attention and looped max/min.
- Add Qwen3.5 text-backbone prefill and preserve F32/F16/BF16 checkpoint weights.
- Add composite Qwen3.5 text/image import, language heads and cached on-device
  sampling, including packed vision with explicit image-grid specialization.
- Add a public composition example for projected token embeddings and query/
  document masking, validated against Perplexity's Sentence Transformers pipeline.
- Fix negative-value sorting and padded pooling in finite-only FP8 formats.
- Add `nn.gated_delta_rule` for causal chunked attention with explicit state.
- Restore `IndexError` when concatenating scalar tensors.
- Fix training captured at batch size one when later batches can be larger.
- Improve native CPU tiling and multithreading for bounded batches, avoiding
  worker wake-ups for small runtime batches.

- Respect process CPU affinity and container CPU quotas for CPU and X86 workers.
- Add compiled partial-batch dropout and optional numerical embeddings to TabM.
  Saved models preserve training random state; inference shares parameters
  without dropout.
- Add `Model.set_optimizer_groups` for learning-rate and weight-decay schedules
  that preserve optimizer moments.
  Loaded grouped checkpoints reject training until their groups are reapplied.
- Preserve symbolic extents when concatenating Tensors.
- Generate array and multi-output layer bindings from the shared C declarations.
- Preserve long identifiers and expressions in generated CPU and GPU kernels;
  reject missing operands instead of emitting fabricated values.
- Synchronize shared compiler-setting access across native threads.
- Generate common bindings from C declarations; use shared C gradient discovery
  and variance. Integer variance values now follow the reference accumulator rules.
- Reject incomplete or misspelled weight checkpoints before changing parameters.
  Use `write_buffer` for partial updates.
- Reject float bitwise operands and unsupported interpreter operations in C.
- Use shared C implementations for `relu`, `floor`, `ceil`, `leaky_relu`,
  `mish` and `hardswish`, with integer precision and scalar-promotion tests.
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
- Add `Model.set_learning_rate(lr)` without resetting optimizer moments or
  rebuilding the training graph. Training storage follows Model placement.

- Inline existing Models during authoring capture, sharing weights across
  repeated calls and retaining Tensor slicing/sampling in the combined graph.
  Preserve child placement when the runtime's default device changes.

- Add `Tensor.sample_logits(temperature=1, top_k=0, keepdim=False)` for
  on-device sampling, including Model RNG capture and checkpoint resume.
  Top-k keeps threshold ties, avoids sorting small vocabularies and uses block
  candidates for large vocabularies.

- Compare tuned kernels with the default schedule before caching the selection;
  `Context(BEAM_COMPARE=0)` disables the comparison.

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

- Match Transformers checkpoint precedence: prefer a single file over an index
  within each format, while preferring safetensors overall.
- Avoid repeated traversal of unrelated model graphs when reclaiming temporary
  Tensor storage, without delaying reclamation or changing output ownership.
- Support long ONNX identifiers, format versions through 13 and bounded static
  loops with fixed-shape carried values. Unsupported format features,
  runtime-dependent loops and scan outputs are rejected.
- Increase the graph-rewrite worklist limit to match tinygrad for large imports.

- Select only standard checkpoint filenames or indexed shards. Downloads no
  longer fetch unrelated safetensors variants. Expose the shared selection as
  `polygrad.hf.plan_hf` for callers managing their own downloads.

- Load supported PyTorch ZIP state dictionaries through `Model.from_hf`.
  Prefer safetensors, fail on missing shards, and support pinned download revisions.

Known limit: large FP32 reductions can have position-dependent rounding error.
Qualify energy differences for probabilistic inference; use FP64 where supported
when the FP32 error budget is insufficient.

## 0.7.1 (2026-10-08)

- Models saved with 0.7.1 cannot be loaded by 0.7.0. Loading models saved by
  0.7.0 remains supported; existing graph-author extensions remain compatible.

- Add EmbeddingGemma 2 builders and HF import for text, image and audio embeddings,
  with config-based modality selection and portable Model bundles. Mismatched
  image/audio token counts are rejected before inference and after reload.

- CLIP zero projections now return finite zero embeddings and logits instead
  of NaNs, using the shared Tensor normalization with epsilon 1e-12.

- Fix `Tensor.tanh()` accuracy near zero through the shared C implementation;
  preserve signed zero and finite gradients for large finite inputs.

- Fix direct-X86 execution of kernels with more than 16 arguments, including
  larger PCA and neighbour-search graphs; preserve the existing C ABI.

## 0.7.0 (2026-10-06)

- Restore Tensor roots after failed realization, allowing compilation failures to be retried; reject reads after reported failures that may have partially written storage. Release cancelled JIT capture handles.

- Add public C-backed `Tokenizer` JSON/GGUF loading, encode/decode and context-managed cleanup. Forward `create(kernels=...)` and match pinned Kaiming-uniform `a` and fan-in semantics.
- `Tensor.kaiming_uniform` seeded values change: use pinned Tinygrad's uniform construction, default `a=0.01` and fan-in of 1 for one-dimensional shapes. Built-in NN layers do not call this helper, so their initialization is unaffected by this change.

- Fix repeated eager training retaining optimizer history under `until_realize`, including view writes and indirect realization; preserve portable gradient export and `always` retention.
- Fix large indexed reads retaining dense reduction loops after scheduling splits; restore pinned Tinygrad load-collapse behavior.
- Fix construction of large Tensor sorts by expanding the core's internal shape workspace; keep tinygrad's sort graph and existing Model binding limits.
- `Runtime(kernels=True)` can lower FP32 masked interval sums to direct loops; portable Models and gradients keep ordinary Tensor operations. Empty, overlapping and clipped intervals preserve mask semantics.
- Preserve Tensor materialization boundaries when capturing and loading portable Models, including sorting networks.
- Add Runtime.load_extension for matching-ABI C graph authors attached to the existing runtime; require ABI108.
- Preserve portable logical gradients independently of executable gradients when saving Tensor-built Models.
- Add Graph state, controls and simultaneous writes, plus Model.call(readback=False) without reserving a declared input of that name. Preserve boolean host input dtypes.
- Fix Tensor.round() arithmetic promotion for integer inputs.
- Extend ONNX import with constant Range, empty intermediates and graph-inferred output dimensions; raise the node limit to 4,096.
- Add Tensor.interpolate(..., mode='bicubic') with gradients and optional align_corners; no antialiasing.
- Add DINOv2 input_image_size for a fixed input resolution, interpolating positions in the graph without changing checkpoint weights.
- Support bounded multi-axis Model inputs, including shared dimensions, with stride-aware transfers and portable signatures. State remains fixed-shape.

## 0.6.0

- Fix float64 sine range reduction in shared codegen, preserving the full
  significand and covering finite double exponents without native-sine bypasses.
  Make Wasm scalar float-to-integer casts nontrapping, matching SIMD casts.
- Make CUDA graph-cache ownership weak while live JIT graphs retain their scratch
  buffers. Avoid temporary owning UOps during JavaScript JIT input inspection.
- Add `models.Transformer.from_gguf` for validated cached generation; generic
  `Model.from_gguf` remains unchanged.
- Require C ABI107/PGIR22 (reads PGIR19). Add Model integer controls and transient
  state, with admission before mutation.
- Add `Runtime(kernels=True)` for optional target-specific physical kernels.
- Remove the context-registry FFI and legacy Model constructors; see the root
  changelog's C migration table. Source packages now derive C sources from Makefile.
- Add `Model.from_onnx()` for fixed or explicitly specialized inference graphs.
- Fuse sampling into decode and specialize full prefill chunks. Qwen3 GGUF import
  accepts `cache_capacity` and `prefill_chunk_size` for cached Transformer use.
- Shared runtime improvements remove ordinary WebGPU dispatch waits and keep
  Wasm transcendental calculations and independent SIMD arithmetic in kernels.
- Look up Model output buffers directly in C without repeated Python name scans.
- Add `models.Transformer(Model)` for cached C-backed generation. Reset clears KV
  without rewinding sampling; bundles preserve RNG state and start with empty KV.

## 0.5.2 (2026-09-19)

This release requires C ABI101; PGIR19 and PGPM10 are unchanged. Intermediate
ABI numbers below describe development checkpoints, not package requirements.

- Reject duplicate checkpoint weights without rejecting unknown GPT-2/Qwen3
  weights. Successful imports no longer print diagnostics unless debugging is enabled.

- Preserve execution of imported programs with incomplete optional estimates;
  missing counter metadata no longer makes successful execution report failure.

- Reduce core replay allocation churn through cached symbolic estimates,
  prepared fixed launch bounds and short device-name scratch storage. No
  Python API, ABI or artifact-format change.

- Preserve wide integer UOp constants converted from floats without an
  overflowing int64 cast in the core or dtype-ID adapter.
- Cache shared-core CUDA graph estimates while preserving changing symbolic
  bindings, reducing JIT replay overhead without changing Tensor or Model APIs.
- Preserve Python >=3.9 for quantized GGUF decoding and require a Python3.9
  isolated-package execution lane during release acceptance.
- Add shared-core CLIP, ViT, DINOv2 and DINOv3 ViT builders and HF imports.
  Qwen3 owns its rotary tables; newly imported models need only token input x.

- Require ABI101 for shared Model AUX helpers and removal of unused C layer
  constructors. Fix GGUF imports on Python3.9 with deferred annotations.
  Calling an import-only model type now names its supported loader.

- Bind C ABI100's scoped UOp names and ship the separated core/domain headers.
  Python method names are unchanged; dtype-ID adapters delegate to typed C APIs.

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

Concurrent calls on a shared Python runtime remain unsupported; use independent
runtimes and thread-local cleanup.

- Sequential/Graph accept typed and bounded-leading-dimension inputs plus shared
  embedding, normalization, RoPE, attention, cast and permute components (ABI95).
  Calls and training preserve invocation extents through save/load.

- Shared C family dispatch (ABI94), GPT2 exposure and tagged Model configurations.
  Checkpoint-required models reject execution/export before complete weight
  initialization. Canonical bundle re-save and named input/objective diagnostics.

- `Model.place('CPU:1')` preserves the exact native CPU identity like module maps.
  Uses the name-taking core placement API (ABI93); unsupported ordinals reject.

- Fix interpreter custom-kernel STORE conversion and batched Model module-map
  inputs; preserve exact cut shapes and atomic failed-map behavior.

- Reclaim unowned storage at the next Tensor readback, including a small final
  view of a large allocation and disposed Model state. Preserve scan-free
  steady JIT/readback through shared-core ownership tracking.
- Avoid redundant collection during already-realized Tensor readback. Add a
  JIT/Adam performance guard with `.item()` inside timing, plus CPU/INTERP/CUDA
  replay/readback regressions; logical defaults and ownership are unchanged.
- Avoid full ancestry walks for cached shapes during Tensor training. Preserve
  logical-policy behavior; add an independently budgeted training performance gate.
- Remove the unreleased per-call locking/handle wrapper; cache immutable device
  mappings. Shared-runtime concurrency remains unsupported: use independent
  runtimes per thread or serialize all shared-runtime use and cleanup.
- Enable X86 in x86-64 source-package builds and test it after isolated installation.
- Fix clip(NaN), RNG policy transitions and invalid padded integer division/remainder.
- Correct the device-map example and compiler requirements.

## 0.5.1 (2026-09-17)

C ABI92 and artifact formats are unchanged. Wasm/INTERP mixed-dtype raw stores
remain a known limitation; portable custom kernels must cast explicitly.

- Fix CPU custom-kernel vector stores that could reinterpret integer bits as
  floats. Explicit UOp casts and scalar C numeric assignment remain supported.
- Correct custom-kernel and pretrained examples; use BEAM rather than POLY_BEAM.

## 0.5.0 (2026-09-16)

Python package version 0.5.0 requires C ABI92 and uses PGIR19/PGPM10 artifacts.
Registered parity debts remain open. Intermediate ABI/format versions below
describe individual development changes, not the final package requirements.

- Route Tensor attention and dropout through shared C NN owners (ABI92),
  retaining training/GQA/mask options and context RNG semantics. Fix the C
  half-precision SDPA accumulation graph used by models. Llama's omitted HF
  epsilon now defaults to1e-6 and rejected bias settings report INVALID.

- CUDA Model/HF construction and typed checkpoint I/O no longer retain implicit CPU
  shadows. Real Llama3.2-1B CUDA peak falls by about4.6GiB in the recorded local run;
  values and device residency are unchanged. Whole-shard loading still uses host memory.

- Borrow immutable HF shard bytes during synchronous import instead of making
  a second whole-file ctypes copy; keep snapshots for mutable inputs.

- Llama HF loading accepts head-only tied checkpoints, including TinyStories
  15M, through the corrected shared C importer. ABI91 unchanged.

- Add models.Llama(config), including optional runtime ownership and existing
  HF/bundle imports. Preserve C checkpoint error details. Requires ABI91;
  fixed-window float32 inference, not cached generation.

- Reject truncated or allocation-failed IR metadata imports while preserving
  existing Runtime owners. Verify compiled/shared imports and result lifetime.

- Fix chained view assignment through pending writes without buffer identity.
  Preserve Tinygrad's read-order semantics across logical policies and frontends.
  Reject malformed PARAM slots during metadata collection without dropping the
  pre-lowering or cached-CALL safety checks. ABI/artifact versions unchanged.

- Add optional rt.nn, rt.Model and rt.models bindings without changing default
  Tensor/NN usage. Preserve runtime ownership in helper/ZIP constructors, keep
  bound filename loaders lazy on DISK, and release failed Runtime initialization.
  Reject foreign mutation/realization before entering C.

- Preserve the source Runtime in rand_like, including derived Tensor wrappers;
  dropout capture no longer constructs its random mask in the default context.

- Capture evaluation/training Model forwards with shared state, restore authoring
  roots/modes on failure, and preserve private RNG/auxiliary state in bundles.
  Model capture requires C ABI90; optimizer configuration remains explicit on load.

- Model.fit supports bounded batch sizes, explicit remainder='keep', and device
  Tensor datasets without frontend host readback. Validate tails before training
  and release temporary views on success or failure without disposing callers.

- Reject unsupported empty Model input bindings before modifying earlier inputs.

- Support bounded leading Model dimensions and concrete owned result shapes
  across calls, training steps and portable imports. Route mean through the C
  symbolic reduction; preserve symbolic slots during import. Require ABI89/PGIR19.

- Preserve multidimensional host input shapes for C validation; equal byte
  counts no longer admit an incompatible shape. Model.fit accepts batch_size
  for ordered host datasets and explicit remainder='drop'; reject incomplete
  batches by default and reject noninteger epochs. Require C ABI88.

- Model call/forward with Tensor inputs returns owned device Tensor snapshots;
  array-only calls retain NumPy outputs. Require exact fixed shape/dtype and the
  Model Runtime/device. Training accepts Tensor bindings too. Require C ABI87.

- MLP/TabM/NAM and HF/GGUF loaders accept runtime= and otherwise use the
  default Runtime. Dispose factory-local Tensor handles after capture; reject
  malformed zero-head transformer configurations without terminating Python.
  Require C ABI 86. Include new factory/loader headers in source packages.

- Model.load/from_bundle/from_ir accept runtime= and otherwise borrow the default
  context. Repeated imports have independent state while retaining tied aliases;
  explicit Runtime disposal invalidates its loaded Models. Require C ABI 85.

- Add metadata-only Model.summary and reject declared async author/loss callbacks
  before capture. Reject save after disposal. Document named-output Python-to-JS
  linear regression and correct POLY_LIB/POLY_DEV package instructions.

- Model(net, ...) and Model(tagged_config) use existing capture/family builders;
  from_callable replaces trace as the explicit callable factory. Callable object
  attributes supply named state unless params overrides them. Remove state=;
  params tensors with is_param=False are AUX, not initially frozen PARAMs.
  Add dispose, bundle save/load, string set_optimizer and mapping train_step.

- Use POLY_DEV over DEV, and POLY_LIB for explicit native loading; old names
  removed. Invalid paths/targets fail closed. Explicit Runtime device defaults
  reach its Tensor factories; Context DEV scopes restore the initial override.
  POLY_DEBUG initializes DEBUG before the unprefixed environment value.

- Add Tensor.const, retain Variable/BoundVariable UOps in Tensor construction,
  and cast explicit UOp dtypes in the graph. Empty DISK tensors retain the path
  without eager file I/O. Reject failed UOp casts before default construction.
  Require C ABI84; package0.5.0 unchanged.

- Restore `+=`, `-=`, `*=` and `/=` assignment semantics; reject capture-time
  Tensor host reads. Shared C JIT now protects replay inputs aliasing outputs.

- Require C ABI83 after the core/FFI ownership cleanup. `can_run` raises for
  operation-specific probe budgets rather than reporting unsupported execution.

- Fix bitcast-view assignment through shared C call preparation, including
  contiguous slices, reshaped/detached views and repeated writes from fresh views.

- Add `clear_schedule_cache()` for the default context and Runtime. Clearing
  releases cache ownership; explicit `collect()` reclaims only unowned graphs.
  Live Model/JIT executions remain owned. Require an idle, serialized runtime.

- Add Conv1d/ConvTranspose1d/2d, InstanceNorm, LSTMCell and LARS/LAMB/Muon.
  Linear, RMSNorm, InstanceNorm and LSTMCell invoke shared C layer programs;
  optimizers retain shared C update math. Fix multidimensional LayerNorm,
  Dropout endpoint/training behavior and explicit 1D convolution tuples.
- Route LayerNorm/GroupNorm/BatchNorm through C, preserving symbolic batch
  shapes and bound reduction denominators. Accept BatchNorm's pinned `sz`
  keyword and dtype objects in Context.
  Allocate empty Tensor storage before readback; initial bytes are unspecified.
  Reject unsupported Model optimizer kinds without replacing existing state.

- Fix X86 non-finite isclose results through the shared instruction encoder.
  Keep exact pinned X86 numerical baselines separate from C-renderer rounding;
  correct device-selection fixtures without relaxing assertions.

- Fix the shared X86 renderer's gated vector-address selection, restoring
  GPT-2 forward/training on X86 without changing the Python API or C ABI.

- Correct the X86 verification target to select Python construction and C
  import/placement together; preserve exact checkpoint-continuation assertions.

- Remove the unused ctypes PolyBuffer layout; buffer handles remain opaque and use C accessors. Verify Model access/lifetime, JIT and cross-language checkpoint contracts against the current core.

- Core: complete half LOG2/SIN and integer late rewrites, preserve pinned transcendental construction, and fail closed on final kernel extraction allocation failure. No Python API, ABI or package-version change.

- Core: preserve complete ordered loop dependencies through materialization/extraction and correct int64→float64 decomposition precision. Failed buffer-limit substitution and extraction-map allocation no longer publish incomplete replacements. No Python API or package-version change.

- Core: preserve bound-prefix sums and flipped coordinates at runtime sizes below allocation maxima. Correct reshape range restoration and movement coordinate arity. No Python API or package-version change.

- Core: correct ordinary FUNCTION gradient and symbolic-shape failure handling, movement admission, symbolic flatten and UNSHARD dtype forwarding. Document that FUNCTION precompile flags currently support forward execution only. ABI/package versions unchanged.

- Preserve explicit gradients of detached targets themselves and return COPY gradients to the source device. Core also preserves symbolic reshape dimensions and tuple gradient slots. ABI and package versions unchanged.

- Preserve signed64 runtime bindings through scheduling and JIT replay; reject larger integers before ctypes conversion. Require core ABI80. Typed bound metadata remains broader than executable binding values; package version unchanged.

- Core: add cached postcompile local-workgroup selection without modifying user buffers; preserve PROGRAM replay/export metadata. No Python API or package-version change.

- Core: correct launch admission, CALL access metadata and waited CPU/CUDA execution accounting; reject overflowing lane-binding storage. No Python API or package-version change.

- Preserve long scalar bounds in UOp diagnostics without a fixed-buffer overflow in the C formatter.

- UOp.variable accepts fractional, infinite and wide-integer bounds without ctypes truncation. Require core ABI79 and graph formats PGIR18/PGPM10, including complete PARAM metadata. Package version and runtime integer-binding limits are unchanged.

- Core: correct derived uint64 bounds and exact-interval allocation-failure cleanup. No Python API or package-version change.

- Fix shared INTERP scalar reads, CUDA scalar argument packing, and JIT input-preparation failure handling. Symbolic/JIT checks pass; package version unchanged.

- Fix shared runtime allocation of eliminated arguments, empty-storage COPY and arena alignment/overflow. Copy/realization/JIT coverage passes; package version unchanged.

- Correct shared compiler launch-limit and reduction-matcher admission; discard incomplete range-shrink decisions on inspection failure. Package version unchanged.

- Follow Tinygrad v0.14.0 core contracts and fix seeded-random concatenation rejected by late gated-load construction. Package version unchanged.

- Require C ABI78 for exact LOCAL stage integer metadata. Portable/bound graph formats are PGIR17/PGPM9; older versions are rejected. Package version remains0.4.2.

- Correct shared schedule slot bounds, graph count admission, buffer-limit failure propagation, and precompiled STORE-value dependencies. ABI/package versions unchanged.

- Stop retaining CPU shadows during buffer readback; returned arrays remain independent copies. Reject invalid transfer extents and missing allocator callbacks. Range-cache allocation failure now follows the existing fatal-OOM policy instead of overflowing or reporting an empty range set. ABI/package versions unchanged.

- Reject nonzero WINO requests with NotImplementedError; ordinary convolution is unchanged. Required HF acceptance fails on missing dependencies, while optional runs retain eight skip records. Installed-sdist checks use a fresh environment and verify package/library origins.

- Fix shared reduction lowering: preserve complete loop tuples and outer dependencies, discover mergeable ENDs from the graph, preserve cloned range metadata, and fail cleanly on local scratch allocation failure. Grouped reductions no longer bypass LOCAL staging when non-group loop counts exceed Tensor rank. LOCAL stage integer identity remains registered parity debt; ABI and package versions are unchanged.

- Shared compiler fixes preserve exact ordering and failure propagation, literal LOCAL admission and SHRINK reindex topology. Native X86 hexadecimal compilation matches byte/whitespace and strict error semantics. ABI and package version unchanged.

- Add C-backed `Context(IGNORE_BEAM_CACHE=...)` with scoped restoration (ABI77; package version unchanged).

- Context(BEAM=...) now controls the C compiler and restores its policy (ABI76; package version unchanged). Shared scheduler fixes honor explicit options and preserve symbolic bounds during divisible splits.

- Require ABI75 and consume the C buffer-set status. Core attachment failures preserve existing storage; host/file constructors propagate failure without leaking mappings. Package version unchanged.

- UOp.device and Tensor.device now expose exact physical metadata, including tuples and None for deviceless expressions (ABI74). Fix deviceless assign/index/gather/scatter admission and remove duplicate frontend result-device inference. Package versions unchanged.

- Shared C lowering avoids undefined float64/FP8-FNUZ arithmetic and rejects range scratch allocation failure without changing PCONTIG or retaining partial compiler state.

- Preserve full DISK paths in C-backed transfer, chained copies, slice readback and `Tensor(Path, device=...)`. Match configured dtype composite/raw-factory construction and handle shape allocation failures safely (ABI73; package versions unchanged).

- C-backed DEFAULT_FLOAT/DEFAULT_INT contexts now control storage, promotion and compiler keys. Fix malformed factory argument rejection, range overflow admission and integer/bool randn output (ABI72; package version unchanged).

- Support Context(NOOPT=...) through C compiler policy and cache keys. Fix scalar reduction axes, virtual weak realization, einsum scalar/ellipsis/uppercase construction and dot/einsum error admission. Python copies own separate C Tensor handles rather than duplicating an owning pointer.

- Shared C spatial Tensor operations and anonymous storage; Runtime-bound invalids preserves context ownership. CHECK_OOB=0 is accepted, nonzero verifier configuration fails explicitly.

- Add indexed assignment through the shared C owner, writable Tensor.grad references, and ordinary binary_crossentropy reduction selection. Broadcast advanced indices together; preserve no-op identity, detached write aliases, mixed bool/int list-index admission, and negative integer slice bounds against symbolic sizes.

- Add C-backed log10/inverse trig and hyperbolic functions, celu/selu, logsigmoid/sinh/cosh/erf/softsign, isfinite/isclose/copysign/lerp, weighted binary_crossentropy_logits and nll_loss with none/sum/mean reductions. Preserve pinned scalar/Tensor weight provenance and autograd; NLL currently requires concrete shapes.

- Add C-backed all/any/cumsum/cumprod/cummax/cummin with paired extrema indices. Correct scan dtypes, product gradients and nested-scan gradient execution; symbolic scans remain unsupported.

- Reject out-of-bounds shrink through shared C validation and match pinned boolean minimum graphs; preserve unary boolean min's logical-not behavior.

- Use the shared C min reduction instead of integer negation. Preserve unsigned zero/signed minima and NaN for scalar negative fractional powers; retain exact weak integer masks in min/minimum graphs.

- Add parsed DEV/Target configuration and fail closed on nonzero IMAGE requests; roll back failed Context entry, including the C logical policy.

- Add max_shape/max_numel, optional shrink axes, shrink_to/pad_to, and identity-preserving full slices and empty-axis flip. Symbolic shrink keeps its C shape sources; pad_to rejects cropping.

- Return DType from Tensor.dtype; align UOp.const/variable signatures with the pin, retaining explicit owning contexts as ctx keywords. Add element_size/is_floating_point and reject conflicting UOp owners.

- Match pinned Tensor construction: None is scalar zero; integer lists truncate to storage width even when NumPy rejects overflowing Python integers; non-scalar weak storage rejects before import.

- Fix copy_from on fresh host inputs, logical='never' and pending assignments; write current physical storage after required materialization. Add the pinned writable-memoryview mv_address helper.

- Interpret Tensor bytes as owned raw storage, defaulting to uint8 and preserving BF16/FP8 encodings. Add the pinned temp helper and expose the core's lossless-cast predicate with the current scalar dtype ABI.

- Core: preserve weak-lowering resource/address tags and discard tags on fresh committed literals, matching the pinned graph rules.

- Core: correct requested UNSHARD boundaries, virtual/ALU output admission, and training-marker/shared-parent call construction; preserve fresh Model initializer import through explicit storage.

- Core: preserve invalid markers during promotion/lowering and correct UNSHARD/MSELECT storage-identity queries.

- Include the core's transitive headers in source distributions; installed packages now compile without the repository include tree. Add a manifest dependency regression.

- Add `models.Sequential(config, runtime=...)` and `models.Graph(config, runtime=...)`; both construct ordinary Models in C from JSON configurations, with no frontend authoring callback.

- Rename Instance to Model; retain fit/train_step/set_optimizer (introduced in ABI68).
- State reads return copies, not mutable views into C-owned storage. Use read_buffer/write_buffer for exact typed state access.
- Add one-time callable capture with Model.trace and binding/entrypoint metadata.
- Fix tied-parameter freeze/unfreeze, objective cache selection, typed loss diagnostics, uniform placement and persistent AUX export.

## 0.4.2 (2026-07-06)

### Added
- Like/normal factories, product/log reductions, normalization, exact GELU, shape helpers, padding modes and sparse-loss options across Python/JS with shared C owners.
- Explicit Python runtime creation via `polygrad.create(...)` for parity with JavaScript multi-runtime workflows, while keeping the default `Tensor` API unchanged.

### Fixed
- Python packaging now tracks the shared 0.4.2 core line and the full test suite against the rebuilt shared library.

## 0.4.1 (2026-07-05)

### Fixed
- Include the pure Python `polygrad` package files in wheels built from the
  PyPI source distribution. The 0.4.0 sdist uploaded correctly, but wheels built
  from it installed only `polygrad._native` and metadata.

## 0.4.0 (2026-07-05)

### Added
- Python custom-kernel UOp helpers with compile/JIT replay, grouped stores, reductions, comparisons, unary ops, and repeated input mutation tests.
- Structured linalg APIs for QR modes, triangular solve, Cholesky, Cholesky solve, solve, and least squares, implemented as portable tensor-composed fallbacks and checked against NumPy and Torch references.
- Expanded backend coverage for CUDA, x86, WASM, WebGPU, interpreter, and native CPU common tests.
- Batched typed readback and stable tensor input update helpers for compiled Python loops.

### Changed
- C ABI71 includes the Tensor extensions and compiler-policy accessors; package versions remain unchanged.
- Runtime placement keeps `uop_logical` export roots independent from realized `uop_physical` roots after device execution.
- Python source synchronization now includes the engine JIT files needed by sdist and wheel builds.

### Fixed
- Select rounded division after promotion; preserve uint64 scalar/full literals, STACK alias gradients, and strong-typed storage when cloning weak computations. Reject invalid factory shapes and avoid narrowing movement sizes/offsets to int32.
- CUDA compiled replay now rebinds custom-kernel producer outputs for downstream compiled consumers.
- WebGPU, WASM, CUDA, and x86 fixes for custom-kernel reductions, typed constants, floor division/modulo, and vector/lane rendering.
- Capability checks now report sort, argsort, and topk support consistently with execution.

## 0.3.0 (2026-05-25)

### Fixed
- CUDA group_for_reduce: removed premature IF/ENDIF creation from `poly_group_for_reduce` that caused the IF guard to float above the accumulation RANGE during linearization. Only thread 0 executed the inner loop, checking vocab indices at stride 256 and missing all non-aligned indices. Qwen3 0.6B embedding lookups for non-zero tokens produced all-zero output. Fix defers the single-writer guard to `poly_add_gpudims` as a gated 3-source INDEX on global stores missing local dims, matching tinygrad's gpudims.py approach.
- CUDA gated STORE rendering: taught `render_cuda.c` to emit `if (gate) { *ptr = val; }` when a STORE's INDEX has a 3rd boolean source. Previously only gated LOADs were supported.
- CUDA integer MULACC: added `(%s*%s+%s)` fallback for non-float MULACC in `render_cuda.c`. Previously rendered as `__fmaf_rn(a,b,c)` which is wrong for integer index math.
- `poly_eq` type mismatch: changed from `CMPNE(ne, INT32(1))` to `CMPNE(ne, BOOL(true))`. The bool/int32 operand mismatch produced incorrect comparison results on CUDA.
- Instance const_registry CUDA migration: anonymous constant buffers (arange in gather, causal mask) are now uploaded to device memory in `slot_cache_build`. Previously passed as host pointers to CUDA kernels.

### Added
- BEAM search optimizer (`POLY_BEAM=N` env var). Explores UPCAST/UNROLL action space by compiling and timing candidates, keeps top-N per iteration (up to 5 iterations). Disk cache in `~/.cache/polygrad/beam/`. Integrated into `poly_full_rewrite_to_sink_ex` and `poly_linearize_env`. 5 new C tests (beam suite).
- Cross-platform execution plan types (`exec_plan.h`): `PolyDeviceId`, `PolyCompileMode`, `PolyPreparedStep`, `PolyExecutableStep`, `PolyRunner`, `PolyBackendDesc`, `PolyAllocator`, `PolyBufferHandle`. Foundation for multi-backend PolyInstance.
- `poly_prepare_step()`: backend-neutral scheduling that produces `PolyPreparedStep` from a tensor SINK. Shared by all backends.
- `poly_lower_step()`: lowers a prepared step into a backend-specific `PolyExecutableStep`. Supports `POLY_DEVICE_CPU` (fork+clang+dlopen) and `POLY_DEVICE_INTERP` (linearize-then-interpret).
- `poly_executable_step_run()`: executes a lowered step with slot-indexed buffer data. Works for both CPU compiled and interpreter runners.
- Interpreter backend (`interp.c`): walks linearized UOps directly in C without external compiler. Handles scalar types, BITCAST, RANGE/END loops, BUFFER(REG) accumulators, and codegen decomposition.
- CPU allocator (`POLY_CPU_ALLOCATOR`): trivial malloc/free/memcpy implementation for host memory.
- 18 new C tests: 5 prepared step, 3 CPU executable step, 4 interpreter, 6 CPU-vs-INTERP parity (chain, neg+sqrt, reduce_sum, where, exp2+log2, multi-kernel reduce chain).
- Backend-aware PolyInstance: `poly_instance_set_device()` for runtime device selection (CPU, INTERP). `poly_instance_call()` for generic entrypoint execution. `poly_instance_value_and_grad()` for forward+backward without optimizer. Prepared step cache survives device changes; executable step cache retains entries for all previously-used devices.
- `poly_instance_forward()` and `poly_instance_train_step()` rewritten as thin wrappers over `call()` and `value_and_grad()` respectively.
- 6 new instance tests: call_basic, set_device_interp, cpu_vs_interp_forward, cpu_vs_interp_train, set_device_roundtrip, set_device_unsupported.
- WASM executable step: `poly_lower_step(..., POLY_DEVICE_WASM_JIT)` renders WASM kernel bytes and compiles them via EM_JS bridge. Two-phase design: compile once during lowering (cached by kernel_id), execute many times. PolyInstance works on WASM with full forward and training support. Instance functions exported from Emscripten build. MLP, TabM, NAM model builders available in WASM.
- Graph-compiled optimizer: SGD/Adam/AdamW emit UOp graphs with ASSIGN, executed via `poly_realize()`. Moment buffers are proper `PolyBufferHandle`s. Training uses one execution path (no host-side optimizer loop).
- DEFINE_VAR support in exec_plan: `PolyExecItem.var_uops[]` stores per-kernel DEFINE_VAR UOps. `poly_compiled_plan_run()` resolves var values from bindings at runtime.

### Changed
- `poly_compile_step()` is now a thin wrapper over `poly_schedule_for()` + `poly_compile_schedule()`. PolyStep holds references to `PolySchedule*` and `PolyCompiledPlan*` instead of its own compiled kernels.
- `poly_step_run()` delegates to `poly_compiled_plan_run()`. No more parallel execution infrastructure.
- `poly_realize_ex()` passes var_bindings through the exec_plan path. No legacy fallback.

### Removed
- `realize_impl()`: legacy monolithic realize path with inline scheduling, compilation, and execution. All execution now routes through exec_plan.
- `graph_has_vars()`: fixed-size stack traversal (4096/8192 arrays with silent truncation) that gated the realize_impl fallback. No longer needed.
- Old schedule cache (`SchedCacheEntry`, `sched_cache_get/put`, `realize_from_sched_cache`, `compile_and_run`): 300+ lines of duplicate caching infrastructure replaced by per-context exec_plan caches.
- `PolyStepKernel`, `ParamMapping`: internal types for PolyStep's own compilation. Replaced by `PolyRunner` in exec_plan.
- Deleted from PolyInstance: `device`, `allocator`, `prep_cache`, `exec_cache`, `apply_optimizer_update()`, `build_slot_data()`, `resolve_vag_slots()`.

### Fixed
- Einsum trace: repeated indices in a single input (e.g. `'ii->'`) now correctly extract the diagonal instead of producing wrong results. Ported tinygrad's diagonal extraction algorithm (permute + flatten + pad + reshape + shrink).
- Float16 C renderer: changed dtype name from `"half"` to `"__fp16"` (matching tinygrad ClangRenderer `type_map`). `half()` and `bfloat16()` now work end-to-end on CPU. 14 new C tests in `test_f16.c`.

### Added
- Step slicing: `t[::2]`, `t[1:7:3]`, `t[::-1]`, `t[::-2]` now work in both Python and JS. Decomposed into movement ops (shrink + flip + pad + reshape + shrink + reshape), matching tinygrad's `_getitem` stride logic. Supports positive and negative steps, multi-dimensional slicing, and backward (autograd). 10 new Python tests, 8 new JS tests (native + WASM + browser).
- JS dtype casting: `cast()`, `half()`, `double()` methods on JS Tensor. Wired `poly_cast_by_id` in both Node-API and WASM backends.
- JS `triu()` and `tril()` methods on Tensor with diagonal offset support. Fixed WASM int64 shape marshalling for triu/tril.
- JS parity: added 16 new shared tests covering pow, reciprocal, exp2, log2, trunc, swish, view, matmul aliases, layernorm, binaryCrossEntropy, cat (1D/2D), stack, repeat (1D/2D). All pass on native + WASM + browser.

### Fixed
- `repeat()` interleave order in both Python and JS: was `(s, 1)` expand `(s, r)` (repeats each element), now `(1, s)` expand `(r, s)` (repeats entire tensor). Matches PyTorch `Tensor.repeat()` semantics.
- Dtype casting: `cast()`, `half()`, `float()`, `double()`, `int()`, `long()`, `short()`, `bool()`, `bfloat16()` methods on Tensor, matching tinygrad's DTypeMixin. C core `poly_cast()` and `poly_cast_by_id()`.
- Disk cache for compiled kernels: `~/.cache/polygrad/<hash>.so` persists compiled kernels across process restarts. Source-keyed (FNV-1a 64-bit hash of C source + optimization flags). Cold compile ~170ms, warm cache hit ~0.5ms (300x+ speedup). Control via `POLY_CACHE=0` (disable) and `POLY_OPT=0/1/2` (optimization level, default `-O2`).
- Zero-copy numpy input: `Tensor(numpy_array)` no longer copies data when the array is already contiguous with the correct dtype. ~10x faster tensor creation for large arrays.
- Zero-copy numpy output: `tensor.numpy()` returns a view instead of a copy.
- Performance tests (`py/tests/test_perf.py`): disk cache verification, overhead-vs-numpy benchmarks, zero-copy correctness tests.
- Kernel fusion advantage: fused 5-op chains on 5M+ elements run 7x faster than numpy (1 memory pass vs 5).

## 0.2.2 (2026-03-14)

### Fixed
- Cross-entropy loss: single-sample returns correct value, batch mode works
- Matmul shape validation: raises error for mismatched inner dimensions
- 0/0 returns NaN

## 0.2.1 (2026-03-14)

### Added
- Initial PyPI release
- Tensor API: creation, arithmetic, reductions, math, comparisons, reshape/view, slicing, matmul, broadcasting, autograd
- Activation functions: relu, sigmoid, tanh, gelu, silu, softmax, elu, leaky_relu, mish, hardswish, hardsigmoid, hardtanh, softplus, relu6, quick_gelu
- Factory methods: zeros, ones, full, eye, arange, linspace, empty, rand, randn, randint
- Advanced ops: einsum, rearrange, cat, stack, where, pad, shrink, flip, chunk, split, repeat, triu, tril, var, std
- nn modules: Linear, Conv2d, Embedding, LayerNorm, GroupNorm, RMSNorm, BatchNorm, Dropout
- Optimizers: SGD, Adam, AdamW
- State dict: get_state_dict, load_state_dict, get_parameters
- GPT-2: model builder, configs, HuggingFace loading, autoregressive generation
- Compiled training steps, Instance API (MLP builder)
- Variable/BoundVariable, Device abstraction
