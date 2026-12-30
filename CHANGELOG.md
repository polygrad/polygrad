# Changelog

## 0.9.0

- Rebuild native extensions, Node addons and Wasm modules for C ABI 110.
  The public `PolyTensor` layout now includes gradient and parameter state.
- The reference is Tinygrad v0.15.0. The sharding operation is named
  `MAP`. Its C enum and saved-file ID are unchanged. Condition-controlled
  kernel loops (`BACKEDGE`) remain unsupported.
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
- Fixed a WebGPU crash in asynchronous JIT backward passes with detached
  parameters. WebGPU now masks excess threads for static grids such as
  65,537 elements that cannot be split evenly.
- Repeated calls to a precompiled function now keep independent results.
  Writing to one leaves the other unchanged. Materializing equal outputs
  together can cost an extra copy. Bound scalar arguments update on JIT
  replay. Nested precompiled calls, SVD and custom kernel gradients work
  inside functions.
- Fixed nonfinite sigmoid gradients and probability binary cross-entropy
  at saturation. Some single-layer FP16 loss and gradient workloads can
  run slower.
- WebGPU now splits combined reductions when the kernel would exceed
  the device's storage buffer limit.
- Keep successive multiplications separate when combining their scale
  factors would produce a subnormal value, zero or infinity. This also
  prevents WebGPU shader compilers from recombining those factors.
- Fixed inaccurate float32 sums, means and gradients for large reductions
  that could not be split evenly. A sum of ones could stop growing
  at 16,777,216. The default scheduler now splits these reductions when
  the shape is known and the split fits the memory budget. WebGPU uses
  float32 partial sums, so rounding can still vary by device.
- A single float32 sum can now use a padded split from 32,768 terms
  by default. For multiple outputs the padding threshold remains
  16,777,216 terms per result. Uneven row and column means below that
  threshold can still accumulate rounding error.
- Adam, AdamW and LAMB now promote FP16 gradients before computing FP32
  moments. Previously a small gradient's contribution to the second
  moment could round to zero and cause an oversized update.
- LARS and LAMB compute norms of FP16 inputs in FP32 to prevent overflow
  on large layers. Parameter storage stays in FP16.
- Adam, AdamW and LAMB can replace two FP32 divisions with one when the
  bias correction and epsilon keep the combined denominator in the normal
  range. This can change the last few bits of an update.
- Fixed FP16 division by small nonzero values. For example, dividing a
  zero row by its maximum plus `1e-6` now returns zeros. Gradients for
  broadcast operands are summed in float32 before rounding to FP16.
  Dividing an FP16 tensor by a large scalar such as 100000 preserves
  representable results and gradients.
- CUDA now divides FP16 tensors using a float32 reciprocal, rounding
  only the quotient. This fixes spurious infinities and NaNs in
  elementwise division. Long chains of distinct tensor divisors and
  computing both gradients alongside the quotient can run slower.
  Ordinary scalar divisors still compile to a multiply.
- **Behavior change** for integer tensors. Division by zero returns zero
  and the remainder is the numerator. The smallest signed integer divided
  by `-1` wraps to itself with remainder zero. These cases no longer
  raise an execution error. Check inputs explicitly if needed. Masked
  expressions such as `(x != 0).where(10 % x, 7)` now work at zero.
- Saved programs that contain integer division or remainder use PGPM 11.
  When loading a PGPM 10 program that needs protection, Polygrad rebuilds
  the executable from its retained computation. The model format is unchanged.

In the Python CPU benchmark with 96 or 256 parameter tensors, the first
SGD or Adam step took 3–7% longer than in 0.8.2. Steps four through six
were 10–83% faster. Including startup, six training iterations took up
to 6.3% longer (SGD with 96 tensors, median of six paired runs).

## 0.8.3

Upgrade Python and JavaScript together with any custom core builds. The
bindings check frontend revision 1 in addition to C ABI 109.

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
  and WebGPU Tensor owners alive through capture when garbage collection runs.
- Preserve pre-write values for eager gradients through in-place updates,
  even when a custom backward callback triggers buffer collection. Build the
  gradient before realizing the write. Use an out-of-place expression if
  JIT or Model capture would need to save the old contents.
- Keep storage alive during device placement, optimizer updates and rollback
  after a failed Model import. Report the reason for rejected gradients.
- Bind nested JIT inputs by path and return aliases of the current inputs.
  Python replay updates symbolic output sizes. Nested Python contexts restore
  their prior settings and `Context(JIT=0)` runs the original function.
- Fix JIT capture when a matrix product and another operation share a
  slice, including slices reinterpreted with `bitcast`. Report unresolved
  call arguments separately from empty captures.
- Fix invalid Wasm generated for some matrix products after flattening
  higher-dimensional tensors.
- Preserve the returned gradient dtype in Python. Reject JavaScript tensors
  from other runtimes, including separate Wasm instances with equal pointers.
- Keep valid reduction lanes when combining padding and unrolling. Prevent
  inactive lanes from triggering checked integer division or remainder errors.
  Invalidate old search results and distinguish padding and search limits in
  the compiler cache.
- Return false for floating-point `<=` and `>=` when either operand is NaN.
- Add release checks against typed NumPy results, forced buffer collection,
  fresh and cached compiler searches, and installed TypeScript examples.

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
- Release cached schedules and compiled kernels on idle runtimes with
  Python `clear_caches()` or JavaScript `clearCaches()`. Live Models and
  JIT captures remain usable. Later calls may recompile kernels.
- Reduce JIT replay work for realized inputs and literal views. Check the
  current buffers and reject duplicate inputs before executing.
- Serialize device calls across Wasm runtimes that share a module and
  release shared WebGPU pipelines after their last owner lets go.
- Add experimental `POLY_PARTITION=cost` for kernel boundaries and
  `POLY_TUNE=static` or `POLY_TUNE=1` through `8` for loop optimization.
  The defaults remain `base` and `heuristic`. Positive `BEAM` takes
  precedence over tuning. Measure capture and replay separately and check
  numerical tolerances when changing reduction order.
- Guard padded reductions that already have fill masks and preserve valid
  lanes in padded matrix products, including CUDA Tensor Core paths.

## 0.8.1

- Use JavaScript `Context({ TRAINING: 1 }, fn)` or `ContextAsync` to
  restore training mode after a callback. Both Python and JavaScript
  export `TRAINING` at the package root.
- Use JavaScript `Tensor.tidy()` or `Tensor.tidyAsync()` to release
  intermediate tensors after each training step.
- JavaScript `backward()` returns its tensor after accumulating gradients.
  TypeScript declarations cover training, Model inspection and checkpoint
  loading.
- The npm package includes a prebuilt Node addon for Linux x64 with glibc
  2.28 or newer. The installer checks the addon before use. If it cannot
  load the addon, it tries a parallel source build, then falls back to Wasm.
  The npm download grows by about 1.6 MB. Browser bundles exclude the
  native addon.
- On Linux, Node selects Wasm for automatic CPU execution when it cannot
  find a C compiler. Native CPU execution still needs Clang or GCC to
  compile kernels at runtime.
- Fix native npm builds when another installed package is named `src`.
- Remove a stale header for the retired model import error API from the
  Python and JavaScript extension SDKs. The C ABI stays at 109.

## 0.8.0

This release adds the native `polygrad` CLI and Linux C SDK, introduces runtime
errors for integer division or remainder with a zero divisor or the dtype's
signed minimum and -1 as operands, tightens Model
checkpoint replacement to require complete persistent state, adds JavaScript
WebGPU submission controls, and fixes compiler, math, and residency defects.

- **Migration for batched matrices.** In Python and JavaScript, `x.T` and
  `x.transpose()` now swap axes 0 and 1, matching Tinygrad. Shape
  `(2, 3, 4)` becomes `(3, 2, 4)`. Use `x.transpose(-2, -1)` to swap
  the last two axes. The default call now raises on scalars and vectors.
- Add masked selection, nonzero coordinates and multinomial sampling,
  plus explicit dtypes for einsum and constant creation from a tensor.
- Expand Python UOp inspection and rewriting, support JIT closures with
  no Tensor arguments, and add safetensors export and borrowed CPU storage.
- Enable fused updates for SGD, Adam, AdamW, LARS and LAMB with
  `fused=True` in Python or `{fused: true}` in JavaScript.
  LARS and LAMB then share one trust ratio across parameters, which can
  change training results. Separate updates remain the default.
- Preserve the grouping of floating-point sums and products in generated
  CPU C, CUDA, HIP and WebGPU code. This avoids overflow caused by rewriting
  `a * (b * c)` as `(a * b) * c`. Rounding and performance can change.
- Retry a kernel once without optional optimizations if automatic scheduling
  exceeds the 65,535-instruction limit. Explicit schedules stay unchanged.
  If the kernel still exceeds the limit, `LINEAR_CAPACITY_EXCEEDED` reports
  the instruction count and device.
  CPU C can also skip a four-lane expansion of large pointwise kernels
  containing `exp2`, `log2` or `sin` before allocating the expanded graph.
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
- Add C, Python and JavaScript APIs for SVD, symmetric
  eigendecomposition, pivoted LU, determinants, pseudoinverses, norms,
  rank, condition numbers and Newton–Schulz iteration. Gradients of
  individual singular vectors and eigenvectors require separated values.
- Change `lstsq` to apply the relative cutoff to singular values directly.
  Earlier versions applied it to their squares. A float32 diagonal system
  with entries 1 and 0.001 now retains both directions by default.
  `lstsq` and `pinv` default to `1e-5` for float32 and `1e-12` for
  float64. For consistent rank estimates, set the same tolerance on
  `matrix_rank` and both solvers.
- Use `poly_tensor_qr_stable` to scale columns before QR on extreme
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
  Set `POLY_GATHER_COLLAPSE=0` before context creation to use the original
  split policy.
- Support an explicit dtype in `softmax`, `log_softmax` and `softmin`.
  Subtract the maximum before casting to match Tinygrad v0.14.0.
- Accept positional device and dtype in `Tensor`, the `x=` operand in
  `matmul` and positional dtype in `arange`, `linspace`, `eye` and `full`.
  Keep `matmul(other=...)` for existing callers. Add `allclose`, `nbytes`,
  `empty_like`, `randn_like` and `var_mean`.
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
- Validate JavaScript runtime options and native ABI before context creation.
  Release Python/JavaScript contexts and initialization allocations when startup
  fails; defer Python's default context allocation until frontend imports succeed.
- Connect Python `Context(DEBUG=..., MAX_KERNEL_BUFFERS=..., TRANSCENDENTAL=...)`
  and JavaScript `debug`, `maxKernelBuffers` and `transcendental` runtime properties
  to shared C compiler policy. Restore Python settings on scope exit and honor
  `MAX_KERNEL_BUFFERS` with `POLY_MAX_KERNEL_BUFFERS` precedence.
- Implement `TRANSCENDENTAL=2` for SIN/EXP2/LOG2/SQRT with separate matcher,
  program and BEAM cache entries. Forced SIN on WebGPU remains unsupported
  because its decomposition introduces uint64 operations that WGSL cannot
  render, matching pinned Tinygrad.
- Preserve Python Tensor aliases and parameter identity for `//=`, `**=`,
  `&=`, `|=`, `^=`, `<<=`, `>>=` and `@=` by routing updates through `assign`.
- Evaluate Python boolean UOps by value and reject unresolved symbolic booleans
  instead of treating a live C handle as true.
- Fix Python/JavaScript `split` and `chunk` handling of oversized, empty and
  invalid sizes, preventing silent truncation and nonpositive-size loops.
- `const`-qualify shape pointer parameters in `poly_tensor_reshape` and
  `poly_uop_reshape`.
- Preserve caller-owned realized buffer residency when `Model` construction
  rejects a named state binding before snapshotting.
- Reserve one WebGPU storage-buffer slot in the scheduler when a kernel carries
  a checked integer division or remainder, keeping shaders within the baseline
  8-buffer WebGPU limit.
- Publish CLI output files with `0666 & ~umask` permissions and prefer atomic
  `renameat2(RENAME_NOREPLACE)` before falling back to `link()` when `--force`
  is unset.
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
- Preserve embedded NUL and leading U+FEFF in tokenized text across frontends.
  C callers can pass UTF-8 spans to `poly_tokenize_utf8`.
- Keep independently initialized parameters in separate storage during
  realization. Updating one LSTM weight could overwrite another when training
  with Adam in eager or JIT mode.
- Fix a one-byte stack overrun when parsing a rank-64 `einsum` operand.
- Prevent integer wraparound in `sinh`, `cosh`, `asinh`, `acosh`, `atanh`,
  `softsign`, and `hardswish` on integer and boolean inputs. Correct binary cross-entropy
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
- Fail checkpoint export when persistent state cannot be encoded, including FP8,
  instead of saving a bundle with missing weights. Propagate JSON allocation
  failures and reject the reserved Safetensors state name `__metadata__`.
- Return computed nonfinite JavaScript Model training losses without reporting a
  completed update as an execution failure.
- Build native libraries with bare `make` without Python or Node. Add Linux C SDK
  installation, pkg-config metadata and a disk-based inference example.
- Add a native `polygrad inspect` / `polygrad run` CLI for portable bundles,
  with named Safetensors inputs and outputs, device selection and controls.
  Reject repeated output names before execution and duplicate tensor names in
  the shared encoder. Reject named pipes without waiting for a writer.
- Add native `polygrad build` using existing Model config factories and optional
  named checkpoint weights. Required weights must be present before saving.
  Inspection uses Model's signature rules for fixed and bounded output shapes.
- Fix JavaScript training examples to use floating-point parameters and enable
  training in custom optimizer loops. Test learning and exported bundle reloads
  in Python, native Node and Wasm, plus the Python-to-browser Model quickstart.
- Fix WebGPU reads hanging after creating a sync CPU runtime. Shared Wasm
  runtimes retain their GPU initializer, and readback failures reject reliably.
- Add the JavaScript `webgpuSubmissionPolicy` option: choose separate dispatch
  submissions and fresh readback storage, or retain batching and reuse (default).
  On one Chromium 145 / RTX 3060 Laptop setup, `separate-fresh` reduced batched
  MLP time to a readable result from 2.85 to 1.50 ms, but eight calls sharing one
  readback were about 8% slower per call. Measure both for your workload.
- Extend opt-in AVX2 matmul coverage to common output widths such as 32, 256
  and 1024. Preserve existing 4x24 tiles. New tiles require enough work to
  amortize packing; larger new shapes require a single CPU worker.
- Reduce Python `numpy()` overhead by preparing and copying Tensor output in C.
  Returned arrays still own an independent copy.

- Honor explicit JavaScript backward seeds, including vector outputs and custom gradients.
- Preserve float16 rounding when a constant `where` result is widened in a fused kernel.
- Keep zero and non-finite inputs observable in floating self-division,
  multiplication by zero and self-subtraction. WebGPU arithmetic still follows
  its backend limits.
- Preserve input gradients for training dropout at `p=1`, without consuming RNG.
- Allow zero-width `unfold` windows on an empty axis.

- Move JIT replay input checks into C to reduce Python and JavaScript call
  overhead. Reject duplicate input buffers in direct C replay, realize lazy
  inputs together and retain detailed mismatch errors.
- Read Python Tensor.item() scalars without constructing a NumPy array.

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
- Compose Models with bounded symbolic input and output dimensions when
  bounds and shared dimension identities match. Named state stays fixed-shape.
- Allow masked Tensor indexing graphs that use the Invalid sentinel, matching
  pinned tinygrad while preserving final-kernel validation.
- Fix incorrect results and failures in dynamic-shape Models on Wasm and WebGPU.
- Add typed numeric buffer arguments to Python and JavaScript extension methods,
  and expose `scatter_reduce` and `unsqueeze` to C extension authors.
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
- Reject PGIR kernel option counts that exceed the remaining file and free only
  successfully parsed options on failure. Apply the same checks to bundled IR.
- Evaluate closed ONNX Loop carries of any shape once per iteration during
  import, preserving named-state reads in exported models. Initializers and
  generated checkpoint/readback data share the importer's 1 GiB data budget.
- Make INTERP float-to-integer casts wrap finite values at every integer width
  and reject infinities and NaNs, matching the pinned Python interpreter backend.
- Preserve admitted JavaScript JIT calls through reset and disposal. Reject
  overlapping direct JIT calls and unrelated same-Runtime work during capture;
  independent Runtimes remain usable.
- Make JavaScript Tensor disposal reject new operations immediately while
  waiting for admitted async calls. Repeated disposal preserves completion for
  Tensor, UOp, compiled JIT and extension owners.
- Add shared Model/Tensor lifecycle regressions for native, Node Wasm and browser
  CPU/WebGPU, and serial five-format import fuzzing to release acceptance.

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
  reductions. Add `log_erfcx` and `ndtri_exp` with gradients for tail computations.
- Marshal borrowed C strings between Wasm extension and core heaps.
- Keep JavaScript runtimes alive until asynchronous import cleanup completes,
  including CPU checkpoint reads. Reject malformed or lossy metadata consistently
  when setting values and restoring bundles.

- Enable custom UOp FP32 matmul kernels by default on Wasm only. Use
  `kernels: false` or `POLY_KERNELS=0` for generic lowering. Matmul kernels with
  contiguous K rows use four partial sums with strict multiply/add; rounding may differ from
  previous versions. Bias/activation may execute separately. Remove the legacy
  renderer matmul/reduction replacements and relaxed multiply-add fallback;
  other operations use shared optimization and target-level SIMD rendering.
- Reduce Wasm render-time allocations and vectorize mixed float/integer
  expressions. Add structural performance guards for kernel bytes, dispatches,
  frontend crossings and exported allocations; timing qualification remains separate.
- Add managed extension methods with C-derived signatures, strings and owned
  objects. Enforce runtime-scoped handles and ordered disposal. Add borrowed
  Model arguments and optional native execution imports to the installed SDK;
  Wasm rejects native-only imports and retains frontend-managed execution.
- Expose namespaced Model metadata in Python and JavaScript. Preserve reserved
  core keys and exact finite binary64 round trips in bundles; reject duplicate
  keys and embedded NUL. Raw IR does not carry application metadata.
- Fix computed-state shapes during Model composition, integer dot output dtype,
  CPU BF16 operation rounding, and interpreter floating-point rounding and scalar
  bindings. Diagnose malformed integer environment settings before using defaults.
  Report requested UOp source counts when the 65,535 limit is exceeded.
- Fix WebGPU NaN self-comparisons through bit classification. Batch Model output
  reads and overlap checked execution with readback without publishing failed
  outputs. Reuse bounded staging storage.
- Reduce shared runtime overhead through cached immutable replay metadata,
  early buffer-view lookup and invocation-local LINEAR scratch reuse. Cache
  recursive UOp digests instead of retaining schedule-cache source graphs.
  Release temporary gradient traversal storage.
- Fix HIP initialization, FP16 intrinsic selection, transfers and launch limits.
  HIP remains outside this release's acceptance matrix; these fixes do not
  establish complete backend qualification.

- Forward Node's environment to the Wasm core and expose browser compiler
  settings through JavaScript `create({env})` and `createAsync({env})`.

- Package a C graph-author SDK in Python and npm installs. New authors use an
  independent construction contract and required-import checks; existing
  core-ABI108 authors retain their loading path.

- Expose shared probability functions to Python, JavaScript and C graph authors.
  Add a stable normal log-CDF with gradients that remain usable in extreme tails.

- Improve error-function and inverse-normal accuracy, including small tail
  probabilities and center gradients. Fix log-gamma higher derivatives and
  negative arguments, and improve digamma precision in the shared C core.

- Import safetensors incrementally from original files, uploading each tensor
  directly to device storage without staging an entire checkpoint in Wasm.

- Backport upstream fixes for X86 narrow indices and NaN/mixed-width selections,
  integer bitwise simplification, native half-cast rounding and padded constants.
- Fix infinite log reductions, large-input activation values and gradients,
  low-precision max-gradient tie counts and integer-input variance.
- Preserve writes through strided and reshape views; fix repeated-axis einsum
  output ordering and aligned interpolation to a single element.
- Backport tinygrad #18278 to preserve accumulator storage in emulated-float
  reductions, fixing invalid graphs in BF16 attention and looped max/min.
- Add Qwen3.5 text-backbone prefill with separate full/linear attention masks
  and dtype-preserving checkpoint weights. Add composite text/image import,
  tied/untied language heads, packed vision and cached on-device sampling.
  Image grids are specialized explicitly; preprocessing stays outside the core.
- Add public Python/JavaScript composition examples for projected, normalized
  token embeddings with document-only filtering, validated against Perplexity's
  original Sentence Transformers pipeline.
- Share finite FP8 bounds across reductions, sort/pool padding and symbolic
  queries, fixing incorrect negative-value sorting and padded pooling.
- Add shared gated-delta attention with chunked prefill and explicit recurrent
  state, exposed through Python and JavaScript NN APIs.
- Require explicit binding exposure and pointer rules, checked against C
  declarations, without changing existing generated frontend adapters.
- Generate Wasm device-call signatures from C declarations and reviewed wait
  rules; preserve argument cleanup on asynchronous failures. Avoid rebuilding
  native and Wasm artifacts when regenerated bindings are unchanged.
- Generate remaining Python C signatures and native adapter registrations from
  the shared binding rules. Regenerate glue during package preparation, not
  installation; verify isolated source-package, wheel and npm installs.
- Clarify model configuration validation and share error formatting, reducing
  static-analysis false alarms without suppressing checks.
- Report a dimension error for scalar concatenation in Python and JavaScript.
- Fix gradient reduction when a bounded batch is initially bound to one.
- Improve native CPU tiling and multithreading for bounded batches. Avoid
  worker wake-ups for small runtime compute workloads.

- Respect process CPU affinity and container CPU quotas when choosing default
  worker counts for the CPU and X86 backends.
- Support compiled training dropout with fresh, reproducible masks for actual
  partial batches; checkpoint its random state and keep inference dropout-free.
- Add state-preserving Model optimizer groups for per-parameter learning-rate
  and weight-decay schedules, shared by Python and JavaScript.
  Loaded grouped checkpoints reject training until their groups are reapplied.
- Add optional linear/ReLU and piecewise-linear numerical embeddings to TabM.
- Preserve symbolic extents when concatenating Tensors.
- Fix WebGPU readback of float32 slices with nonzero buffer offsets.
- Validate padding and pooling arrays consistently across JavaScript backends;
  support 64-dimensional padding and preserve large int64 padding values.
- Generate shared array and owned-result bindings, including cleanup when
  Wasm argument allocation or a Tensor-pair call fails.
- Preserve long identifiers and expressions in generated CPU and GPU kernels;
  reject missing operands instead of emitting fabricated values.
- Share reduction-axis bindings across frontends, support all 64 dimensions in
  native JavaScript reductions, and reject fractional or wrapped axis counts.
- Reject lossy integer arguments consistently in generated JavaScript bindings.
- Synchronize shared compiler-setting access across native threads.
- Generate common Python, native JavaScript and Wasm bindings from C declarations.
  Share gradient-target and custom-gradient discovery in C, and fix the native
  graph-level logsumexp return type to match Wasm.
- Share variance construction in C using the current reference's accumulator
  and correction rules. Integer variance values change; excessive correction
  no longer silently uses a divisor of one in the C API.
- Reject floating-point bitwise operands in the C Tensor API and unsupported
  interpreter operations instead of returning fabricated values.
- Include dependencies and source links in graph diagnostics, not just the root.
- Require complete, correctly named parameter checkpoints in weight imports.
  Missing or unknown names fail before weights change; use named buffer writes
  for partial updates.
- Fix C activation and rounding scalar promotion: preserve large integers in
  `relu`, `floor` and `ceil`, and accept integer inputs in `leaky_relu`, `mish`
  and `hardswish`. Python and JavaScript now use these shared implementations.
- Fix C ELU promotion for integer inputs and JavaScript softplus/logaddexp
  scalar and broadcast construction to match the reference.
- Consolidate activation, comparison, clamp, triangular, repeat and layernorm
  graph construction in C for Python and JavaScript. Preserve scalar/Tensor
  parameters, wide integer values and optional bounds; add delegation checks.
- Route Python and JavaScript concatenation through the shared implementation,
  preserving the reference graph and avoiding redundant skip-tensor storage.
- Reject unsupported or misspelled TabM options instead of silently ignoring them.
- Add a Whisper Model factory and HF weight import, with internal self/cross
  attention caches, bounded prefill, decoding and fused token sampling.
  Audio preprocessing and transcription policy remain external.
- Fix assigning realized data to an unrealized Tensor expression, preserving
  independent source and destination storage.
- Use smaller WebGPU matrix-vector tiles for small outputs with sufficiently
  long reductions; retain existing schedules for large outputs and short reductions.

- Correct TabM batching, per-member training losses, independent output heads
  and member initialization. Classification averages probabilities, not logits.
  Newly constructed TabM models have different parameter names/shapes and seeded
  values; existing saved graphs retain their original behavior.
- Support partial batches and multi-output pinball loss in MLP, NAM and TabM.
- Change a Model's learning rate without rebuilding its training graph or
  resetting optimizer moments. Place training diagnostics and optimizer storage
  with the model rather than the runtime's default device.

- Compose existing Models inside Python/JavaScript author functions without
  executing intermediate calls; share captured weights across repeated calls.
  Initially supports static value entrypoints with explicit state inputs/outputs.
  Preserve child placement when the Runtime's default device changes.

- Share on-device Gumbel sampling between Tensor programs and transformer
  models, with optional top-k threshold filtering and captured RNG state.
- Avoid sorting small vocabularies during sampling; select block candidates
  for large vocabularies while preserving threshold ties and seeded results.
- Compare WebGPU tuned kernels under queued load instead of idle round trips;
  calibrate search samples and rotate scratch storage to limit cache bias.
  Reject failed final candidates rather than caching them.

- Preserve declared output shapes when composing imported Models through the C API.

- Compare tuned kernels with the default schedule at full size before caching
  the selection; allow opting out through BEAM_COMPARE.

- Reject invalid WebGPU pipelines before caching or dispatching them, and use
  supported workgroup limits when testing optimized kernels.
- Batch WebGPU dispatches while preserving upload/readback ordering and report
  command validation failures before returning Model results.
  Submit long batches incrementally so the GPU can execute while the host
  encodes subsequent work; retain validation across all chunks.
- Avoid preliminary Model input copies when realized Tensors cannot alias any
  input destination; preserve snapshots for conflicting inputs and views.
- Collect unused buffer storage without repeatedly scanning retained models;
  preserve shared views and verify incremental ownership in debug checks.
- Import regular ONNX ScatterND writes without expanding computed indices or
  saving large lookup maps. Limit host evaluation for irregular computed maps.

- Lower ONNX ScatterND overwrites with constant unique indices through a compact
  source map, avoiding decoder compilation memory blow-ups. Dynamic indices,
  duplicates and reductions retain the existing path. Saved models include
  four bytes per destination element or slice for each optimized source map.
  Temporary index readbacks are freed after each map instead of exhausting
  the import budget by retaining data that is no longer needed.

- Deduplicate Model ownership roots with a hash set and freeze imported ONNX
  initializers in one transaction, reducing model construction overhead.

- Match tinygrad's realization traversal cache for unaffected graphs, avoiding
  repeated scans of shared dependencies during model import and Tensor execution.

- Prefer a single Hugging Face checkpoint over a shard index when both exist
  in the same format, matching Transformers; safetensors still takes precedence.
- Track live storage dependencies incrementally, avoiding repeated traversal of
  unrelated model graphs during Tensor calls while preserving prompt reclamation.
- Keep Wasm Tensor handles above 2 GiB valid when passed to or returned from
  Model calls, instead of misclassifying signed pointer values as host data.
  Preserve unsigned addresses for host-buffer copies, release and kernel loading.
- Import ONNX files with long identifiers and format versions through 13,
  while rejecting unsupported device configurations and function overloads.
  Unroll bounded, constant-terminated loops with fixed-shape carried values;
  runtime-dependent loops and scan outputs remain unsupported.
- Match tinygrad's graph-rewrite worklist limit, allowing larger decoder graphs
  to import without hitting Polygrad's lower limit.

- Share Hugging Face checkpoint selection across C, Python and JavaScript.
  Downloads fetch only the selected files at one revision, not unrelated weight
  variants. Rejected pickle globals identify the unsupported symbol safely.

- Read restricted PyTorch ZIP state dictionaries through the shared HF importer,
  without executing Python code. Validate storage bounds, strides, checksums
  and resource limits; support all existing decoded scalar dtypes.
- Python HF loading prefers safetensors, supports `.bin` shard indexes, rejects
  missing shards and accepts pinned download revisions without downloading both formats.

Known limits: large FP32 reductions remain sensitive to accumulation order;
validate energy differences for probabilistic inference or use FP64 where
supported. Disabling Wasm kernels can reduce performance: a matched Qwen batch
diagnostic was about 23% slower after removing the old renderer shortcut.
That comparison used the previous shortcut-enabled build, not a universal
cross-machine speed guarantee. Token-call timing remains inconclusive.

WebGPU calls with host readback can be slower than 0.7.1: batched MLP was
about 2x slower in matched Chrome runs, while Qwen FFN was faster. This remains
a workload- and browser-dependent performance limitation.

## 0.7.1 (2026-10-08)

- Add EmbeddingGemma 2 builders and Hugging Face import for text, image and audio
  embeddings, with config-based modality selection and portable Model bundles.
  Mismatched image/audio token counts are rejected before inference and after
  reload. Tokenization and preprocessing stay external.
- Add Model input validation that runs without a C compiler, before changing
  inputs or state. Models with input checks cannot be exported as compiled
  programs or inlined into other graphs; use portable bundles instead.
- Models saved with 0.7.1 cannot be loaded by 0.7.0. Loading models saved by
  0.7.0 remains supported, as do existing frontend and graph-author extensions.
  C applications using the low-level model-file API must rebuild for its updated
  structure layout.

- CLIP zero projections now return finite zero embeddings and logits instead
  of NaNs, using the shared Tensor normalization with epsilon 1e-12.

- Fix `Tensor.tanh()` accuracy near zero in Python and JavaScript, including
  its gradients. Results can differ from the pinned Tinygrad implementation.

- Fix direct-X86 execution of kernels with more than 16 arguments, including
  larger PCA and neighbour-search graphs. Other execution backends are unchanged.

## 0.7.0 (2026-10-06)

- Restore Tensor roots after failed realization so compilation failures can be retried without reading unwritten storage. Reject reads of storage whose writes were attempted before a reported execution failure (PG-DIV-017).
- Release cancelled JIT capture handles and reclaim empty device-memory counters. Dispose JavaScript's private gradient temporaries eagerly; explicitly accessed gradients remain caller-owned.

- Close frontend gaps: expose C tokenization in Python, forward `create(kernels=...)`, and add JavaScript FUNCTION capture, integer Tensor helpers, reverse arithmetic options and UOp helpers. Match pinned UOp equality topology and Kaiming-uniform initialization in both frontends. Rebuild Wasm when JS export inputs change.
- Python `Tensor.kaiming_uniform` seeded values change: use pinned Tinygrad's uniform construction, default `a=0.01` and fan-in of 1 for one-dimensional shapes. Built-in NN layers do not call this helper, so their initialization is unaffected by this change.

- Retire completed logical update graphs after every materialization under `until_realize`, including view writes and indirect outputs. Fix growing eager-training time and memory while preserving portable gradients and explicit `always` retention.
- Match both comparison operand orders in gather load-collapse, as pinned Tinygrad does; prevent split large gathers from scanning the source for every output. Reduction splitting remains enabled.
- Expand internal shape workspaces from 16 to 64 axes so bitonic sort can construct large vectors without changing pinned Tensor graphs. Public Model binding ranks and ABI are unchanged.
- Add opt-in FP32 masked interval-sum lowering through the existing kernel policy on CPU, X86, interpreter, Wasm, CUDA and WebGPU. Preserve portable Tensor graphs and gradients; bound reads to the original mask domain (PG-DIV-016).
- Preserve outer-loop scope when closing an inner loop whose bound depends on it; fix the inherited Tinygrad closeout bug without changing Tensor graphs (PG-DIV-015).
- Preserve requested materialization boundaries in portable Models, preventing excessive fusion of sorting networks; realized Tensor.contiguous() still preserves both root identities. Avoid exponential shared-DAG traversal in symbolic validity and codegen address-space queries.
- Validate internal Model views up to the Tensor rank limit without expanding public binding ranks; expose the existing C sort constructor through extension bindings.
- Fix X86 loop live-in register constraints to match pinned Tinygrad, preserving division operands across nested loops.
- Require ABI108 for the added public gradient constructor and native symbol resolver; graph formats are unchanged.
- Add construction-only C extension loading in Python and JS, using the existing C API in the frontend's runtime, with generated Wasm argument copying and matching-ABI checks.
- Preserve logical and physical autodiff roots independently when exporting Tensor gradients as Models; retain detailed Wasm Model errors.
- Extend Graph descriptions with explicit gradient outputs, matmul, scalar-like constants, axis reductions, comparisons and bounded arange; reuse existing Tensor/autograd construction.
- Add fixed-shape Graph AUX state, bounded integer controls and simultaneous entrypoint writes using existing Model capture. Add Python/JS `readback=false` call options for device-resident iteration.
- Preserve boolean host inputs in Python Model calls instead of converting them to float32.
- Bound memory-planner search capacity to addressable offsets on Wasm32 and reject allocator size-rounding overflow.
- Use shared shape-qualified parameter names in C, CUDA, HIP and WGSL to prevent scalar/buffer name collisions without changing argument order.
- Promote integer round arithmetic like pinned Tinygrad, including integer-Pow expressions used by ONNX shape graphs.
- Extend ONNX import with constant Range, empty intermediates and graph-inferred output dimensions; raise the node limit to 4,096.
- Add differentiable bicubic Tensor interpolation and share its configurable cubic sampler with ONNX Resize (PG-DIV-014).
- Add DINOv2 input_image_size for a fixed input resolution, interpolating positions in the graph without changing checkpoint weights.
- Support bounded multi-axis Model inputs, including shared dimensions, with stride-aware transfers and portable signatures. State remains fixed-shape.
- Validate tokenizer.json byte-level BPE pipelines and honor explicit merge ranks. Reject unsupported stages; opt-in best effort can skip NFC with a warning. No Unicode normalization dependency; GGUF BPE is unchanged.
- Remove JavaScript's 4,096-token encode and 8,192-byte decode truncation limits on both native and Wasm runtimes.
- Match pinned Tinygrad GGUF splitting with compact Unicode character-class ranges, without a normalization-library dependency.

## 0.6.0

- Fix Wasm/WebGPU kernel argument addressing above 2 GiB, including large Qwen3 loads.
- Preserve per-lane variable shift counts in optimized X86 kernels.
- Fix float64 sine range reduction in shared codegen, preserving the full
  significand and covering finite double exponents without native-sine bypasses.
  Make Wasm scalar float-to-integer casts nontrapping, matching SIMD casts.
- Make CUDA graph-cache ownership weak while live JIT graphs retain their scratch
  buffers. Avoid temporary owning UOps during JavaScript JIT input inspection.
- Require pretrained cached Llama, cross-frontend ONNX encoder, selected custom
  kernels on CPU/Wasm/WebGPU and C examples in acceptance. Preflight checks pinned
  checkpoint files before the matrix. Add explicit Transformer GGUF loaders.
- Require C ABI107 and write PGIR22; continue reading PGIR19. PGPM10 is unchanged.
- Remove the deprecated context-global registry and its binding adapters. Model
  state is explicit and local; context statistics no longer include registry or
  entrypoint counts. BEAM, NOOPT, cache settings and buffer roles are unchanged.
- Add ONNX inference import in C, exposed as Model loading in Python and JS.
  Fixed or explicitly specialized graphs export as ordinary portable bundles.
- Remove WebGPU per-dispatch synchronization on ordinary launches; retain waits
  for readback and timing. Decompose Wasm transcendentals in generated kernels
  and pack independent SIMD lanes without changing reduction order.
- Fuse generation sampling with decode and use fixed-width full-chunk prefill
  alongside variable-width remainders. Qwen3 GGUF imports accept cache capacity
  and prefill chunk size through both frontends.
- Derive Python sdist sources from the Makefile. Use only `POLY_KERNELS` for the
  environment kernel switch, sampled at context creation.
- Retain eligible Wasm four-lane register accumulators as vectors, including
  default kernels, without changing lane arithmetic or reduction order.
- Add runtime-scoped opt-in packed GEMM for CPU and Wasm SIMD128. Small Wasm
  contractions retain generic lowering; default kernel selection remains off.
- Add opt-in WebGPU GEMM with cooperative workgroup tiling and no weight-packing
  dispatch; unsupported shapes retain generic lowering.
- Resolve Python Model buffer names in one C call instead of enumerating names
  across the binding boundary on every output readback.
- Add entrypoint-local integer controls, transient Model state and pre-write
  admission, including bounds derived from read/write views on build/import.
  Remove the unreleased author-precondition API and serialized predicate field.
- Share dense Llama/Qwen construction and add the owning C Transformer API,
  Python/JavaScript subclasses, variable-width prefill, prefix reuse and sampling.
  Conversation reset clears KV but preserves RNG progress; bundles omit KV history
  and retain RNG state. Generic Model has no generation methods.

### C registry migration

| Removed API | Replacement |
| --- | --- |
| `poly_param`, `poly_input`, `poly_target` | `poly_model_param`, `poly_model_input`, `poly_model_target` on a building Model |
| `poly_output`, `poly_aux` | `poly_model_output`, `poly_model_aux` with an existing Tensor value |
| `poly_register_buffer`, `poly_register_existing_buffer`, `poly_register_buffer_by_id` | Explicit `PolyBindingSpec` records passed to `poly_model_from_bindings` or its flattened adapter |
| `poly_alias` | Bind the same Tensor under multiple names using `poly_model_state` |
| `poly_register_entrypoint` | `poly_model_entrypoint` with named inputs, outputs and optional objective |
| `poly_ctx_get*`, `poly_ctx_named_*`, `poly_ctx_entrypoint_*` | Model-owned buffer and entrypoint accessors |
| `poly_ctx_set_trainable`, `poly_ctx_is_trainable` | `poly_model_set_param_trainable`, `poly_model_param_trainable` |
| `poly_model_from_ctx`, `poly_model_from_sinks` | `poly_model_build` for staged construction, or `poly_model_from_bindings` / `poly_model_from_binding_arrays` for existing tensors |

Models retain their graph roots; callers still own the supplied context unless
ownership is explicitly transferred. Outputs are values, not registered buffers
that callers must populate with STOREs. Both C onboarding examples use this path.

## 0.5.2 (2026-09-19)

This release requires C ABI101; PGIR19 and PGPM10 are unchanged. Intermediate
ABI numbers below describe development checkpoints, not package requirements.

- Fix X86 JIT crashes in Clang 18 sanitizer builds. Exempt raw JIT calls from
  compiler-only function-type checks while retaining ASan and other UBSan checks.

- Reject duplicate HF/GGUF checkpoint names and collisions after weight-name
  mapping. Preserve GPT-2/Qwen3's acceptance of unknown weights and make their
  successful imports quiet unless debugging is enabled.
- Correct the JavaScript package-composition example and label R as an
  unsupported prototype. Restore sealed migration-review text without changing
  its recorded hashes or current symbol mappings.

- Preserve execution of programs with incomplete optional estimates, including
  imported programs and CUDA graphs. Count kernels while omitting incomplete
  operation/memory estimates.

- Reduce replay allocation churn by sharing simplified PROGRAM estimates on
  retained runtime entries, preparing fixed runner launch bounds once, and
  using scratch storage for short device names. Dynamic bindings, PROGRAM
  identity and artifact formats are unchanged.

- Preserve exact integer UOp constants converted from finite floats beyond
  signed 64-bit range, matching Tinygrad without an overflowing C cast.
- Cache simplified CUDA graph estimates without freezing variable bindings.
  Fixed-shape replay avoids repeated expression walks; counters, COPY accounting
  and graph execution are unchanged.
- Keep Python >=3.9 support, including quantized GGUF decoding. Require an
  isolated Python3.9 installed-package lane in release acceptance, independently
  of CPython3.11 audit tooling.

- ABI101 removes the unused context-registry layer constructors poly_linear,
  poly_layernorm, poly_rmsnorm and poly_embedding. Use poly_model_* or explicit
  Tensor operations. The remaining context-global registry, from_ctx/from_sinks
  and low-level binding adapters are scheduled for removal in 0.6.0; migrate
  to Model-owned declarations/from_bindings. Share owned AUX snapshot creation
  between rotary builders; keep architecture-specific arithmetic unchanged.
- Fix Python 3.9 GGUF import annotations and report supported import routes
  when an import-only model type is called through Python/JS models namespaces.

- ABI100 scopes raw graph operations as poly_uop_* and makes polygrad.h an
  umbrella over core.h and domain headers. Tensor operations belong to tensor.h;
  dtype-ID adapters live in frontend.h/c and delegate to typed core APIs. Remove
  old raw-operation names rather than keeping aliases. Python/JS methods and
  PGIR19/PGPM10 are unchanged.

- ABI99 exposes the existing Tensor.cat handle implementation for shared C
  construction. Add CLIP, ViT, DINOv2 and DINOv3 ViT registry builders and strict
  HF imports, reusing shared patch/attention helpers. Fixed-resolution eval
  signatures, required-weight readiness and portable Model artifacts; no
  frontend-specific model execution. Vision fixtures include gated FFNs and
  register tokens. No change to PGIR/PGPM formats.

- Qwen3 now owns rotary tables as auxiliary state, using the shared Model RoPE
  helper. New models require only token input x; existing bundles retain their
  serialized signatures. Remove duplicate GGUF table initialization. ABI98 and
  portable formats unchanged. The shared helper rounds rotary angles to float
  before sinf/cosf; old Qwen imports evaluated double angles with sin/cos before
  casting. New logits can therefore differ slightly; this is not bitwise parity.

- ABI98 removes redundant GPT-2/Qwen checkpoint entrypoints. Use generic HF/GGUF
  loaders; model-specific decoded adapters are private. Reject zero Qwen GGUF
  attention heads before width derivation instead of terminating the process.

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

Shared-runtime concurrent Python calls remain unsupported; use one runtime per
thread and keep cleanup there.

- Typed and bounded-batch Sequential/Graph inputs; embedding, normalization,
  split-half RoPE, attention, cast and permute components reuse shared C owners.
  Preserve symbolic extents in embedding/rotary helpers and mean reductions.
  Share parameter/frequency construction with Llama without changing its artifacts.

- Unify C/Python/JS configuration factories and expose GPT2 through the shared
  built-in family table. Checkpoint-required GPT-2/Llama/Qwen reject execution
  and export until complete parameter writes; tied aliases share readiness.
- Canonicalize portable export identities across load/save without sharing
  runtime storage. Report named input dtype/shape and missing-objective errors.

- Accept exact native CPU identities such as `CPU:1` for uniform Model placement,
  matching module maps in Python and JS. Add `poly_model_set_device_name` (ABI93);
  preserve the enum API and reject unsupported ordinals without changing the Model.

- Fix INTERP mixed-dtype numeric stores, packed integer writes and invalid
  conversion rejection; reject mismatched Wasm vector stores and correct scalar
  signedness/width conversions. Preserve reshaped Model inputs across device-map
  cuts, including batched linear layers and portable round trips.

- Request safe-point residency collection when a covering storage owner is
  retired, including final views and Model/JIT graph owners. Keep ordinary
  replay/readback scan-free without a byte threshold or release-time graph walk.
- Skip ordinary residency scans on already-backed/virtual Tensor realization,
  matching Tinygrad's no-op path. Preserve growth-budgeted IR sweeps and
  pre-allocation reclamation, and add repeated
  JIT/readback and bounded-storage regressions. Include scalar readback in the
  independently budgeted JIT/Adam release performance workload.
- Stop shape inference at cached ancestors, matching Tinygrad's recursive
  property traversal. Avoid repeatedly walking retained training history without
  changing the default logical policy. Release performance acceptance now checks
  eager execution and an Adam training step independently against published0.5.1.
- Remove the unreleased Python per-call locking/handle wrapper after measuring
  eager-loop overhead. Keep direct CDLL calls and cache immutable device mappings.
  Shared-runtime Python concurrency remains unsupported and explicitly documented.
- Isolate Node native callbacks per worker environment and keep Linux addon
  cleanup code loaded across worker teardown.
- Synchronize shared dtype/tokenizer initialization, render counters and CPU
  compiler-cache bookkeeping; use independent temporary cache-publication files.
- Guard integer divisors only at invalid padded coordinates, including fused
  scans (approved PG-DIV-010). Valid-coordinate division by zero is unchanged.
- Preserve Tinygrad MAX operand order for NaNs in simplification, constant
  folding and INTERP. Preserve RNG streams across logical-policy changes.
- Include the X86 renderer in x86-64 Python package builds. Correct the README
  device-map example and distinguish GCC support from Clang float16 support.
- Compare C smoke performance in alternating pairs against the pinned 0.5.1
  source checkpoint instead of a machine-local absolute baseline. Record machine
  load and affinity around release gates; preserve each workload's noise budget.

## 0.5.1 (2026-09-17)

C ABI92, PGIR19 and PGPM10 are unchanged. Wasm/INTERP mixed-dtype raw stores
remain a known limitation; portable custom kernels must cast explicitly.

- Type C-rendered STORE destinations from their memory dtype and extent.
  Reject mismatched vector stores instead of reinterpreting bits; explicit
  casts and scalar C numeric assignment remain supported.
- Reject unknown JavaScript Tensor constructor options before allocation.
  Use `.reshape(...)`; `{shape: ...}` was previously ignored.
- Correct and deduplicate README examples, including executable custom kernels,
  integer pretrained tokens, runtime counters and async startup.

## 0.5.0 (2026-09-16)

Package version 0.5.0 targets Tinygrad v0.14.0 with C ABI92, PGIR19 and PGPM10.
Registered parity debts remain open; this is not a claim of exhaustive parity.
The development entries below include intermediate ABI and format versions;
the versions above describe the final release.

- Initialize Model storage on its actual host-addressable backend without a
  retained staging copy. Fix Wasm symbolic CPU-alias construction and unsigned
  heap addressing above2GB. ABI92 and artifact formats are unchanged.
- Make release tooling explicit: Clang Format14, source/version-bound analyzer,
  UTF-8 subprocesses, package build dependencies and verified native-failure
  fallback. Keep the stricter shared Tinygrad fixed-width Z3 failure separate
  from release's required general/division proofs.

- Share SDPA and dropout construction in C across models, Python and JS. Match
  Tinygrad's half-precision multiplication with widened reduction; use explicit
  GQA and the existing context RNG. C SDPA signatures changed: ABI92, unchanged
  PGIR19/PGPM10 and package0.5.0. No new attention executor.
- Llama HF configuration defaults omitted rms_norm_eps to1e-6; rejected bias
  settings now return INVALID rather than a success status with no Model.

- Keep ordinary GPU Model state device-resident; allocate host shadows only for
  explicit raw C access. Preserve aliases, initialization and rollback, and avoid
  cached Model host pointers. WebGPU checkpoint replacement uses importWeightsAsync;
  bound-program async imports now await readback. No ABI/artifact-format change.
  Raw C host views must be reacquired after Model operations, including writes;
  their contents are no longer implicitly refreshed. Typed reads return copies.

- Avoid copying immutable Python HF shards at the ctypes boundary; preserve
  mutable-input snapshots. Release JS readback temporaries after single/batched
  reads, including asynchronous and failure paths. No ABI/format change.

- Allocate portable Model state on its initial physical bindings instead of
  retaining duplicate logical-buffer storage. Preserve capture, placement and
  import semantics; no ABI or artifact-format change.

- Accept either retained embedding/head name in tied Llama HF checkpoints;
  reject conflicting duplicates and incomplete untied state. Add a strict,
  pinned pretrained CPU/CUDA logits/replay/bundle gate. ABI91 unchanged.

- Add the shared C Llama family and Python/JS factories: dense Llama 2/3.x,
  fixed-window logits, MHA/GQA, llama3 RoPE scaling and tied weights. HF imports
  validate complete state; Python propagates C import diagnostics. ABI91,
  unchanged PGIR19/PGPM10. KV-cache generation is not included.

- Fix C causal attention's mask dtype to match Tinygrad's boolean masking;
  preserve Model authored-state restrictions in registry tests. Release preflight
  rejects incompatible CPU compilers and source-audit Python versions before
  starting the matrix. No ABI or artifact-format change.

- Reject truncated or allocation-failed IR tuple/RANGE metadata imports without
  destroying the caller's Runtime. Expand private/shared import, alias isolation,
  compiled interchange and output-lifetime coverage across frontends.

- Give BEAM a tag-independent core UOp content key instead of PGIR export.
  Compare complete cache keys before replay; verify core-only linking without
  Model/codecs. No ABI or model artifact version change.

- Fix chained view assignment through pending writes without buffer identity.
  Preserve Tinygrad's read-order semantics across logical policies and frontends.
  Reject malformed PARAM slots during metadata collection without dropping the
  pre-lowering or cached-CALL safety checks. ABI/artifact versions unchanged.

- Preserve explicit Runtime ownership across Python Tensor helpers and NN/state
  constructors; add bound rt.nn, rt.Model and rt.models using existing implementations.
  Reject foreign assignment/realization before mutation. Fix no-kernel typed views
  of realized storage, including batched ZIP headers. ABI/artifact versions unchanged.

- Python rand_like preserves the source Runtime for derived Tensors, fixing
  dropout Model capture outside the default context. Import equivalence checks
  cover canonical round trips, independent state and compiled CPU signatures.

- Callable Models with a loss capture shared-state evaluation/training graphs.
  Preserve authoring roots/modes, isolate RNG, retain AUX effects during training,
  and reject effectful reads/async capture. C ABI90; PGIR19/PGPM10 unchanged.

- Model.fit accepts bounded batch sizes and host/Tensor/mixed datasets. Explicit
  remainder='keep' admits supported smaller tails; default error and drop remain.
  Slice views stay on-device and release after each step or failure. No ABI change.

- Reject unsupported empty Model input bindings before modifying earlier rows.
  Check and jointly release Wasm Model entrypoint/loss/output allocations on
  failure; do not enter C or write address zero. ABI/artifact versions unchanged.

- Preserve bounded leading Model dimensions through capture, portable export and
  invocation. Keep owned result shapes/values stable across calls; bind training
  reductions through core symbolic mean. Fix import remapping of ALU BUFFER -1
  sentinels, which could generate invalid kernel arguments after loading. C ABI89,
  PGIR19; dynamic bound-program export rejects and PGPM10 remains unchanged.

- Model host bindings may include concrete shapes; reject mismatched shapes
  before input writes while retaining flat-storage calls. C ABI88; wire formats
  unchanged. Add ordered fixed-size host minibatches to frontend fit, explicit
  remainder rejection/drop, integer epoch validation, and JS fitAsync for WebGPU.

- Model calls accept fixed-shape, same-context/device Tensor inputs and return
  independently owned device Tensor outputs. Array-only calls are unchanged.
  Realize pending input effects once before snapshotting; preserve results across
  calls and borrowed Model disposal. Share C admission with training and keep
  WebGPU invocation/release on its async queue. C ABI87; wire formats unchanged.

- C model families and HF/GGUF loaders can borrow caller contexts. Frontends
  use their selected/default Runtime; standalone C factories still own contexts.
  Release construction Tensor wrappers after publishing Model roots, restore
  caller defaults on failure, and reject zero attention heads before division.
  C ABI 86; package 0.5.0 and PGIR18/PGPM10 unchanged.

- Portable Model imports can borrow a Runtime context, with fresh storage
  identities per import and retained parser roots through publication. Fix
  partial entrypoint cleanup after allocation failure. C ABI 85; portable
  artifact versions unchanged. Standalone C and bound-program ownership remain.

- Complete Model usability: Node path save/load and async save stay in its host
  adapter; browsers accept bytes and reject filesystem paths. Add metadata-only
  summary in both frontends, reject declared async capture/loss callbacks before
  invocation, and reject Python save after disposal. Add named-output linear
  export/prediction examples to maintained cross-language acceptance.

- Model constructors accept callable objects, Tensor bindings, or explicitly
  tagged Sequential/Graph configurations through existing C builders. Replace
  trace with from_callable/fromCallable (and fromCallableAsync). Collect object
  state by default; explicit params overrides it. Remove state=; is_param=False
  now selects AUX in params, while set_trainable preserves a frozen PARAM role.
  Add bundle save/load conveniences, Python dispose and mapping train_step,
  and optimizer string names in both frontends. C ABI84 and formats unchanged.

- Rename device/library environment overrides to POLY_DEV and POLY_LIB;
  remove POLY_DEVICE/POLYGRAD_LIB. Use DEV as the shared fallback and preserve
  explicit runtime choices. Reject unsupported target syntax and invalid
  Python library paths without fallback. Initialize Node-Wasm BEAM/NOOPT once
  per module; preserve POLY_DEBUG=0 precedence. ABI84/package0.5.0 unchanged.

- Preserve complete DISK identities in lazy empty Tensor construction through
  the shared C factory. Add scalar/UOp `Tensor.const` in Python/JS and preserve
  Python bound-variable graphs during construction. Explicit UOp dtypes cast
  the graph; failed casts reject construction instead of using a default value.
  C ABI84; package0.5.0 and PGIR18/PGPM10 unchanged.

- Count successful cold-WebGPU HOST snapshot writes in C, without changing
  storage or counting failed publication. Guard test registration capacity and
  make buffer-ownership fixtures runnable on native and Wasm.

- Fix JIT output/input alias corruption using Tinygrad's write-only input
  snapshot protection in the shared C core. Restore Python in-place arithmetic
  assignment and reject capture-time Tensor host reads in Python/JS. ABI83 and
  package/artifact versions unchanged.

- Separate typed C creation and capability probing from FFI adapters; expose
  ABI lookup through the core header. Remove no-op CPU cache flushing and unused
  debug exports. Report operation-specific probe budgets as not evaluated.
  C ABI83; package0.5.0 and PGIR18/PGPM10 unchanged.

- Fix shared C call preparation for bitcast-view assignment, preserving original
  storage and typed slice arguments. WebGPU's unaligned-offset limit remains open.

- Add explicit idle-runtime schedule-cache clearing in C, Python and JS.
  Release cache-owned keys and LINEARs without automatic collection or eviction
  of other caches. Reject active execution/capture and suspended WebGPU work.
  Pointer-key lifetime parity remains debt032; package/format versions unchanged.

- Organize C layer/optimizer programs under `src/nn/` and named Model layer
  construction under `src/models/layers.*`. Add shared LSTMCell/InstanceNorm
  programs and C Model LSTM construction; frontends call shared layer graphs.
- Add shared LARS/LAMB/Muon optimizer graphs and Newton–Schulz composition.
  ABI81 extends optimizer configuration; package/artifact versions do not change.
- Share LayerNorm/GroupNorm/BatchNorm programs in C; preserve symbolic batch
  dimensions in GroupNorm and use actual reduced extents, not allocation
  maxima, in raw C mean. Match BatchNorm's `sz` keyword and dtype-object
  Context settings. Allocate empty storage before frontend readback without
  promising initial values. Reject unsupported Model optimizer kinds before
  replacing existing configuration.
- Correct RMSNorm accumulation and SDPA boolean masks/accumulation; preserve
  Tensor view-assignment publication in optimizers and strip interleaved
  assignment effects from call finalization's returned storage views.

- Match Tinygrad's X86 REX encoding for byte-demoted mixed-width register
  operands, fixing non-finite isclose wrong results under register pressure.
  Add exact instruction-byte and execution regressions; retain exact
  backend-specific Python rounding expectations. ABI and formats unchanged.

- Match Tinygrad's X86 conditional-address lowering for gated vector loads.
  Fix GPT-2 embedding forward/training rejection; preserve scalar CMOV for
  uint64 addresses and normalize compound boolean gates. ABI unchanged.

- Select both Python DEV and standalone C POLY_DEVICE in the X86 test lane;
  add a recipe regression preventing mixed CPU/X86 checkpoint comparisons.

- Honor the existing CPU→Wasm alias in Model placement and module device maps,
  matching Tensor placement. Unknown/default explicit targets remain rejected;
  physical device metadata, C ABI and graph formats are unchanged.

- Point HLB verification at the pinned Tinygrad 0.14.0 checkout without changing the workload. Cover WebGPU queued failure/disposal paths, remove a stale unused Python buffer layout, and reject obsolete migration inventory paths. Document schedule-cache key retention as open debt PG-PARITY-032; runtime behavior, ABI and package versions are unchanged.

- Complete half-precision LOG2/SIN decomposition and retain pinned polynomial/reciprocal construction. Support integer MULACC and exact 2^63 power-of-two rewrites; remove the legacy non-uint64 THREEFRY decomposition. Reject final kernel CALL-publication failures instead of treating them as no-match. ABI/package versions unchanged.

- Preserve complete ordered active ranges and full materialization END keys; retain split paths and dependencies during kernel extraction. Make extraction-map allocation and buffer-limit substitution fail explicitly. Use float64 intermediates for int64→float64 decomposition. Record the existing 16-axis STAGE limit separately from range count. ABI/package versions unchanged.

- Correct symbolic flip/reduction extents, singleton ranges, scalar staging and consumer deduplication in indexing. Preserve RANGE dependencies through reshape; fail closed on substitution errors. Match full movement coordinate mapping without weakening partial-index suffix checks. ABI and package versions unchanged.

- Fix FUNCTION gradient input classification, failed parameter-compaction publication and retry after failed symbolic shape resolution. Validate raw permutation/flip shapes, preserve symbolic flatten extents and forward UNSHARD dtypes on rewrite. Document unsupported FUNCTION backward flags/callbacks and diagnostic provenance. ABI/package versions unchanged.

- Fix autograd root seed preservation, tuple gradient accumulation, symbolic reshape dimensions and reverse COPY device selection to match Tinygrad v0.14. Propagate target-walk allocation failure instead of returning zero gradients. ABI and package versions unchanged.

- Widen runtime scalar bindings to signed64 across scheduling, JIT, timing and supported backends (C ABI80). Add JS UOp.bind with BigInt admission; reject out-of-domain frontend values. Preserve wide integer diagnostics on wasm32. Larger Python-integer bindings remain a documented gap; package versions and graph schemas are unchanged.

- Port postcompile local-workgroup selection using independent scratch storage and cached PROGRAM dimensions. Share timing buffers with BEAM; reuse existing runtimes without inserting tuning-only handles. Preserve selected dimensions across JIT replay and executable export/import. No ABI or package-version change.

- Validate launch dimensions without truncation or substitution; preserve unit metadata for interpreter execution. Correct executable CALL access classification and waited kernel/CUDA-graph elapsed accounting. Reject overflowing lane-binding counts before copying inputs. ABI and package versions unchanged.

- Size UOp diagnostic strings from their contents; long PARAM bounds no longer write beyond the former 256-byte allocation.

- Preserve typed PARAM bounds across C, Python and Node/Wasm: fractional/infinite endpoints and arbitrary integers no longer narrow to int64. Keep numeric CSE/ordering and symbolic folding exact; preserve multiple_of and volatility in graph codecs. C ABI79, PGIR18 and PGPM10 require matching bindings/artifacts; package versions and int32 runtime bindings are unchanged.
- Key ordinary compiled execution by the CALL's exact device identity rather than its PROGRAM's backend target; CPU and CPU:1 no longer share a runtime-cache entry.

- Correct derived uint64 bounds before int64 projection and prevent a cleanup crash when exact-interval allocation fails. Add native/Wasm bounds, reduction-clamp and compiler/runtime controls. ABI/package versions unchanged.

- Fix INTERP scalar-binding overreads and negative int64 CUDA scalar arguments in ordinary and graph execution. Reject failed JIT input-signature rewrites before capture. Scalar-binding ABI and package versions unchanged.

- Reject out-of-range runtime scalar bindings instead of silently narrowing them. Abort scalar binding, memory planning and JIT lowering on substitution failure; preserve the original graph for retry. The existing int32 binding domain is tracked as PG-PARITY-028, not a parity allowance. ABI/package versions unchanged.

- Allocate only active PROGRAM globals; allow copying empty storage in ordinary and CUDA graph execution. Correct C arena address alignment (including wasm32) and reject overflowing allocations. Wasm runtime sanitizer failures now stop the gate. ABI/package versions unchanged.

- Match Tinygrad 0.14 symbolic launch limits and reduction matcher axes/arity/boolean-zero contracts. Failed guard inspection no longer publishes partial range shrinking. ABI/package versions unchanged.

- Retarget shared contracts to Tinygrad v0.14.0. Preserve vector gated-load alternatives after movement lowering and correct Wasm scalar predicates in SIMD selection. Keep ABI78 and package versions unchanged.

- Match pinned default late integer decomposition and comparison graphs, including division/multiplication by one, signed division corrections, negative comparisons and singleton intervals.
- Consolidate shared elementwise/UOp construction and move placement, call ordering and cache utilities out of frontend adaptation. Remove the private frontend catch-all and duplicate declarations; verify C/C++ headers. C dtype-ID cast users include frontend.h. Existing frontend ABI/package versions unchanged.

- Preserve INDEX lane metadata and strong local-storage dtypes. Resume partial PROGRAMs without repeating lowering or X86 register allocation; restore missing program metadata and estimates while retaining supplied stages. ABI/package versions unchanged.

- Preserve reduction-axis and loop-barrier dependency order, distinguish ALU from absent address space during load insertion, reject graph IF/ENDIF before linear cleanup, and key compiled programs on supported compiler settings without narrowing TC options to one byte. ABI/package versions unchanged.

- Preserve LOCAL stage integer identities through grouped reduction, CSE and graph serialization. C ABI78, PGIR17 and PGPM9 require matching frontends/artifacts; package version remains0.4.2.

- Preserve full-width schedule argument slots, reject overflowing graph-source counts, and fail buffer-limit lowering on allocation/count failure. Match pinned precompiled-output dependencies on the STORE value. Source-arity debt remains explicit; ABI/package versions unchanged.

- Stop retaining CPU shadows during buffer readback; returned arrays remain independent copies. Reject invalid transfer extents and missing allocator callbacks. Range-cache allocation failure now follows the existing fatal-OOM policy instead of overflowing or reporting an empty range set. ABI/package versions unchanged.

- Make required Qwen CUDA and HF fixture gates fail on unavailable execution/dependencies; preserve individual optional HF skips. Add isolated installed sdist/npm native-and-Wasm acceptance with actual native-build failure. Reject nonzero Python WINO requests instead of silently ignoring them; Winograd remains unimplemented. ABI/package versions unchanged.

- Fix shared reduction lowering: preserve complete loop tuples and outer dependencies, discover mergeable ENDs from the graph, preserve cloned range metadata, and fail cleanly on local scratch allocation failure. Grouped reductions no longer bypass LOCAL staging when non-group loop counts exceed Tensor rank. LOCAL stage integer identity remains registered parity debt; ABI and package versions are unchanged.

### Safety
- Preserve exact large linearizer priorities and TUPLE_ORDER, reject failed temporary ordering allocations, honor NO_MEMORY_PLANNER, propagate mandatory heuristic failures, match literal LOCAL admission and SHRINK reindex topology, and preserve X86 hexadecimal compiler errors and whitespace semantics.
- Match pinned scheduler negative-axis and proved full-axis options; reject oversized symbolic BEAM candidates and preserve strict NVRTC compiler errors. Do not specialize symbolic matvec dimensions through the static shape cache.
- Correct TC swizzle lane mapping and keep warp arithmetic weak until index lowering; nonuniform CUDA FP16/F32 matmul now matches pinned Tinygrad with BEAM off/on. Fix symbolic optimizer threshold, shared-memory and divisibility decisions without treating dynamic extents as zero.
- Remove fixed scheduler metadata/addend limits, preserve copied scheduler ownership on failure, and cancel timed-out BEAM compilation without leaking compiler subprocesses. Align TC/matvec admission and full-axis option history with pinned Tinygrad.
- Size and order native beam scratch using PARAM storage metadata and the C scalar ABI; normalize optimized END ranges before candidate verification. Rejected candidates no longer hide this missing normalization behind baseline execution.
- Release CUDA renderer scratch on rejection, remove fixed64-parameter storage in C/CUDA renderers and C beam timing, and preserve Wasm's optional size output. Beam scratch allocation checks size and allocation failure; ABI75 and package versions unchanged.
- Make C buffer set/attach/adopt transactional and status-returning (ABI75); preserve old storage on metadata allocation failure and reject unsafe alias replacement. Propagate host/file construction failures and clean up mappings. Wasm rejects failed host-write allocation before touching address zero and preserves cold WebGPU bindings on registration failure. Package versions unchanged.

### Added
- C-backed IGNORE_BEAM_CACHE through Python Context and JS runtime.ignoreBeamCache (ABI77; package versions unchanged).
- C-backed BEAM policy through Python Context and JS runtime.beam (ABI76; package versions unchanged), with selected-backend candidate compilation/timing and validated search-cache replay. WebGPU search timing requires optional timestamp queries.
- Exact scalar/tuple/deviceless UOp and Tensor device metadata across Python/JS through C (ABI74). Deviceless operands compose with concrete devices without implicit transfer; C owns result backend selection. Package versions remain unchanged.
- Full-name Tensor device transfer across C/Python/JS (ABI73; package versions unchanged), including native DISK destinations. Opt-in source/dependency/toolchain-locked reuse of original Tinygrad controls; Polygrad always executes.
- Shared C DEFAULT_FLOAT/DEFAULT_INT policy across dtype commitment, promotion, compiler keys and Python/JS controls (ABI72; package version unchanged).
- NOOPT compilation policy in C/Python/JS, including program-cache separation and context restoration; preserve explicit BEAM and required lowering.
- C einsum scalar operands, ellipses and uppercase labels, with Tensor sum accumulation semantics.
- Like/normal factories, product/log reductions, normalization, exact GELU, shape helpers, padding modes and sparse-loss options across Python/JS with shared C owners.
- Shared C spatial operations across Python/JS: average pooling, max-pooling ceil/indices, unpooling, interpolation, transposed convolution, and Invalid-backed anonymous storage.
- Shared C indexed reads/writes with Python/JS syntax adapters, writable frontend grad references, and ordinary BCE reduction selection.
- Shared C/Python/JS pointwise math, finite/closeness checks, copysign/lerp, weighted logits BCE and NLL reductions with autograd.
- Shared C/Python/JS all/any and cumulative sum/product/extrema, including split scans and first-occurrence extrema indices.
- Add a source-locked CPU upstream ops test lane, separate from unchanged-test coverage; retain forward/gradient assertions and explicit known-failure baselines.
- C-backed `models.Sequential` and `models.Graph` factories, with explicit WebGPU async variants. Shared JSON configurations construct ordinary Models using a bounded component catalogue, fresh Repeat expansion, explicit parameter sharing and existing training/export paths.
- One-time Model.trace callable capture, JS traceAsync for WebGPU, and custom-model interchange/lifetime regressions.

### Changed
- C ABI71 includes the Tensor extensions and compiler-policy accessors; package versions remain unchanged.
- Extend the max-pooling C Tensor signature for ceil mode and optional indices (introduced in ABI69).
- Python Tensor.dtype now returns DType objects. UOp.const/variable use value/name-first signatures with an optional explicit ctx keyword; old context-first calls are removed.
- Rename Instance/PolyInstance and their public symbols to Model/PolyModel across C, Python and JavaScript, without compatibility aliases (introduced in ABI68).
- Keep training on Model, with private training/root-publication boundaries and one shared sealing path for explicit bindings, callable capture and C families.
- Python state reads now return independent copies; named typed reads/writes and interface metadata are available in both frontends.

### Fixed
- Read scalar values, not their pointer addresses, in Wasm runner argument packing; add the wasm32 sanitizer runtime regression to the full matrix.
- Consume explicit kernel options before automatic search, reject invalid options, and split structurally divisible symbolic scheduler bounds without substituting maximum dimensions.
- Preserve END predicate/effect dependencies and full RANGE tuple ordering; consume horizontal axes only once in grouped reductions. Reject invalid PROGRAM global slots before runtime argument indexing.
- Avoid undefined signed arithmetic in float64 and FP8-FNUZ dtype decomposition. Reject failed range-propagation scratch allocation without changing PCONTIG or leaking/using a partial range map.
- Correct C GGUF Q4/Q6 bit-plane ordering and byte-aligned reads; reject incomplete conversion and failed Model weight writes. Reclaim failed matcher/binding allocations and reject failed IR root traversal.
- Model import rejects malformed/partial HF shards, GGUF spans and incomplete quantization blocks. Correct GGUF I8/I16/I32 IDs to24/25/26; reclaim partial IR metadata, Model names and safetensors metadata, and prevent F32 byte-count overflow.
- INTERP rejects failed local/index-map allocations and invalid active image stores; checked sizing avoids signed overflow, and loop-local storage is reclaimed on success and failure.
- Shape allocation failures no longer poison cached rank or pass NULL to a shape copy. Preserve initialized-dimension invariants in Tensor consumers.
- Match configured dtype construction in indexed writes, embedding, raw cross-entropy/mean, QR and seeded factories. Raw C sparse cross-entropy now rejects floating class indices like Tinygrad rather than silently casting them.
- Preserve native DISK COPY effects, exact paths and mapped-storage validity through chained copies and readback. Python Path-to-Path construction copies to the requested file. Wasm file mapping remains unsupported.
- Reject empty storage-view shortcuts safely and missing allocator transfer callbacks before staging or writes.
- Reject float shifts and integer arange overflow; infer wider integer ranges when required. Permit randn integer/bool output casts and preserve configured dtypes in derived range graphs.
- Select rounded division after promotion; preserve uint64 scalar/full literals, STACK alias gradients, and strong-typed storage when cloning weak computations. Reject invalid factory shapes and avoid narrowing movement sizes/offsets to int32.
- Match paired/broadcast index construction, last-duplicate writes, detached storage aliases, weak RHS admission and mixed bool/int list indices. Preserve all int64 words in Wasm dimension/stride marshalling and shape reads.
- Match pinned sign dtype/NaN behavior and ordered erf/softplus/isinf construction. Preserve 8/16-bit cast and intermediate arithmetic values in Wasm and WGSL; fix negative float-to-narrow conversion in those backends and INTERP. WGSL correctness extension is registered as PG-DIV-008; no Tensor graph allowance.
- Preserve scan accumulation dtypes and exact identities; add zero-aware product gradients, restore pinned triangular construction, correct linearizer STORE range accounting, and execute nested interpreter IF store masks.
- Validate PAD/SHRINK offsets and extents in shared C shape inference, rejecting definite invalid slices while preserving pinned unresolved-symbolic admission. Match boolean minimum's XOR graph and bypass redundant symbolic rewriting of constant shape lanes.
- Route Python/JS `min` through dtype-aware C inverse/MAX/inverse, preserving unsigned zero, signed minima and exact integer masks. Preserve NaN when folding negative fractional powers; match pinned signed-zero negative-power constants.
- Expose parsed Python DEV target requests and reject unsupported nonzero IMAGE execution; restore earlier Context settings when entry fails. Correct the upstream runner's numeric disabled-backend setting.
- Add Python/JS maximum-shape and pad/shrink-to helpers, optional shrink axes, and identity-preserving full slices/empty flips; preserve symbolic shrink source identities through existing C constructors.
- Add matching Python/JS storage-size and floating-point dtype queries; reject weak storage widths. Reject conflicting explicit owners for existing UOp constants and read source manifests as UTF-8 independently of locale.
- Align JS null/scalar-zero, integer-list truncation and weak/ragged/nonfinite admission with the pinned constructor contract; preserve BigInt precision for integer storage on native, Wasm and browser paths.
- Match pinned Python Tensor(None) scalar-zero construction, integer-list storage truncation and non-scalar weak-dtype rejection; preserve normal NumPy conversion and ragged-input validation.
- Host Tensor writes materialize pending COPY/assign effects before updating current physical storage; preserve logical policies and buffer identity without replacing graph roots. JS adds copyFromAsync for writes requiring WebGPU materialization.
- Interpret Python Tensor bytes as owned raw storage instead of numeric input; preserve typed BF16/FP8 encodings. Expose the existing C lossless-cast predicate through the corrected scalar dtype FFI layout.
- Canonicalize symbolic movement shape operands before graph construction and identity checks; reject mismatched PAD/SHRINK ranks in C composition helpers.
- Normalize and validate C permutation axes, preserve identity permutations, and flatten nested INDEX operations with empty coordinate tuples to match pinned Tinygrad.
- Match pinned weak-lowering tag semantics for fresh constants, ALU resources, and gated addresses.
- Align call construction with pinned requested-base and virtual/ALU rules; remove training markers and reuse shared parent storage. Model import explicitly materializes closed initializers into owned storage.
- Preserve invalid-value markers through scalar promotion and weak lowering; match pinned UNSHARD boundaries and MSELECT storage-identity checks without merging device lanes.
- Include missing Python source-distribution headers and verify manifest dependency closure. Repair the native coverage target's compiler flags and per-source profile paths.
- Deduplicate tied trainable storage after freeze/unfreeze, preventing duplicate Adam updates and assign cycles.
- Select the declared objective and invalidate objective-dependent caches; switching losses no longer silently reuses the previous gradient graph or publishes a hardcoded loss buffer.
- Preserve typed named objective storage while converting C loss diagnostics to float32.
- Include persistent non-optimizer AUX in model-only exports.
- Route uniform placement to the uniform C API. WebGPU capture initializes the device and retains construction ownership through queued snapshot work.

### Removed
- Empty ResNet, ViT and Llama model placeholders and obsolete mirror exclusions; no implemented model family was removed.

## 0.4.2 (2026-07-06)

### Added
- Sync-first JavaScript default API with lazy default runtime exports, explicit runtime creation, and explicit async startup/readback variants.
- Split browser distribution into sync and async bundles with package-export coverage for Node, browser, and async entrypoints.

### Fixed
- WASM specialized matmul relaxed-SIMD validation now probes Node execution semantics instead of hardcoding one V8 flag.
- WASM relaxed-madd operand order is corrected, with relaxed-madd enabled for the ABT specialized matmul path and strict SIMD retained for AB until benchmarks justify it.
- Browser WebGPU lazy-init capability reporting now updates `caps.f16` after device initialization.

## 0.4.1 (2026-07-05)

### Fixed
- Python package repair release: wheels built from the PyPI source distribution
  now include the pure Python `polygrad` package files in addition to
  `polygrad._native`. The npm 0.4.0 package was not affected.

## 0.4.0 (2026-07-05)

### Added
- Tinygrad-style custom kernels across C, Python, and JavaScript frontends, including UOp `CALL` execution, compile/JIT replay, grouped stores, reductions, comparisons, unary ops, and repeated input mutation coverage.
- Structured linalg APIs for QR modes, triangular solve, Cholesky, Cholesky solve, solve, and least squares, implemented as portable tensor-composed fallbacks with NumPy and Torch reference coverage.
- Expanded native x86 backend work aligned with tinygrad X86 instruction selection patterns, plus common and x86-specific C, Python, and JavaScript coverage.
- Batched typed readback helpers and stable tensor input update APIs for compiled loops.
- Qwen3 GGUF smoke coverage on native CUDA/CPU and browser WebGPU, plus jax-js WASM comparison benchmarks for generic kernels, matmul, and model-shaped workloads.

### Changed
- Node and browser runtimes now use the unified C realization path for WASM/WebGPU execution and ship refreshed package artifacts.
- Runtime placement preserves the split between exportable logical tensor roots and realized physical roots after device placement.
- Python source synchronization now includes the engine JIT sources required by the shared runtime in sdist and wheel builds.

### Fixed
- CUDA compiled replay now rebinds custom-kernel producer outputs for downstream compiled consumers.
- WebGPU WGSL rendering now handles `COPY`/`UNROLL`-wrapped multi-output custom-kernel stores and selects the correct lane for unrolled/vector store values.
- WASM, CUDA, and x86 lowering fixes for custom-kernel reductions, floor division/modulo, typed constants, and vector/lane rendering.
- Advisory capability checks now cover sort, argsort, and topk queries that direct execution already supported.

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
- Interpreter backend (`interp.c`): walks linearized UOps directly in C without external compiler. Handles all scalar types, BITCAST (int32/float32 bit reinterpretation), RANGE/END loops, DEFINE_REG accumulators, and the full codegen decomposition pipeline (EXP2 polynomial, LOG2, SIN). Serves as correctness oracle.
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
