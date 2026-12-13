# Polygrad JavaScript

The JavaScript API for Polygrad, a tensor library and JIT compiler built around
a C11 port of tinygrad. It provides tensors, automatic differentiation and
neural-network layers in Node.js and browsers. Load models trained in Python,
or build and train them in JavaScript; browser execution needs no Python server.

[Project overview and shared C/runtime reference](https://github.com/polygrad/polygrad#readme) | [Python guide](https://github.com/polygrad/polygrad/blob/main/py/README.md)

## Contents

- [Install](#install)
- [Quickstart: Tensors](#quickstart-tensors)
- [Quickstart: Models](#quickstart-models)
- [Working With Tensors](#working-with-tensors)
- [Training](#training)
- [Models](#models)
- [Devices And Runtimes](#devices-and-runtimes)
- [Browser](#browser)
- [JIT And Compile](#jit-and-compile)
- [Custom Kernels](#custom-kernels)
- [Package Integration](#package-integration)
- [API Overview](#api-overview)
- [C-authored graphs](#c-authored-graphs)
- [Troubleshooting](#troubleshooting)

## Install

```bash
npm install polygrad
```

The package includes TypeScript declarations for CommonJS, ESM and browser
imports. Use TypeScript 5.2 or newer with `moduleResolution` set to `NodeNext`
for Node. With `bundler` resolution, add `"browser"` to `customConditions`
to select the browser declarations. Use `createAsync` from `polygrad/async`
for WebGPU. Browser models load bundle bytes, while Node also accepts paths.

Requires Node 18 or newer. The CPU backend needs a C compiler at runtime:
clang is recommended, with GCC as the fallback when clang is absent.
Generated float16 kernels require clang's `__fp16` support. Wasm needs neither.
Browser/WebGPU setup is covered in [Browser](#browser).

### Native installation

Node tries to build the native addon during install, using a C/C++ compiler,
Python and the platform's `node-gyp` build tools. If that fails, runtime
creation can still use the WASM core. To skip native compilation:

```bash
POLYGRAD_SKIP_NATIVE=1 npm install polygrad
```

For a source checkout, see [building from source](https://github.com/polygrad/polygrad#building-from-source).

## Quickstart: Tensors

```js
const { Tensor } = require('polygrad')

const a = Tensor.rand(3, 4)
const b = Tensor.rand(4, 5)
const c = a.dot(b).softmax(-1)

console.log(c.toArray())  // 15 values: three rows of five probabilities
```

Autograd:

```js
const { Tensor } = require('polygrad')

const x = new Tensor([1, 2, 3], { dtype: 'float32' }) // gradients need floats
const loss = x.mul(x).sum()

loss.backward()
console.log(x.grad.toArray())  // [2, 4, 6]
```

For browser setup and WebGPU execution, see [Browser](#browser).

## Quickstart: Models

Fit `y = 3x + 2` in Node with a captured Model:

```js
const { Model, Tensor } = require('polygrad')

const net = {
  a: new Tensor([0], { dtype: 'float32' }),
  b: new Tensor([0], { dtype: 'float32' }),
  forward({ x }) { return { prediction: x.mul(this.a).add(this.b) } }
}
const model = new Model(net, {
  inputs: { x: Tensor.empty(5) },
  targets: { y: Tensor.empty(5) },
  loss: (outputs, { y }) => outputs.prediction.sub(y).square().mean()
})
try {
  model.fit({ x: new Float32Array([-2, -1, 0, 1, 2]), y: new Float32Array([-4, -1, 2, 5, 8]) },
    { epochs: 100, optimizer: 'sgd', lr: 0.1 })
  console.log(Array.from(model.forward({ x: new Float32Array([3, 4, 5, 6, 7]) }).prediction))
} finally {
  model.dispose()
}
```

### Load a Model trained in Python

First run the [Python export example](https://github.com/polygrad/polygrad/blob/main/py/README.md#quickstart-models)
to create `linear.pgb`, then run this in the same working directory:

```js
const { Model } = require('polygrad')

const model = Model.load('linear.pgb')
try {
  const { prediction } = model.forward({ x: new Float32Array([3, 4, 5, 6, 7]) })
  console.log(Array.from(prediction))  // approximately [11, 14, 17, 20, 23]
} finally {
  model.dispose()
}
```

See [Models](#models) for capture, minibatches, state and checkpoint loading.

## Working With Tensors

### Creation And Dtypes

Shape constructors accept either `Tensor.zeros(2, 3)` or `Tensor.zeros([2, 3])`:

```js
const { Tensor } = require('polygrad')

const a = Tensor.zeros([2, 3])
const b = Tensor.ones([2, 3])
const c = Tensor.randn([2, 3])
const d = Tensor.arange(6).reshape(2, 3)
const e = new Tensor(new Float32Array([1, 2, 3, 4])).reshape(2, 2)
```

JavaScript arrays containing only integer-valued numbers infer `int32`, even
when written as `1.0`. Use `{ dtype: 'float32' }` or a `Float32Array` for
floating-point work such as gradients. Typed arrays preserve their dtype.
Set shape with `.reshape(...)`, not a constructor option. The constructor's
public options are `dtype`, `device`, `logical`, and `isParam` (`is_param`).
Unknown constructor options are rejected.

### Math And Indexing

```js
const { Tensor } = require('polygrad')

const x = Tensor.arange(12).reshape(3, 4)
const y = x.permute(1, 0).reshape(2, 6)
const z = y.relu().sum(1)
const picked = x.gather(1, new Tensor([[0, 2], [1, 3], [0, 1]], { dtype: 'int32' }))
```

Probability math uses shared C implementations: `x.erf()`, `x.erfc()`,
`x.erfinv()`, `x.ndtri()` (standard Normal quantile), `x.digamma()` and
`x.lgamma()` (log absolute Gamma). These support autograd and Model capture;
derivatives at domain endpoints and poles are not defined.
Use `x.logNdtr()` for the standard Normal log-CDF and `x.neg().logNdtr()`
for its log survival probability; taking `log()` of a CDF can lose the tails.
`x.ndtriExp()` inverts the log-CDF directly from log probabilities at most zero,
without exponentiating them. `x.logErfcx()` computes the log scaled complementary
error function without forming its exponential factor. Snake-case aliases
`log_ndtr`, `ndtri_exp` and `log_erfcx` are also available.

`x.maskedSelect(mask, size, fillValue)` selects values in row-major order.
`x.nonzero(size, fillValue)` returns int32 coordinates. Specify a size for
JIT capture. Excess rows are truncated and missing rows are filled with
zero by default. Without a size, the length requires a host read. Use
`await x.maskedSelectAsync(mask)` and `await x.nonzeroAsync()` on WebGPU.
`weights.multinomial(3)` draws three indices per row without replacement.
The second argument enables replacement.

### Reading And Updating Data

Polygrad tensors are lazy. Build expressions freely, then call `realize()` or
read data back.

```js
const { Tensor } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3, 4]))
const y = x.mul(3).sub(1).realize()

console.log(y.toTypedArray())  // Float32Array
```

For repeated loops, reuse tensor buffers instead of constructing new source
tensors:

```js
const { Tensor } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3, 4]))
x.realize()
x.copyFrom(new Float32Array([5, 6, 7, 8]))
```

Use `toTypedArrays()` when reading several outputs together.

```js
const { Tensor } = require('polygrad')

const x = new Tensor([1, 2, 3])
const a = x.add(1)
const b = x.mul(2)
const [aData, bData] = Tensor.toTypedArrays(a, b)
```

Readback forms:

```js
const { Tensor } = require('polygrad')

const y = new Tensor([1, 2, 3]).mul(2)
console.log(y.toArray())              // typed array on sync runtimes
console.log(y.tolist())               // nested JS arrays
console.log(y.sum().item())          // item() requires a scalar

const [a, b] = Tensor.toTypedArrays(y, y.add(1))
```

### Linear Algebra

```js
const { Tensor, linalg } = require('polygrad')

const A = new Tensor([[4.0, 2.0], [2.0, 5.0]], { dtype: 'float32' })
const b = new Tensor([1.0, 3.0], { dtype: 'float32' })
const x = linalg.solve(A, b)

console.log(x.toArray())
```

The functions in `linalg` call the corresponding Tensor methods.
`linalg.svd(A, false)` and `A.svd(false)` both return reduced factors.
`rt.linalg` accepts tensors from the same runtime. `rt.optim` aliases
`rt.nn.optim`.

Use `svdvals` for descending singular values and `eigvalsh` for ascending
eigenvalues of real symmetric matrices. `matrixRank(A, {atol, rtol, hermitian})`
counts values strictly above `Math.max(atol, rtol * largest)` in int64.
The default relative cutoff is the larger matrix dimension times the
working precision's epsilon, or zero when a positive absolute cutoff is
given. Use `hermitian: true` for absolute eigenvalues from the lower triangle.

`vectorNorm(A, ord, dim, keepdim)` accepts one axis or a list of axes.
`norm(A)` computes one Euclidean norm over all elements.
`matrixNorm(A, 'fro', [-2, -1], false)` also accepts `'nuc'`, ±1, ±2 and
±Infinity. `cond(A)` defaults to the ratio of extreme singular values.
Orders other than ±2 require square inputs.

`const [p, l, u] = linalg.lu(A)` uses partial pivoting and reconstructs
square or rectangular inputs with `p.matmul(l).matmul(u)`. For square
matrices, `det` returns the determinant and `slogdet` returns its sign and
log absolute value. Use `solve` and `inv` on nonsingular matrices. Singular
systems can produce nonfinite results. Avoid pivot ties for LU gradients.
`x.pinv()` computes the Moore–Penrose inverse of each matrix. For a
minimum-norm least-squares solution, `x.lstsq(b)` applies the same
one-sided Jacobi factors directly. Both support tall, square and wide
inputs. The optional relative cutoff in `x.pinv(1e-4)` and
`x.lstsq(b, 1e-4)` must be a finite nonnegative number. Singular
values at or below the cutoff times the largest are discarded. The
default is `1e-5` for float32 and `1e-12` for float64. Earlier versions
of `lstsq` applied this cutoff to squared singular values. The derivative
of the retained subspace is first order. Avoid rank changes when
differentiating. Higher derivatives of these two methods are unverified.
For consistent rank diagnostics use `x.matrixRank({rtol: t, atol: 0})`
and pass the same relative cutoff to both solvers. Their defaults differ.

On WebGPU, [WGSL floating-point rules](https://www.w3.org/TR/WGSL/#floating-point-evaluation)
allow arithmetic to treat subnormal inputs as zero. For example, a system
scaled by 2^-149 can lose a nonzero float32 direction before the solver
can rescale it. If those values matter, rescale the matrix and right-hand
side together before uploading them or use the CPU backend.

`const [w, v] = x.eigh()` returns ascending eigenvalues and eigenvector
columns of a real symmetric matrix or batch with fixed shapes. The lower
triangle is used by default. Choose `x.eigh('U')` for the upper triangle.
The unused triangle has zero gradient. Eigenvectors can flip sign and
their gradients require distinct, well-separated eigenvalues. These
operations compute in float64 for float64 inputs and float32 otherwise.

Triangular solves support symbolic batch sizes and right-hand-side column
counts; the triangular matrix order must remain static.

## Training

Use Tensor autograd when you want to control the training loop:

```js
const { Tensor, nn } = require('polygrad')

const model = new nn.Linear(4, 1)
const opt = new nn.SGD(nn.getParameters(model), { lr: 0.01 })

const x = Tensor.randn(8, 4)
const target = Tensor.randn(8, 1)

const wasTraining = Tensor.training
Tensor.training = true
try {
  opt.zeroGrad()
  const loss = model.call(x).sub(target).square().mean()
  loss.backward()
  opt.step()
} finally {
  Tensor.training = wasTraining
}
```

`output.backward(seed)` propagates an explicit Tensor seed and accumulates into
input gradients. Without a seed, the output must be scalar and its seed is one.
`output.gradient(x, y, { gradient: seed })` returns gradients for selected targets
without accumulating them. The seed and targets must belong to the same runtime.

`pg.nn.optim.RMSprop(params, {lr, alpha, eps, momentum, weightDecay})` provides
uncentered RMSprop with zero square averages and epsilon outside the square
root. State uses at least float32. It shares the C optimizer builder with Python.

For SGD, Adam, AdamW, LARS and LAMB, pass `{fused: true}` to update all
parameters as one flat vector. LARS and LAMB then share one trust ratio
across parameters, which changes training. Separate updates remain the default.

`await optimizer.dispose()` releases optimizer-owned state and rejects later
steps. It preserves parameters, their gradients, buffers and supplied learning-rate
Tensors. Replacing `optimizer.lr` does not transfer ownership to the
optimizer. `await optimizerGroup.dispose()` closes every contained optimizer,
waits for pending cleanup, and is safe to repeat.

For long eager training loops, dispose each temporary Tensor when it is no
longer needed; anonymous expression chains otherwise wait for JavaScript GC.
`zeroGrad()` and `Tensor.dispose()` release gradients kept private by the
frontend. Reading `tensor.grad` exposes that Tensor to the caller: it stays
valid after `zeroGrad()` or disposal of its parent, and the caller must dispose
it when finished. Caller-supplied gradients follow the same rule. Clear input
gradients too if you do not want them accumulated. For repeated training of a
fixed graph, Model training avoids constructing frontend temporaries each step.

## Models

Start with [Quickstart: Models](#quickstart-models) for fitting and cross-language loading.
More runnable scripts are in [JavaScript examples](https://github.com/polygrad/polygrad/tree/main/js/examples).

For stateful loops, `await model.callAsync('step', {}, {controls: {iteration: i}, readback: false})`
executes without collecting outputs and returns `{}`. Use `await model.readBufferAsync(name)`
for occasional snapshots. `models.GraphAsync` accepts fixed-shape state and explicit
entrypoint writes through the shared
[Graph schema](https://github.com/polygrad/polygrad#configuration-driven-models).

### Capture and input rules

Callable capture copies parameter and auxiliary state into the Model. Later writes
to the authoring Tensors, or their disposal, do not change the captured state.
Names referring to the same storage share one copy within each Model.

- `controls` declares named integer variables. Pass values through
  `model.call(name, inputs, {controls: {...}})`. An entrypoint's `controls` mapping
  overrides shared declarations; `{}` declares none. Controls must occur in that
  entrypoint's graph. They are currently inference-only; combining them with a loss
  is rejected during construction. Pass training data through Tensor inputs instead.
- Object authors expose `forward(inputs)`; their Tensor attributes supply state
  unless `params` overrides it. With a loss, construction captures evaluation
  and training forwards against the same state. The author runs twice during
  construction, never during `forward` or `fit`.
- Set the seed before construction. BatchNorm/RNG updates belong to Model-owned
  state. Authoring Tensor roots and `Tensor.training` are restored even on
  failure, but arbitrary JavaScript side effects are not rolled back.
- Two independently named lazy constants, such as `a = new Tensor(2)` and
  `r = new Tensor(2)`, can merge into one logical node and cause
  `ambiguous state occurrence` during capture. Reuse one Tensor if the names
  should share state. For independent state, construct one from host data, e.g.
  `a = new Tensor(new Float32Array([2])).reshape([])`. Calling `.realize()` on
  the scalar constant alone is not sufficient.
- Authored assignments require auxiliary state (`is_param_(false)`); the
  optimizer updates parameters. Without a loss, capture uses the current
  `Tensor.training`; changing it later does not recapture the graph.
- On WebGPU, construct with `await pg.Model.fromCallableAsync(author, options)`.
- Inside the synchronous author, `child.forward({x})` with Tensor inputs inlines
  an existing Model. Repeated calls within one capture reuse the same weight
  snapshot; subsequent slicing or sampling stays in the combined graph.
  Import children first; on WebGPU,
  `await child.placeAsync('WEBGPU')` before capture. Children must share the
  runtime/device. Capture supports static and bounded symbolic value entrypoints
  with matching bounds and shared dimension identities. Named state stays
  fixed-shape. It supports explicit
  state inputs/outputs; internal state writes, integer controls and input checks are
  rejected. The parent owns one weight copy, independent of later child writes or disposal;
  both copies occupy memory until the child is disposed.
  The author must remain synchronous and must not start async reads or execution.
- Inputs may have bounded dimensions, including `[N, N]` and independent
  `[N, M]` axes. State shapes remain fixed.
  Storage currently reserves maximum capacity; empty calls reject.
  Flat typed arrays can infer one variable axis. For multiple variable axes, use
  a Tensor or provide
  `{data: typedArray, shape: [rows, columns]}` as a Model input binding.
- Tensor inputs must share the Model's runtime and device. Any Tensor input
  makes outputs owned device Tensors; array-only calls return host arrays.
  Results retain their values and shapes across later calls and Model disposal,
  but not runtime disposal. Dispose results when finished. This uses device
  copies; it is not zero-copy or differentiable Model composition.

Saved bundles preserve auxiliary/RNG and optional optimizer state. To replace
weights, use `model.importWeights(bytes)` on synchronous backends or
`await model.importWeightsAsync(bytes)` on WebGPU. The latter snapshots the
supplied bytes and reads current device state for rollback.
Weight imports require every persistent parameter, auxiliary buffer and existing
optimizer buffer selected by the default export, with matching names, shapes and
dtypes. Transient state is excluded. Errors name the missing or
mismatched tensor before any writes. Use `writeBuffer` for partial updates.

### Minibatches

`fit` accepts `{ batchSize, epochs, optimizer, lr }`. Minibatches visit samples
in order; there is no implicit shuffling or padding. An incomplete last batch
is rejected unless `remainder: 'drop'` skips it or `remainder: 'keep'` processes
a smaller extent allowed by the Model's input bounds. On WebGPU, use `fitAsync`.

### Tabular Models

For numerical tabular data, `pg.models.MLP`, `NAM` and `TabM` accept
`batch_size` as an upper bound; smaller batches work with `remainder: 'keep'`.
Use their `Async` constructors on WebGPU. TabM trains individual members and
averages them for regression. With `loss: 'cross_entropy'`, its `output` is
log mean member probabilities; apply softmax to obtain probabilities.
`await model.callAsync('members', {x})` returns raw member predictions with
shape `[batch, members, outputs]`.
Cross-entropy targets are class probabilities or one-hot rows, not integer IDs.

TabM's `dropout` (default `0`) applies only during training. Its seeded random
state advances for each actual batch and is included in saved models; inference
uses the same parameters without dropout. Optional `num_embeddings` accepts
`{type: 'linear_relu', d_embedding: 16}` or
`{type: 'piecewise_linear', d_embedding: 16, bins: edges}`.
Supply strictly increasing bin edges for each numerical feature, fitted on
training data. Piecewise embeddings use the reference's version B with an
optional `activation: true` (default `false`). `layers[0]` remains the number of
raw features. Categorical encoding and fitting bins are outside this template.

For quantile regression, set `loss: 'pinball'`, `quantiles: [0.1, 0.5, 0.9]`
and three output units (the last `layers` entry, or NAM's `n_outputs`). Targets
have shape `[batch, 1]`. Levels must be strictly increasing and between zero
and one; the loss averages samples, levels and (for TabM) members. It does not
constrain quantile crossing or perform calibration.

After configuring an optimizer, `model.setLearningRate(lr)` changes its rate
without rebuilding the training graph or resetting moments. On WebGPU use
`await model.setLearningRateAsync(lr)`. For separate rates and weight decay, call
`await model.setOptimizerGroupsAsync([{params: ['weight'], lr: 0.001,
weight_decay: 0.01}, {params: ['bias'], lr: 0.01}])` after `setOptimizer` and
before the first training step. Cover every parameter once; list only one name
for tied parameters. Omitted rates inherit the optimizer's defaults. Repeat
this call to change rates or regroup parameters without resetting moments;
use it instead of `setLearningRate` when groups are enabled. The synchronous
method is `setOptimizerGroups`. After loading a checkpoint, reapply the optimizer
configuration and groups; saved moments and random state resume from the checkpoint.
Training rejects a grouped checkpoint until its groups have been reapplied.

### Saving And Loading

`Model.load` uses the default runtime; use `pg.Model.load(...)` for an explicit
runtime. Browser callers pass bundle bytes to `Model.fromBundle`, not filesystem
paths. Each load owns independent state; tied aliases inside a Model remain tied.
Disposing the Model does not dispose its runtime.
Newer releases load older portable models; files saved by a newer release may
require that release or later. Check the changelog when exchanging models.

`save()` returns bundle bytes; Node also supports `save(path)`. Optimizer state
is included unless `{ includeOptimizer: false }` is supplied. To resume training,
reapply the optimizer configuration after loading.
On WebGPU, use `await model.saveAsync()` to read weights into a portable bundle.
Loading via `Model.load` / `Model.fromBundle` is synchronous; execution uses
`forwardAsync` / `callAsync`.

See [export products](https://github.com/polygrad/polygrad#export-products)
for portable bundles, bound programs and weights, including JavaScript methods.

### Application metadata

`model.setMetadata('owner', value)` and `model.getMetadata('owner')` write/read
detached application JSON; `null` removes the key. `transformer`, `polygrad` and
`polygrad.*` are reserved. Embedded NULs are rejected. Finite binary64 numbers
round-trip exactly; encode integers outside its exact range as strings. Metadata
survives bundles, not raw IR. Application edits do not invalidate execution caches.

### ONNX Import

`pg.Model.fromONNX(modelBytes, { dimensions: { batch: 2 } })` imports a supported
ONNX graph as an ordinary inference Model. Omit `dimensions` for fixed shapes.
Pass inputs by their ONNX names to `model.forward(inputs)` or, on WebGPU,
`await model.forwardAsync(inputs)`. Outputs retain their ONNX names.

For external weights, pass `externalData: { 'weights.bin': weightBytes }`;
the loader does not fetch files. Initializers are copied into frozen state.
Placement and bundle save/load work as for other Models; training objectives
and Transformer generation methods are not inferred. See the
[ONNX import reference](https://github.com/polygrad/polygrad#onnx-import).
Constant-terminated loops with fixed-shape carried values are unrolled during
import; runtime-dependent loops and scan outputs are rejected.

### Pretrained And Configured Models

`Tokenizer.fromGGUF` reads supported vocabulary-ranked BPE metadata.
`pg.Tokenizer.fromJSON(jsonBytes)` loads validated byte-level BPE: explicit
merge rules, GPT-2 ByteLevel or the recognized Qwen/Llama split patterns, and
literal added tokens using one matching phase (a common `normalized` flag,
without `single_word`, `lstrip` or `rstrip`). Unsupported pipeline stages fail
with a specific error.
JSON does not infer BOS/EOS roles, insert special tokens, pad or truncate;
decode retains special tokens.
Encoding accepts embedded NUL, and decoding preserves both NUL and leading U+FEFF.

`pg.Tokenizer.fromJSON(jsonBytes, {strict:false})` additionally permits a
declared NFC normalizer to be skipped, with a console warning at load time.
Pass `{strict:false, onWarning(diagnostic) { /* inspect or report */ }}` to
receive the owned warning record instead. Its `code` is
`TOKENIZER_NORMALIZATION_SKIPPED`; strict failures throw an Error with `code`
and `diagnostic`. A throwing warning handler frees the unpublished tokenizer
and preserves the handler's exception. Warning delivery is independent of debug
verbosity.
This can change token IDs for decomposed text; it is not exact Qwen tokenization.
No other unsupported stage is ignored. CLIP pipelines, WordPiece and Unigram
still require an external tokenizer, such as Hugging Face tokenizers.
It is not a Polygrad dependency.

For C-built model types and `models.Sequential` / `models.Graph`, see
[shared JSON reference](https://github.com/polygrad/polygrad#configuration-driven-models).
Their configurations support typed inputs, one bounded leading batch dimension,
and shared embedding, normalization, RoPE and attention components. For example,
`{dtype:'int32',shape:[{name:'batch',min:1,max:32},16]}` declares token batches of
1 to 32 rows. Pass `Int32Array` token data; the signature determines its batch size.

`models.GPT2` and `models.Llama` construct checkpoint-required models. Load
weights or explicitly write every parameter before calling or exporting them.
Partial writes do not initialize a parameter; explicitly written zeros do.

For batch-one FP32 Llama decoding, set `cache_capacity` and `prefill_chunk_size`
in the configuration; the factory returns a `pg.models.Transformer` subclass.
After loading weights, `appendTokens(new Int32Array(ids))`
returns last-token logits; use `await appendTokensAsync(...)` on WebGPU.
C handles variable-width chunks up to `prefill_chunk_size` and checks capacity
before writing the cache.
`decodePosition` reports the committed count. `reset()` (or awaited `resetAsync()`)
starts a new conversation without changing weights or rewinding sampling.
Bundles preserve RNG state but load with empty KV caches. Reset after execution
failure, cache-writing direct calls, weight writes or placement during a conversation.
Read-only calls and rejected inputs preserve the conversation. Read `decodePosition` only
after pending operations finish.
Use `pg.models.Transformer.load(bundle)` to restore generation methods;
`pg.Model.load(bundle)` stays generic. Iterate tokens with
`for await (const token of model.generate(ids, {temperature:0, maxTokens:32}))`.
Sampling runs in C; `ids` is an `Int32Array`. `prefillTokensAsync(ids)` reuses a
matching prompt prefix; `rewind(position)` discards a suffix without clearing storage.
Load or adopt only trusted Transformer bundles: bounds checks do not verify
the causal, append-only cache semantics required by prefix reuse and rewind.

`pg.models.list()` reports construction and checkpoint capabilities; see
[supported models](https://github.com/polygrad/polygrad#supported-models).
Calling `pg.models.Qwen3(...)` reports that it is import-only and points to
`pg.Model.fromGGUF(...)`; it does not construct an uninitialized model.

Whisper HF imports expose `encode(input_features)` followed by `prefill(tokens_prefill)`
or `decode(tokens_decode)`, called through `await model.callAsync(...)`. Features
are batch-one FP32 log-mels `[1, num_mel_bins, 2*max_source_positions]`; tokens
are `Int32Array`. Pass `{controls:{start_pos: position}}` to decoder calls;
`maxSeqLen` sets the maximum prefill chunk. `decode_sample` takes `tokens_decode`
and `sampling.temperature` and returns `sampling.decode_token`, sampling on-device.
Use `await model.resetTransientAsync()` and encode again for a new recording.
Saved models load with empty caches. Audio preprocessing, tokenization and
transcription policy (language/task tokens, suppression and timestamp rules)
remain the caller's job; this is not Whisper's full `transcribe` pipeline.

`Qwen35Text` imports a `qwen3_5_text` configuration and text-backbone weights
through `pg.Model.fromHF`. Call `forwardAsync` with `Int32Array` inputs
`input_ids`, `attention_mask` and `position_ids`, each containing
`maxBatch * maxSeqLen` values; it returns float32 `last_hidden_state`.
F32/F16/BF16 weight storage is preserved, including BF16 emulation on WebGPU.
Only full attention obeys `is_causal`; linear attention stays causal. With
`cache_capacity` in a causal configuration, use
`await model.callAsync('prefill', {tokens_prefill: ids}, {controls: {start_pos: offset}})`
or `decode` with `tokens_decode` for one token. These return `hidden_prefill` or
`hidden_decode`; prefill takes `maxSeqLen` tokens. Supply consecutive offsets;
`resetTransientAsync()` clears the caches, and saved models load with empty
caches. This is a text backbone, not a token generator, vision model or complete
embedding pipeline.

Composite `qwen3_5` support uses the same importer with `modalities: ['text']`
in their configuration. `Qwen3_5Model` returns hidden states;
`Qwen3_5ForConditionalGeneration` returns `logits`, `logits_prefill` and
`logits_decode` (the latter shaped `[batch, vocabulary]`). A cached single-batch
generator also exposes `decode_sample` with the same inputs as Whisper above.
Tied heads share embedding storage.

For images, select `modalities: ['text', 'image']` and set `image_grid_thw` in the
configuration to the processor's grid array. This specializes the graph to those
grids; a different grid requires another import. `forward_image` takes int32
`input_ids`, `attention_mask`, `image_position_ids` (`[3, batch, sequence]`) and
`image_grid_thw`, plus float32 packed `pixel_values` from the checkpoint's image
processor. It returns `logits_image` or `hidden_image`. Incorrect image-slot counts
and grids are rejected before execution. With caches, `prefill_image` takes the
same inputs except `attention_mask`, requires an unpadded prompt, and returns
`logits_prefill_image` (`[batch, vocabulary]`) or `hidden_prefill_image`.
Follow it with `decode`/`decode_sample` at `start_pos=maxSeqLen`; rotary offsets
are retained internally. Reset caches before a new prompt. Tokenization, image
processing and multimodal position IDs remain the caller's responsibility.
Use the checkpoint's `generation_config.json` for stopping tokens; nested text
configuration defaults can differ.

[Late token embeddings](https://github.com/polygrad/polygrad/blob/main/js/examples/late_embeddings.js) composes a backbone, a
checkpoint projection and normalization through the public Model API, with a
document-only token mask. The same recipe supports Perplexity's late-embedding
checkpoint; use its original tokenizer, prompts and skip-token IDs. The importer
does not automatically interpret Sentence Transformers pipeline metadata.
Use `Model.fromHFAsync` with safetensors URLs to avoid whole-file allocations.
Available device memory and the largest individual tensor still limit model size.

For cached Qwen3 generation, use `pg.models.Transformer.fromGGUF(bytes,
{cacheCapacity:4096, prefillChunkSize:64})`. The loader validates the generation
contract; `pg.Model.fromGGUF` accepts the same cache options but stays generic.

Qwen3 GGUF imports take only `x` (`Int32Array`) and return `output`:
`(await model.forwardAsync({ x: tokenIds })).output`. Rotary tables are
Model-owned state, included in saved bundles. Older bundles retain their
original signatures; inspect them with `model.entrypoints()`.

### Hugging Face checkpoints

Load HF config and weight bytes with `pg.Model.fromHF(configBytes, weightFiles)`.

`weightFiles` accepts safetensors or restricted PyTorch ZIP state dictionaries
(`.bin`/`.pt`), through the same C reader on Node and Wasm. The reader never
executes Python code. It supports ordinary tensor dictionaries, storage offsets
and nonnegative strides; it rejects pickled model objects, custom classes,
compressed entries and legacy non-ZIP files. See the
[checkpoint limits](https://github.com/polygrad/polygrad/blob/main/py/README.md#hugging-face-checkpoints).
`fromHF` takes complete file bytes; use `fromHFAsync` below for range loading.
Neither method adds model architectures or tokenizers.

Use `pg.Model.planHF(filenames)` to select files before fetching weights.
`filenames` is the repository's list of relative paths; the result contains
`format`, `index` and `files`. When `index` is non-null and `files` is empty,
fetch that index and call `pg.Model.planHF(filenames, indexJSON)` again.
For safetensors, fetch `config.json` and pass the selected file URLs to
`await pg.Model.fromHFAsync(configBytes, urls, {maxBatch, maxSeqLen})`.
This uploads one tensor at a time instead of allocating the entire checkpoint.
URLs must support HTTP ranges with a CORS-exposed `Content-Range`; use a pinned
revision. Sources may also be `Blob`s or immutable `{size, read(offset, length)}`
readers returning bytes. Pass an `AbortSignal` as `signal` to cancel an import.
If the runtime is disposed during a read, disposal waits for import cleanup and
the import rejects. Abort the read first if you need to cancel pending I/O.
Staging is bounded by the largest tensor, with additional scratch for conversion
or tied-weight checks; it does not remove device-memory limits.
For PyTorch ZIP files, fetch the selected files and pass their bytes to `fromHF`.
Use one pinned repository revision for the listing and all downloads.
The shared C planner prefers `model.safetensors` over `pytorch_model.bin`, with
each format's single file taking precedence over its `.index.json`. It rejects
missing shards and unsafe paths; it never collects arbitrary `.safetensors`
variants. Planning does not validate the weight contents; import does that.

### Vision models

`pg.models.CLIP`, `ViT`, `DINOv2` and `DINOv3` use the same C builders as Python.
Load HF weights with `pg.Model.fromHF`, or a Python-saved bundle with
`pg.Model.load(bytes)`. Configuration-only models require weights before
execution or saving; WebGPU construction uses the `Async` factory variants.

| Model | Inputs | Forward outputs |
| --- | --- | --- |
| CLIP | `pixel_values`, `input_ids` | `image_embeds`, `text_embeds`, `logits_per_image`, `logits_per_text` |
| ViT | `pixel_values` | `last_hidden_state`, `pooler_output` (tanh pooler) |
| DINOv2 / DINOv3 | `pixel_values` | `last_hidden_state`, `pooler_output` (CLS token) |

Use `await model.forwardAsync(inputs)` on WebGPU. Images are preprocessed
`Float32Array` values in NCHW order at the checkpoint's fixed square resolution;
decoding, resizing and normalization are not part of the Model. CLIP tokens are
right-padded `Int32Array` values containing EOS. Its `encode_image`/`encode_text`
entrypoints return normalized embeddings from one modality; both use the same
configured batch size.
Normalization clamps the L2 norm to at least `1e-12`; zero projections return
zero embeddings rather than NaNs.

Supported checkpoint classes: HF `CLIPModel`, `ViTModel`, `Dinov2Model` and
`DINOv3ViTModel`. This is unmasked inference, not classification heads,
DINOv2-with-registers, DINOv3 ConvNeXt, training augmentations or dynamic input
resolutions. DINOv2's optional `input_image_size` config selects a fixed input
resolution and bicubically interpolates checkpoint positions; keep `image_size`
at the checkpoint resolution. DINOv3 includes register tokens and patch-only 2D RoPE;
the full hidden-state output includes prefix tokens. DINOv2 SwiGLU and DINOv3
gated MLP are supported. JSON tags: `clip`, `vit`, `dinov2`, `dinov3_vit`.

### EmbeddingGemma 2

`pg.models.EmbeddingGemma2Text` accepts a resolved HF text config; use the
`EmbeddingGemma2TextAsync` constructor on WebGPU. Import weights through
`pg.Model.fromHF(configBytes, weightFiles, {maxBatch, maxSeqLen})`, where
`weightFiles` is an array of safetensors file bytes, not filenames. Loading is
synchronous, including on WebGPU; execution and readback require async calls.
For the full `embedding_gemma2` checkpoint, set `modalities: ['text']` before encoding the
config for text-only inference. Tower configs can stay intact; omitting
`modalities` includes every configured tower.

`await model.forwardAsync({input_ids, attention_mask})` takes fixed-shape
`Int32Array` values (mask 1 for tokens, 0 for padding). It returns projected
`last_hidden_state` and normalized `sentence_embedding`, both float32. Left and
right padding work. Use the official HF tokenizer separately; Polygrad's
byte-BPE tokenizer does not implement this tokenizer. After truncating an
embedding, L2-normalize it again. Python-saved bundles use the same model graph.

For image inference, select `modalities: ['text', 'image']` and set
`image_num_patches` to the HF processor's patch capacity.
Pass its flattened `pixel_values` (`Float32Array`, shape
`[batch, patches, 3*patch_size*patch_size]`) and `image_position_ids`
(`Int32Array`, shape `[batch, patches, 2]`) to `forwardAsync` as well.
Use one nonempty image per batch item, `(-1,-1)` for padded patch positions,
and matching image-token slots generated by the processor. Mismatches are rejected
before inference, including after Model save/load. Token IDs and patch positions
must be host typed arrays, not Tensors. Additional outputs are padded `image_hidden_states` and
`image_attention_mask`.
These are unnormalized patches with `(x,y)` positions, not the normalized NCHW
images used by the vision models above.

For audio, select `modalities: ['text', 'audio']` and set `audio_seq_len` to the processor's
feature-frame count. Pass `input_features` (`Float32Array`, shape
`[batch, frames, features]`) and a 0/1 `input_features_mask` (`Int32Array`, shape
`[batch, frames]`), with matching audio-token slots in `input_ids`. Mismatches are
rejected before inference. Token IDs and feature masks must be host typed arrays,
not Tensors. Outputs include padded `audio_hidden_states` and
`audio_attention_mask`. Video and clipped vision projections are not supported.
Preprocessing/tokenization stays in the application, using the official HF
processor/tokenizer. This is an embedding model, not a text generator.
Set `output_hidden_states: true` to expose per-layer text/image/audio hidden states.

## Devices And Runtimes

`runtime.caps.limits` reports the active WebGPU device's `maxBufferSize` and
`maxStorageBufferBindingSize` in bytes, or `null` when unavailable. Each read
returns a snapshot. These per-buffer limits do not report available GPU memory;
applications still need their own total allocation budget.

Explicit runtime:

```js
const polygrad = require('polygrad')

const pg = polygrad.create({ core: 'wasm' })
const y = new pg.Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
pg.dispose()
```

Node workers can each create their own CPU/INTERP/CUDA runtime (or Wasm
instance); dispose it before the worker exits, and do not transfer native
handles between workers. Concurrent CUDA worker startup and teardown are
covered by the native CUDA worker check (`test-js-native-cuda`). The Linux
native addon remains loaded until process exit so
worker teardown cannot unload code still needed by compiler thread-local cleanup.

Wasm matmuls use strict no-pack UOp kernels by default for supported fixed FP32
shapes. `create({ kernels: false })` disables selection; generic optimization and
rendering handle all other operations. CPU and WebGPU providers remain opt-in
with `kernels: true`. `POLY_KERNELS=0` disables selection through the environment.
The Wasm striped sum order can change rounding under cancellation; it uses
strict multiply/add, not host-dependent relaxed multiply-add.

The default JavaScript API is sync-first. `polygrad.create(...)` returns a
`PolyRuntime` immediately or throws; tensor construction and graph construction
are synchronous too.

Use explicit async startup when the host cannot or should not instantiate the
WASM core synchronously, for example older browser limits or a fetch/streaming
loader path. The async entry is not a drop-in default `Tensor` import because
startup itself must be awaited:

```js
const { createAsync } = require('polygrad/async')

async function main() {
  const pg = await createAsync({ core: 'wasm' })
  try {
    console.log(new pg.Tensor([1, 2, 3]).mul(2).toArray())
  } finally {
    await pg.dispose()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

Runtime matrix:

| Work | Sync API | Async API |
|---|---|---|
| Create normal Node/browser runtime | `polygrad.create(opts)` | not needed |
| Create through async WASM loader | throws with guidance | `createAsync(opts)` from `polygrad/async` |
| Construct tensors and graph ops | `new Tensor(...)`, `x.mul(2)` | not needed |
| CPU/native/WASM realize/readback | `x.realize()`, `x.toArray()` | `realizeAsync()` / `toArrayAsync()` also work |
| WebGPU realize/readback | throws `PolyAsyncRequired` | `await x.realizeAsync()`, `await x.toArrayAsync()` |

```js
const polygrad = require('polygrad')

const pg = polygrad.create({ core: 'wasm' })
console.log(pg.core, pg.device)
pg.dispose()
```

Runtime selection:

| Environment | `core: "auto"` | `core: "native"` | `core: "wasm"` |
|---|---|---|---|
| Node with native addon | native | native | wasm |
| Node without native addon | wasm | error | wasm |
| Browser | wasm | error | wasm |

Options:

- `core`: `auto`, `native`, or `wasm`.
- `device`: `auto`, `cpu`, `cuda`, `hip`, `x86`, `interp`, `wasm`, or
  `webgpu`, depending on the selected core and local runtime support.
- `webgpuSubmissionPolicy`: `batched-reuse` (default) or `separate-fresh`,
  when the selected device is `webgpu`. The default batches dispatches and reuses small
  readback buffers. `separate-fresh` submits each dispatch separately and
  allocates and destroys staging storage for each readback. Both retain the
  same validation, error handling and asynchronous disposal contract.

```js
const { createAsync } = require('polygrad/async')

createAsync({
  core: 'wasm', device: 'webgpu', webgpuSubmissionPolicy: 'separate-fresh'
}).then(async pg => {
  try { console.log(pg.caps.webgpuSubmissionPolicy) }
  finally { await pg.dispose() }
}).catch(error => {
  console.error(error)
  process.exitCode = 1
})
```

Choose this policy when measurements of your workload and browser favor it.
Earlier Chrome measurements favored separate submissions with fresh staging for
batched MLP readback, but favored batching and reuse for Qwen FFNs. Neither policy
guarantees lower latency across workloads or browsers. The option does not change
shaders or remove browser synchronization waits.

The policy is fixed at construction. Synchronous runtimes share a Wasm module
and must use the same policy. Conflicting policies throw before context creation;
use `createAsync()` for independent runtimes with different policies.

Environment variables:

```bash
POLY_CORE=wasm node app.js
POLY_DEV=cuda node app.js
```

Device selection uses the explicit `device` option, then `POLY_DEV`, then `DEV`,
then the platform default. Target names are case-insensitive. Native choices
include `cpu`, `cuda`, `hip`, `x86`, and `interp`; Wasm choices include `wasm`,
`interp`, and browser `webgpu` when available. Unsupported ordinals/multi-target
specifications reject rather than selecting another device. `POLY_DEVICE` is
no longer read. Browsers select devices through runtime options.

For native CUDA, use NVRTC 12.8 or newer. NVRTC 12.0, 12.2 and 12.5 can miscompile
signed integer add-then-compare expressions near the int32/int64 limits.
Set `LD_LIBRARY_PATH` before starting Node to select the intended NVRTC and
matching `libnvrtc-builtins`; `CUDA_PATH` selects headers only. `POLY_DEBUG=1`
prints the loaded compiler version and path when CUDA initializes. Versions
12.6 and 12.7 are untested; release preflight requires 12.8 or newer.

Wasm copies Node's `process.env` before C initialization. In browsers, provide
compiler settings explicitly; Node Wasm accepts the same map as overrides:

```js
const { createAsync } = require('polygrad/async')

async function main() {
  const pg = await createAsync({
    core: 'wasm', device: 'cpu',
    env: { REDUCEOP_SPLIT_THRESHOLD: '1024' }
  })
  await pg.dispose()
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

`env` is a map of strings using the existing C environment names and meanings;
it does not introduce a different reduction algorithm. Settings affect the
whole Wasm module, not individual contexts. The synchronous bundle shares one
module: configure it on the first `create()`; later maps may only repeat those
explicit keys and values. New or conflicting keys throw, even if a new key
matches an inherited value. The module retains only explicit keys for this check.
Each `createAsync()` initializes a separate module. Changing `process.env`
after a module starts does not update it. In Node, explicit `env` requires
`core: 'wasm'`; native runtimes use the process environment directly. Existing
explicit compiler controls such as `pg.beam` still override their environment
defaults. Unset settings retain their defaults.
Integer settings read by the shared C environment helper diagnose malformed or
out-of-range values and use their defaults; they do not throw. Existing Node
validation for `BEAM`, `NOOPT` and `BEAM_COMPARE` still rejects invalid values.

Call `await pg.dispose()` when an application or long-running script is done with
an explicit runtime. Disposal waits for pending asynchronous work, including
checkpoint reads on CPU; an idle CPU runtime still disposes synchronously.

`tensor.dispose()` rejects new Tensor operations immediately. Use
`await tensor.dispose()` to wait for already-started async calls and cleanup;
repeated disposal waits for the same completion.

Native `model.place('CPU:1')` and `setDeviceMap(...)` accept the same exact CPU
identities. Wasm maps plain `CPU` to `WASM`, but rejects CPU
ordinals; unsupported accelerator ordinals also reject. On WebGPU use
`await model.placeAsync(device)`.

### Runtime Inspection

```js
const polygrad = require('polygrad')

console.log(polygrad.stats())
polygrad.getDefaultRuntime().resetCounters()
console.log(polygrad.canRun({ op: 'add', shape: [1024] }))
```

`stats().coreStats` includes `globalOps`, `globalMem`, `timeSumS`,
`kernelCount`, and live `memUsed`. `resetCounters()` clears execution totals
without clearing live allocation accounting.

`canRun(...)` is conservative. For some compound op/shape queries it throws
when support cannot be proven statically.

## Browser

Browser-only, with an npm-installed package and a browser bundler:

<!-- readme-test: browser -->
```js
import { Tensor } from 'polygrad'

const y = new Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
```

Browser-only WebGPU: create an explicit runtime and use async execution/readback:

<!-- readme-test: browser -->
```js
import { create } from 'polygrad'

const pg = create({ core: 'wasm', device: 'webgpu' })
const y = new pg.Tensor([1, 2, 3]).mul(2)
console.log(await y.toArrayAsync())
await pg.dispose()
```

Bundlers should resolve the bare `polygrad` import to the browser bundle
through the package `browser` export condition. Node `require('polygrad')`
still resolves to the Node entry.

If a bundler or CDN resolver picks the Node entry by mistake, force the browser
entry explicitly (browser-only):

<!-- readme-test: browser -->
```js
import { create } from 'polygrad/browser'
```

For a local checkout or manual browser bundle, see
[building from source](https://github.com/polygrad/polygrad#building-from-source).

Outputs:

- `dist/polygrad.sync.js` for a sync browser global.
- `dist/polygrad.sync.mjs` for sync browser ESM.
- `dist/polygrad.async.js` for an explicit async-startup browser global.
- `dist/polygrad.async.mjs` for explicit async-startup browser ESM.

Browser global:

<!-- readme-test: browser -->
```html
<script src="./dist/polygrad.sync.js"></script>
<script>
  const y = new polygrad.Tensor([1, 2, 3]).mul(2)
  console.log(y.toArray())
  polygrad.disposeDefault()
</script>
```

Local browser ESM with WebGPU:

<!-- readme-test: browser -->
```html
<script type="module">
  import { create } from './dist/polygrad.sync.mjs'

  const pg = create({ core: 'wasm', device: 'webgpu' })
  const y = new pg.Tensor([1, 2, 3]).mul(2)
  console.log(await y.toArrayAsync())
  await pg.dispose()
</script>
```

Explicit async startup bundle:

<!-- readme-test: browser -->
```html
<script type="module">
  import { createAsync } from './dist/polygrad.async.mjs'

  const pg = await createAsync({ core: 'wasm' })
  const y = new pg.Tensor([1, 2, 3]).mul(2)
  console.log(y.toArray())
  pg.dispose()
</script>
```

## JIT And Compile

`pg.function(fn, {allowImplicit, precompile, precompileBackward})` wraps a
synchronous Tensor computation in the same C `FUNCTION` graph as Python's
`@function`. It accepts nested Tensor/UOp arguments and returns a Tensor or a
nonempty Tensor array; method calls include the receiver's Tensor state. Inputs
are captured before the body runs. Closure buffers require `allowImplicit: true`.
All options default to false. Custom `gradFxn` callbacks are not implemented,
matching the Python wrapper. Build graphs in the body; realize/read back after
the call (use async realization on WebGPU).

Tensor integer helpers include `bitwiseAnd`, `bitwiseOr`, `bitwiseXor`, `lshift`,
`rshift`, `logicalNot` and `threefry`. `Tensor.kaimingUniform(shape, {a: 0.01})`
matches the pinned initializer. `sub(other, reverse)` and `mod(other, reverse)`
support reversed operands. Division keeps its existing second argument:
`div(other, roundingMode = null, reverse = false)`.

`jit(fn)` follows tinygrad raw Tensor JIT behavior: first call runs normally,
second call captures realized schedules, later calls replay.
Runtime-bound JIT functions may take no Tensor arguments and update retained
state. Realize writes inside the function when it returns no Tensors. The same
contract applies to `jitAsync` and to `compile(update, [])` / `compileAsync`.

```js
const { Tensor, jit, compile } = require('polygrad')

const f = jit((x) => x.add(1).realize())

f(new Tensor([1, 2, 3]))  // normal run
f(new Tensor([4, 5, 6]))  // capture
console.log(f(new Tensor([7, 8, 9])).toArray())  // replay
```

`compile(fn, sampleInputs)` warms and captures immediately:

```js
const { Tensor, compile } = require('polygrad')

const compiled = compile(
  (x) => x.add(1).realize(),
  [new Tensor([1, 2, 3])]
)

const out = compiled.run([new Tensor([7, 8, 9])])
console.log(out.toArray())
console.log(compiled.stats())
compiled.dispose()
```

In the browser, with `polygrad` loaded, use `jitAsync` or `compileAsync` for
WebGPU and await disposal:

<!-- readme-test: browser -->
```js
const pg = polygrad.create({ core: 'wasm', device: 'webgpu' })
const cache = new pg.Tensor([0, 0, 0])
await cache.realizeAsync()
const f = pg.jitAsync(async x => {
  await cache.assign(cache.add(x)).realizeAsync()
  return cache.mul(2) // Lazy outputs are realized by the JIT.
})
await f(new pg.Tensor([1, 2, 3]))
await f.dispose()
await cache.dispose()
await pg.dispose()
```

Async capture requires an idle Runtime: await earlier work, including pending
readbacks and disposal, before starting it.
During the synchronous part of a capture callback, reading Tensor data from
any runtime is rejected, including starting an async read. After an `await`,
independent runtimes can make progress. Keep values from their host reads out
of the captured computation: replay cannot observe a later change to a JS scalar.
Pass changing values as Tensor inputs on the capturing runtime.
During capture, start intermediate realizations before the callback's first
`await`, or build lazily and return the Tensors. Realization after yielding is
rejected. Other execution, readback and Model calls on that Runtime must wait
for the JIT call to finish; independent runtimes remain usable. Overlapping
calls to the same JIT are rejected. `dispose()` and `reset()` wait for an
admitted call without discarding its result. Repeated disposal returns the
same completion.

### Reusing Input Buffers

```js
const { Tensor, compile } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3])).realize()
const f = compile((x) => x.square().sum().realize(), [x])

console.log(f.run([x]).item())
x.copyFrom(new Float32Array([4, 5, 6]))
console.log(f.run([x]).item())
f.dispose()
```

## Custom Kernels

`Tensor.customKernel(...)` mirrors tinygrad's alpha custom-kernel shape. The
kernel function receives placeholder UOps and returns a `SINK` body. Polygrad
wraps the body in `CALL`, returns `AFTER(...)` tensors, and keeps execution in
the normal schedule and runtime caches.

```js
const { Tensor, uop } = require('polygrad')

function addKernel(out, a, b) {
  out = out.flatten(); a = a.flatten(); b = b.flatten()
  const i = uop.range(out.numel(), 0)
  return out.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
    new uop.KernelInfo('custom_add_4')
  )
}

const out = Tensor.empty([4], { dtype: 'float32' })
const y = out.customKernel(
  new Tensor([1, 2, 3, 4], { dtype: 'float32' }),
  new Tensor([10, 20, 30, 40], { dtype: 'float32' }),
  addKernel
)[0]
console.log(y.toArray()) // [11, 22, 33, 44]
```

`KernelInfo` is required to mark the executable kernel boundary. Without it,
the body can leave the output unchanged, as in pinned tinygrad. Match each
stored value's dtype to its destination, using an explicit UOp `cast` when
needed. Current C and Wasm renderers reject mismatched vector stores with
`vector STORE dtype mismatch; cast the value to the destination dtype`.
Scalar C stores can convert numerically, but that is not a portable kernel
contract. INTERP follows Tinygrad's Python memoryview conversion rules. Cast
explicitly on every backend.

An empty option list (`opts_to_apply: []`) disables automatic scheduling choices while
keeping compiler simplification enabled. Bound scalar arguments can supply loop
limits through `UOp.range`; buffer arguments keep their own storage slots.

Known alpha limitation: folding a value such as `x.mul(0)` or `x.mod(1)` can
discard writes reachable only through that value's `AFTER` dependencies. Keep
required writes in the returned kernel body, for example
`resultStore.sink(write, new uop.KernelInfo())`. This preserves the write when the
value disappears. Sibling `SINK` dependencies do not specify ordering; keep
`AFTER` dependencies on reads that must follow a write. Tinygrad's attempted
general fix was [removed upstream](https://github.com/tinygrad/tinygrad/pull/19321).

## Package Integration

JavaScript package pattern:

<!-- readme-test: package -->
```js
const polygrad = require('polygrad')

const pg = polygrad.create({ core: 'wasm' })
const model = SomePackage.create({ polygrad: pg })

const x = new pg.Tensor([[1, 2, 3, 4]], { dtype: 'float32' })
const y = model.predict(x)
console.log(y.toArray())

model.dispose()
y.dispose()
x.dispose()
pg.dispose()
```

Inside `SomePackage`, use the supplied runtime to allocate tensors, compile
kernels, and dispose package-owned compiled callables. Do not call
`polygrad.create()` internally unless the package explicitly needs isolation:

<!-- readme-test: package -->
```js
function create({ polygrad: pg }) {
  const w = pg.Tensor.randn([4, 2]).realize()
  const sample = pg.Tensor.empty([1, 4])
  const predict = pg.compile((x) => x.dot(w).realize(), [sample])
  sample.dispose()

  return {
    predict: (x) => predict.run([x]),
    dispose: () => { predict.dispose(); w.dispose() }
  }
}
```

## API Overview

| Area | Main APIs |
|---|---|
| Runtime | `create`, `createAsync`, `disposeDefault`, `stats`, `canRun` |
| Models | `Model`, `fromCallable`, `fromTensors`, `fit`, `forward`, `save`, `load`, `summary`, `dispose`; `models` factories |
| Tensor creation | `new Tensor(data)`, `zeros`, `ones`, `full`, `rand`, `randn`, `eye`, `arange`, `empty` |
| Tensor math | `add`, `sub`, `mul`, `div`, `exp`, `log`, `sqrt`, `relu`, `gelu`, `silu`, `softmax` |
| Reductions | `sum`, `mean`, `max`, `argmax`, `sort`, `argsort`, `topk`, `var`, `std` |
| Sampling | `logits.sampleLogits({temperature: 1, topK: 0, keepdim: false})` returns int32 last-axis indices; finite logits, captured runtime RNG, all top-k threshold ties remain eligible (`0` keeps all). |
| Movement/indexing | `reshape`, `expand`, `permute`, `shrink`, `flip`, `pad`, `cat`, `stack`, `gather`, `takeAlongAxis`, `scatter`, `scatterReduce` |
| Linalg | `dot`, `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `pinv`, `newtonSchulz`, `triangularSolve`, `solveTriangular`, `cholesky`, `choleskySolve`, `solve`, `lstsq`, `lu`, `inv`, `det`, `slogdet`, `matrixRank`, `cond`, `norm`, `vectorNorm`, `matrixNorm` |
| Data/readback | `realize`, `realizeAsync`, `toArray`, `toArrayAsync`, `toTypedArray`, `toTypedArrayAsync`, `toTypedArrays`, `toTypedArraysAsync`, `copyFrom`, `updateFrom` |
| Compilation | `jit`, `jitAsync`, `compile`, `compileAsync`, `Tensor.customKernel` |
| Neural nets | `nn.Linear`, `nn.SGD`, `nn.Adam`, `nn.AdamW`, `nn.getParameters`, `nn.getStateDict` |
| Delta attention | `nn.gatedDeltaRule(q, k, v, logDecay, beta, state)` returns `[output, finalState]`; causal chunked prefill, concrete shapes, float32 accumulation/state, no input-state mutation. |

## Matrix decompositions

For matrices with large or tiny entries, use
`const [q, r] = x.qr({mode: 'reduced', stable: true})`. QR scales each
column before factorization and restores its scale in R. This option also
works with `'complete'` and `'r'`. Working precision is at least float32.
Floating outputs retain the input dtype. Use float32 inputs for values
below the normal float16 range on backends that emulate float16.
By default QR uses the unscaled Tinygrad graph.

`const [u, s, vh] = x.svd(false)` returns reduced factors. The last two
axes are matrix dimensions, and `u.mul(s.unsqueeze(-2)).matmul(vh)`
reconstructs each input. The default `x.svd()` returns full bases.
Use small fixed shapes. Eager execution and Models reuse compiled
Householder and Jacobi steps, with a separate call for each iteration.

Use distinct, well-separated singular values when differentiating individual
singular vectors. At a repeated positive singular value the vectors can
rotate together. The polar factor `u.matmul(vh)` of a nonsingular matrix
still has a unique first derivative. Use `svdvals` when you only need
singular values to skip basis completion and its gradient calculations.

`x.newtonSchulz(5, [2, -1.5, 0.5])` divides each matrix by its Frobenius
norm plus `eps` (default `1e-7`) and applies an odd polynomial five times.
Coefficients are ordered by increasing odd degree. The alias
`x.newton_schulz` takes the same arguments.

## C-authored graphs

`tensor.qr('r')` also accepts bounded row counts when every allowed row count
is at least the fixed column count. It returns a fixed square R. Leading batch
dimensions must be fixed; dynamic Q and variable columns are unsupported.
The author SDK exposes `poly_tensor_qr_ex`; R-only authors may pass `NULL` for Q.

`pg.loadExtension(source)` attaches a C author to the current
runtime: pass a generated Node addon in native mode, or Wasm bytes/a compiled
`WebAssembly.Module` in Wasm mode. The author calls existing `poly_tensor_*`
functions. Polygrad owns symbol resolution, array copying and Tensor adoption.
No second Polygrad core or execution path is involved.

From the checkout root, run `make build/extension/native.node` to build the
supplied Gaussian-density author. Its mode `0` returns a log density and gradient:

<!-- readme-test: extension -->
```js
const polygrad = require('polygrad')
const path = require('node:path')

;(async () => {
  const pg = await polygrad.create({core: 'native', device: 'cpu', logical: 'always'})
  try {
    const x = new pg.Tensor(new Float32Array([1, 2, 3]))
    const author = await pg.loadExtension(require(path.resolve('build/extension/native.node')))
    try {
      const [logp, gradient] = author.build([x, x, x], [0])
      author.dispose() // Returned Tensors remain valid.
      try {
        if (logp.item() !== -7 || String(gradient.toArray()) !== '-1,-2,-3')
          throw new Error('Unexpected density or gradient')
      } finally { logp.dispose(); gradient.dispose() }
    } finally { author.dispose(); x.dispose() }
  } finally { await pg.dispose() }
})().catch(error => { console.error(error); process.exitCode = 1 })
```

The npm package includes `sdk/`, with public headers, generator and native
adapter. Authoring requires Python, Clang and a C compiler (Emscripten for Wasm);
ordinary package installation does not require these SDK tools. No checkout is
needed. For example, generate a one-input, one-output author adapter with:

```bash
SDK="$(node -p "require('path').join(require('path').dirname(require.resolve('polygrad/package.json')), 'sdk')")"
python "$SDK/extension_bindings.py" --source author.c --entry build_graph --inputs 1 --outputs 1 --output build/author
```

Compile `author.c` and `build/author/extension.c` with `-O2 -I"$SDK/include"`.
Native Node builds also need Node headers and `-DPOLY_EXTENSION_NAPI`.
For Wasm, export `poly_extension_build`, `poly_extension_manifest`,
`poly_extension_abi`, `malloc` and `free`; leave the `poly_*` imports unresolved
for the runtime to bind. New authors use an independent construction ABI plus
required-import checks; legacy authors retain exact core-ABI matching.
Signatures and Wasm copying
metadata are generated from the public headers plus reviewed pointer annotations;
unsupported imports and ABI mismatches reject. Construction requires an idle
runtime. The author borrows inputs, returns owned references and cleans up its
intermediates/capture scopes on failure. Wasm handles belong to Polygrad's memory:
never dereference them or free them with the author's allocator.

These are trusted extensions, not a security sandbox. Loading does not make
arbitrary C code safe, and not every public C signature is supported. Native
integration is tested on Linux; Chrome Wasm/WebGPU are tested. Build ordinary
Models with `pg.Model.fromTensors` for execution, training and save/load.

Stateful authors add `--methods methods.json`; the method declarations determine
imports and signatures, while JSON specifies pointer ownership. The example
in the installed `sdk/examples/` directory covers objects, strings and Tensors.
Compile generated `methods.c` instead of the original source, with `extension.c`.
Wasm also exports `poly_extension_invoke` and `poly_extension_release`.
Call `author.methods.<name>(...)`; context arguments are supplied automatically.
Consumer objects expose `dispose()`, never raw handles. Borrowed strings last
for the call and returned strings are copied. Authors retain saved Tensor roots
and clean up partial failures.
Method manifests require construction contract 2; stateless authors retain 1.
Await disposal on WebGPU: objects close in reverse creation order, and runtime
disposal closes extensions before Models/Tensors. GC cleanup uses the same
deferred queue but is not a substitute for explicit disposal.

Numeric pointers support borrowed typed spans. For
`int copy(const float *source, float *destination, int count)`, annotate `source`
with `{"span": {"length": "count", "direction": "in"}}` and `destination` with
the same length and direction `"out"`; use `"inout"` for mutable inputs. Pass
matching typed arrays and an element count. Supported C types are `float`,
`double` and fixed-width signed/unsigned 8/16/32/64-bit integers. Int64/uint64
use BigInt typed arrays without conversion through JavaScript numbers.

Buffers must be attached, fixed ArrayBuffers; shared/resizable buffers and
runtime heap views are unsupported. Writable spans cannot overlap any other
span, and each span is limited to 2,147,483,647 bytes. Native calls borrow array
storage; Wasm copies through the author's heap and refreshes views after growth.
Pointers last only for the synchronous call. Mutations made before an author
error remain visible in both transports. The caller retains array ownership.

Extension construction and method calls may run on the initial synchronous stack
of an async JIT callback. During capture, calls after `await` remain rejected.

A `PolyModel *` argument annotated `{"model": "borrowed"}` accepts a live Model
from this runtime for one synchronous invocation. The author must not retain or
free it. Native authors can use the public Model call/read and signature queries
through the resolver, without frontend callbacks in their evaluation loop.
Native-only pointer/record imports reject on Wasm before instantiation. Browser
execution still uses its asynchronous frontend contract. Public record layouts
and ownership are part of the extension ABI; callers serialize the context.

## Troubleshooting

Live integer division or remainder by zero, and signed minimum divided by
`-1`, throw at execution/readback (or reject the async operation). Failed
output storage and its aliases cannot be reused, including affected Model/JIT
output state. Recreate that state after failure. Untouched inputs and fresh
expressions can still use the same runtime. Writes are not rolled back, and
fully discarded lazy expressions need not throw. Inactive padding remains
guarded separately.

- **`unknown type name '__fp16'`:** float16 CPU kernels require Clang.
  Install it and select `CC=clang`; check that `CC` is not forcing GCC.
- **`args mismatch in jit`:** the call must match the traced input shapes,
  dtypes and devices. An `int32` input cannot replace a `float32` sample.
- **Model format mismatch:** upgrade the reader to the version that saved the
  model or a newer release.
  See [bundle compatibility](https://github.com/polygrad/polygrad#export-products);
  do not edit artifact version fields to bypass validation.
- **"No leaf tensors require grad":** check input dtypes first. Integer-valued
  JavaScript arrays infer `int32`, including `[1.0, 2.0]`. For gradients, use
  `new Tensor([1, 2], { dtype: 'float32' })` or a `Float32Array`, and keep the
  floating-point input Tensors alive until `backward()`.
- **CPU compilation cannot find a compiler:** install clang (recommended) or GCC,
  or use `DEV=X86`
  with the native addon on a supported x86 machine, or `DEV=INTERP`.
- **Native installation fell back to Wasm:** inspect `pg.core`. Install the
  native build prerequisites and rebuild if native execution is needed;
  `create({ core: 'native' })` reports failure instead of falling back.
- **`PolyAsyncRequired`:** WebGPU execution/readback must use the async methods,
  such as `await tensor.toArrayAsync()` and `await model.forwardAsync(inputs)`.
- **"TRAINING must be enabled":** enable `Tensor.training` around optimizer
  steps and restore it in `finally`, as in [Training](#training).
- **Memory grows across many different graphs:** at an idle boundary, use
  `pg.clearScheduleCache()` and `pg.collect()`. Live owners still retain their
  resources; later execution rebuilds cleared schedules. Do not clear per step.

For contributor checks, see [tests](https://github.com/polygrad/polygrad#tests).

## License

MIT
