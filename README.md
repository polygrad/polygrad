# Polygrad

Polygrad is a tensor library with automatic differentiation and a
just-in-time (JIT) compiler. You can train a model in Python, save it to a
file and run it in Node.js or a browser. Both language bindings use the same
C11 port of tinygrad's compiler. Native applications can call the C API directly.

The [Python guide](py/README.md) covers NumPy, training and deployment.
The [JavaScript guide](js/README.md) covers typed arrays, Node, browsers
and WebGPU. Both walk through the same training example.

## Contents

- **Get started** · [Install](#install) · [Calculate with tensors](#quickstart-tensors) · [Train in Python and predict in JavaScript](#quickstart-models)
- **Understand execution** · [From expressions to kernels](#from-expressions-to-kernels) · [Devices](#devices-and-runtimes) · [Limits](#current-limits)
- **Deploy a model** · [Export options](#export-products) · [Placement](#logical-graphs-and-placement) · [Runtime ownership](#runtime-ownership) · [C](#embedding-the-c-core) · [CLI](#native-command-line)
- **Find an API** · [Reference](#reference) · [Supported models](#supported-models) · [JSON configuration](#configuration-driven-models) · [ONNX](#onnx-import) · [Linear algebra](#linear-algebra)
- **Configure and debug** · [Settings](#settings) · [Diagnostics](#diagnostics) · [Tinygrad compatibility](#tinygrad-relationship) · [Versioning](#versioning)
- **Develop Polygrad** · [Build](#building-from-source) · [Tests](#tests) · [Release checks](#release-acceptance) · [Benchmarks](#performance)

## Install

Choose the package for your application. Python requires Linux and
Python 3.9 or newer. Node.js requires version 18 or newer.

```bash
pip install polygrad
```

```bash
npm install polygrad
```

The npm release includes a native addon for Linux x64 with glibc 2.28
or newer. On other systems the installer tries a source build. Use
`npm install --foreground-scripts polygrad` to see build progress or
`POLYGRAD_SKIP_NATIVE=1 npm install polygrad` for Wasm only.

The native CPU backend compiles kernels at runtime with Clang or GCC.
Native float16 kernels need Clang with `__fp16` support. With GCC on
x86, set `EMULATED_DTYPES=half` before starting Python to emulate float16.
JavaScript can also use WebAssembly (Wasm)
without a local compiler. See the [Python](py/README.md#install) and
[JavaScript](js/README.md#install) installation guides for platform
requirements.

## Quickstart: Tensors

A Tensor is an array with a shape, a data type and a device. Suppose
we have three samples, each with four features. We want five class
probabilities for each sample.

### Python

```python
from polygrad import Tensor

x = Tensor.rand(3, 4)
w = Tensor.rand(4, 5)
y = (x @ w).softmax(-1)

print(y.numpy())
```

### Node.js

```js
const { Tensor } = require('polygrad')

const x = Tensor.rand(3, 4)
const w = Tensor.rand(4, 5)
const y = x.dot(w).softmax(-1)

console.log(y.toArray())
```

The four features match the four rows of the weight matrix `w`. Each of
its five columns gives one score per sample. The product has shape
`(3, 5)`. The last axis, `-1`, runs across the five scores. Applying
`softmax` along that axis makes each row sum to approximately one.

Python prints three rows. Node prints the same layout as a flat array
of 15 values. The numbers depend on the random inputs.

### Browser

With the npm package and a browser bundler, try a calculation where
the answer is easy to check.

<!-- readme-test: browser -->
```js
import { Tensor } from 'polygrad'

const y = new Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
```

You should see `[3, 5, 7]`. This runs on the CPU through Wasm. The
model example below runs on WebGPU.

## Quickstart: Models

To learn the weights from data, start with a single input and output.
The five pairs below lie on `y = 3x + 2`. Give the model a slope `a` and
intercept `b` initialized to zero. The loss is the mean squared distance
between predictions and targets.

### Fit the line and save it

<!-- readme-test: fit-line -->
```python
from polygrad import Model, Tensor

class Linear:
    def __init__(self):
        self.a = Tensor([0.0])
        self.b = Tensor([0.0])
    def __call__(self, x):
        return {"prediction": self.a * x + self.b}

model = Model(
    Linear(), inputs={"x": Tensor.empty(5)}, targets={"y": Tensor.empty(5)},
    loss=lambda outputs, y: (outputs["prediction"] - y).square().mean(),
)
try:
    model.fit({"x": [-2, -1, 0, 1, 2], "y": [-4, -1, 2, 5, 8]},
              epochs=100, optimizer="sgd", lr=0.1)
    print(model.forward(x=[3., 4., 5., 6., 7.])["prediction"])
    model.save("linear.pgb", include_optimizer=False)
finally:
    model.dispose()
```

Expect approximately `[11, 14, 17, 20, 23]`. These five inputs are
outside the training set. The [Python training guide](py/README.md#training)
works through the first gradient and parameter update.

| Name | What the model does with it |
| --- | --- |
| `x` | Accepts five float32 values on each call, as declared by `Tensor.empty(5)` |
| `y` | Compares the predictions with these targets during training |
| `a`, `b` | Copies the initial values at capture and updates its own parameters during fitting |
| `prediction` | Returns the output under this name in both languages |

### Predict in Node

Run this from the directory containing `linear.pgb`.

<!-- readme-test: load-line -->
```javascript
const { Model } = require('polygrad')
const model = Model.load('linear.pgb')
try {
  const { prediction } = model.forward({x: new Float32Array([3, 4, 5, 6, 7])})
  console.log([...prediction]) // approximately [11, 14, 17, 20, 23]
} finally {
  model.dispose()
}
```

### Predict in a browser

Serve `linear.pgb` beside your page over HTTPS or localhost. This example
uses the browser build of the npm package and a bundler. Select
`device: 'cpu'` to run on Wasm without a GPU.

<!-- readme-test: browser-model -->
```js
import { createAsync } from 'polygrad/async'

const pg = await createAsync({ core: 'wasm', device: 'webgpu' })
try {
  const response = await fetch('./linear.pgb')
  if (!response.ok) throw new Error(`Model download failed: ${response.status}`)
  const model = pg.Model.load(new Uint8Array(await response.arrayBuffer()))
  const { prediction } = await model.forwardAsync({x: new Float32Array([3, 4, 5, 6, 7])})
  console.log([...prediction]) // approximately [11, 14, 17, 20, 23]
} finally {
  await pg.dispose()
}
```

The bundle contains a portable description of the calculation and its
learned values. Each runtime compiles the work for its device. Both
JavaScript examples can run without the original Python class. Omitting
the optimizer state saves space when you only need predictions.

For a nonlinear example, run `python py/examples/train_relu.py` from the
repository root, then `node js/examples/predict_relu.js`. The first script
trains a two-unit ReLU network on absolute values, exports `relu.pgb`, and
writes nine held-out inputs and predictions to `relu.json`. The second loads
the bundle, runs those inputs, and checks the predictions against Python
with an absolute tolerance of 0.00001. Set `POLY_CORE=wasm` to test Wasm.

## From expressions to kernels

In the first example, `x @ w` and `softmax` describe a calculation.
In the second, the Model records how to compute `prediction` from `x`
and keeps the fitted values of `a` and `b`. Saving those names, operations
and values together lets JavaScript run the calculation without the
Python class.

### When does the work run?

1. **Build the expression.** Each Tensor operation adds nodes called UOps
   to a graph. The graph records operations, inputs, shapes and types for
   the chosen device.
2. **Ask for a value.** A call such as `numpy()` or `toArray()` requests
   the pending result. The scheduler groups the work into kernels and
   the compiler produces code for the backend. A kernel can combine
   several operations from the expression.
3. **Run and read.** The runtime executes the work. A host read returns
   the values to Python or JavaScript. If the next operation will use the
   result on the same device, `realize()` lets you compute it there without
   requesting a host copy.

### Which parts can I reuse?

| Goal | Use | Example |
| --- | --- | --- |
| Calculate a result or differentiate a loss | Tensor operations and `backward()` | [Python](py/README.md#training) · [JavaScript](js/README.md#training) |
| Repeat a calculation with matching input shapes and types | JIT capture and replay | [Python](py/README.md#jit-and-compile) · [JavaScript](js/README.md#jit-and-compile) |
| Save parameters and call a named computation from another language | A Model bundle | [Export options](#export-products) |

The JIT runs the first call normally, captures the second and replays
subsequent calls. Replay can overwrite the Tensor returned by capture.
Copy values you need to keep before the next call.

## Devices and runtimes

A **runtime** owns the buffers and compiled code that Tensors use.
A **device** determines where the calculation runs. The first examples
use a default runtime. Create one explicitly when you need to isolate
workloads or choose how an application runs in the browser.

```text
Python Tensor API       JavaScript Tensor API       C / native package
       |                        |                         |
       +------------------------+-------------------------+
                                |
                       Polygrad C11 runtime
                                |
       +----------------+-------+-------+----------------+
       |                |               |                |
    CPU/x86          CUDA/HIP          WASM            WebGPU
```

| Situation | Use |
|---|---|
| Python research or scripts | `polygrad` from PyPI |
| Node.js product code | `polygrad` from npm with the default `Tensor` API or `polygrad.create()` |
| Browser CPU/WASM | `polygrad` with `core: "wasm"` |
| Browser GPU | `core: "wasm", device: "webgpu"`. Use `await` when executing work or reading back results. |
| Native embedding | C ABI and `libpolygrad` |
| Package integration | create one runtime and pass it into the package |

Choose a device when creating a Tensor or runtime. Native applications can
also set `POLY_DEV` or `DEV`. Create related Tensors, layers and Models
through the same runtime.
See [Python runtimes](py/README.md#devices-and-runtimes),
[JS runtimes](js/README.md#devices-and-runtimes), and the
[shared settings](#settings) and [ownership reference](#runtime-ownership).

## Current limits

- Python packages target Linux. Polygrad follows tinygrad 0.15.0 for
  shared APIs. Some operations and devices differ. Multi-GPU execution
  and distributed training are unsupported.
- HIP support is unverified for this release. If you use HIP, compare
  results with the CPU on a small input first.
- Use one Python runtime per thread or serialize all access, including
  cleanup. Concurrent calls on one runtime can crash the process.
- After an execution failure, writes may already have happened. Check
  the [diagnostic](#diagnostics) before retrying.
- Large sums can round differently across devices. If a static float32
  sum cannot split evenly, the default scheduler pads the last group with
  zeros from 32,768 terms for a single result and 16,777,216 terms per
  result for multiple outputs. It uses float64 for partial sums where
  supported. WebGPU uses shorter groups and separates large and small
  magnitudes into two float32 lanes. Cancellation can still lose precision.
  A row or column mean below the multi-output threshold can also drift.
  Averaging 1,000,003 copies of 0.1 per row can give about 0.10096.
- Linear algebra uses portable Tensor operations. Start with small
  matrices and check the [numerical limits](#linear-algebra).

See [compatibility](#tinygrad-relationship) for backend and API gaps, and the
[Python](py/README.md#troubleshooting) or [JS](js/README.md#troubleshooting)
troubleshooting sections for installation and runtime errors.

## Export products

Use a **bundle** when the receiver needs everything in one file. This is
how `linear.pgb` carries the fitted line from Python to JavaScript. The
receiver can choose a different device when loading the bundle. Transient
state, such as a language model's conversation cache, starts empty.

If you update the weights more often than the model architecture, you
can ship the two separately. Choose a portable graph when the destination
device may change, or a compiled program for a known target.

| What to send | Python / JavaScript | What the receiver needs |
| --- | --- | --- |
| Portable bundle with weights | `save()` in both languages | A compatible version of Polygrad to call `Model.load()` |
| Portable model graph | `export_ir()` / `exportIR()` | A placement policy for the target and any required weights |
| Compiled program | `export_program()` / `exportProgram()` | A compatible Polygrad binary interface, backend and device, plus any required weights |
| Named state in safetensors format | `export_weights()` / `exportWeights()` | A matching graph or program |

### Reuse a compiled program

The examples start from `linear.pgb` in the current directory. Each
exports a program and its weights, closes the original Model and calls
the program with the same five inputs. Check for values near
`[11, 14, 17, 20, 23]`.

**Python**

<!-- readme-test: export -->
```python
from polygrad import Model

inputs = {"x": [3., 4., 5., 6., 7.]}
model = Model.load("linear.pgb")
try:
    program = model.export_program()
    weights = model.export_weights()
finally:
    model.dispose()

fast = Model.from_program(program, weights)
try:
    print(fast.call("forward", inputs)["prediction"])
finally:
    fast.dispose()
```

**Node.js**

<!-- readme-test: export -->
```js
const { Model } = require('polygrad')

const inputs = { x: new Float32Array([3, 4, 5, 6, 7]) }
const model = Model.load('linear.pgb')
let program, weights
try {
  program = model.exportProgram()
  weights = model.exportWeights()
} finally {
  model.dispose()
}

const fast = Model.fromProgram(program, weights)
try {
  console.log([...fast.call('forward', inputs).prediction])
} finally {
  fast.dispose()
}
```

On WebGPU use `await model.exportProgramAsync()` and
`await Model.fromProgramAsync(program, weights)`. A Model loaded from a
compiled program can run its entrypoints directly. It has no portable
graph for training, differentiation, placement or graph export. Keep the
original bundle if you plan to change devices or resume training.

## Logical graphs and placement

Loading the same file on a CPU and a GPU requires two different execution
plans. The portable **logical graph** describes the calculation. Placement
assigns operations and buffers to a device to produce the **physical
graph** used for execution.

In an ordinary Tensor program, Polygrad builds the physical graph as
you write the expression. It schedules pending work when you request
the result. This path does not require a separate placement step.

An unevaluated expression can observe later writes to its inputs. To log
the loss that produced the gradients, call `loss.backward()` and then
`loss.realize(*opt.schedule_step())`. This applies one optimizer step.
For an example that also scores the updated weights, see
[when to read the loss](py/README.md#when-to-read-the-loss).
Realize a clone before changing its source if you need a snapshot.

Two expressions such as `a = x * 2` and `b = x * 2` can share the
calculation. After `a.realize(b)`, writing to `a` leaves `b` unchanged.
A reshape of `a` shares its storage, including when you create the reshape
before materializing `a`. Replacing a whole expression before it has
storage leaves previously built expressions on the old value.

When two weights start from the same calculation, register them before
building the loss. For example, after `a, b = base * .5, base * .5`, pass
both to an optimizer or call `is_param_()` on each. Then `(a + 3*b).sum()`
gives gradients 1 and 3. Once the loss uses a shared graph node, registering
the weights cannot separate those contributions. Register them before
building a Model too. With the full logical graph retained, a reshape
can otherwise leave the two named weights ambiguous even after
`realize()`. To tie weights, reuse the same Tensor.

To differentiate through an in-place write, call
`backward()` before reading the written tensor or the loss. Reading first
can silently drop the dependency and produce a missing or zero gradient.
For example, after `b.assign(batch)`, a read can leave `batch.grad` unset
even when the weight gradients are correct. Use `b.assign(batch.detach())`
if the batch is data that needs no gradient.

Avoid calling `p.assign(p - lr * p.grad).realize()` in a loop over parameters.
Later gradients can read weights that the loop already changed. Use
`optimizer.step()` or realize all gradients together with
`Tensor.realize(*(p.grad for p in params))` before the first manual update.

If two gradients read each other's parameters, as in `(a * b).sum()`,
the optimizer can report a cycle in the assignment graph. After backward,
call `Tensor.realize(a.grad, b.grad)` before the first update attempt.
A rejected step cancels pending updates across the group. You can retry
after fixing a validation or scheduling error. If execution fails after
writes begin, restore parameters and optimizer state from a checkpoint.
Cancellation cannot undo writes already sent to a device.

For logging, save `saved = w.grad.numpy().copy()` before `optimizer.step()`.
Reading `w.grad` again after the step can recompute it using the updated
weights, even if you read it earlier. To keep the gradient on the device,
call `w.grad.realize()` before the step.

```text
Tensor operations ─┐
                   ├── physical graph ── schedule (LINEAR) ── execution
Model + placement ─┘
```

The schedule lists the calls needed for the result. A compiled call can
include a program, generated source and a device binary. Keeping a logical
graph for later export does not change how an ordinary Tensor executes.

### How long does the portable graph live?

Suppose you compute `y = 3*x + 2` and inspect the result before turning
it into a Model. By default, once `y` has a value on the device, Polygrad
can forget the steps that produced it. The numbers are still available,
but they no longer tell Polygrad how to compute `y` for a new `x`.

| Logical policy | `POLY_LOGICAL` | What a Tensor keeps | Typical use |
| --- | --- | --- | --- |
| `until_realize` (default) | `2` | The computation until materialization, then a device-independent description of the buffer and views | Repeated training or assignment |
| `always` | `1` | The full computation, including earlier updates | Capture for later export or placement |
| `never` | `0` | Only the physical graph | Work that requires no portable export |

Set `logical: 'always'` before building the expression if you need to
capture it after `realize()`. This Node example computes the result for
`[1, 2]`, then captures the calculation and runs it on `[3, 4]`.

<!-- readme-test: capture-line -->
```js
const polygrad = require('polygrad')

async function main() {
  const pg = polygrad.create({ core: 'wasm', logical: 'always' })
  try {
    const x = new pg.Tensor(new Float32Array([1, 2]))
    const y = x.mul(3).add(2).realize()
    console.log(y.tolist())  // [5, 8]

    const model = await pg.Model.fromTensors({ inputs: { x }, outputs: { prediction: y } })
    const result = model.forward({ x: new Float32Array([3, 4]) })
    console.log([...result.prediction])  // [11, 14]
  } finally {
    await pg.dispose()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

`Model.fromTensors` returns a promise even on CPU. Once it resolves,
the Model owns its captured graph and you can dispose the original Tensors.

Limit `always` to the part of the program you intend to capture. Keeping
every update in a loop grows the graph and the cost of differentiation.
If an operand lacks a logical graph, a new expression using it also lacks
one. Changing the setting later cannot recover that expression.

| Scope | Python | JavaScript |
| --- | --- | --- |
| One runtime | `polygrad.create(logical="always")` or `Runtime(logical="always")` | `polygrad.create({ logical: 'always' })` |
| A block of work | `with rt.logical("always"):` or `with Context(LOGICAL="always"):` | `rt.withLogical('always', fn)` with a synchronous callback |
| One Tensor | `Tensor(data, logical="always")` | `new Tensor(data, { logical: 'always' })` |
| An existing result before realization | `y.preserve_logical()` | `y.preserveLogical()` |

### Train with a child model

A parent can capture a child that computes outputs without mutating state.
The parent copies child state used by its outputs, loss or state updates.
Discarding a child result also drops state used only by that result.
Explicitly named parent state still belongs to the checkpoint. During
training, child weights stay frozen while gradients flow through the
child's inputs to the parent's trainable parameters.

For a prediction-only export, return only the prediction from the parent
callable. If it returns both `fit` and `serve`, the checkpoint keeps state
for both, even when the only entrypoint exposes just `serve`.

**Review existing exports before sharing them.** In versions 0.7.2, 0.8.0
and 0.8.1, a parent built by calling another Model could save unused
child state, including training observations. Inspect `model.bindings()`
on the saved parent and check the contents of `__model.*` buffers locally
with Python `read_buffer` or JavaScript `readBufferAsync`. If an export
contains unexpected data, rebuild the parent from its original callable
with 0.8.2 or later and verify the new bundle. Loading or resaving an old bundle
preserves its named state.

For bounded inputs, parent and child must agree on the bounds. Dimensions
shared by child inputs must use the same parent dimension. A fixed input
cannot specialize a child that declares a variable dimension. Named
state has a fixed shape.

### Choose devices for named modules

A Model with a portable graph can request an explicit placement policy.
A device map places each named module as a unit. Here `stem` adds
three and `head` doubles the result. Each runs on a separate CPU identity.

<!-- readme-test: device-map -->
```python
from polygrad import Model, Tensor

x = Tensor.empty(2)
h = x + 3
y = h * 2
model = Model.from_tensors(
    inputs={"x": x}, outputs={"y": y},
    modules=[
        {"name": "stem", "inputs": [x], "output": h},
        {"name": "head", "inputs": [h], "output": y},
    ],
)
model.set_device_map({"stem": "CPU", "head": "CPU:1"})
assert model.forward(x=[1.0, 2.0])["y"].tolist() == [8.0, 10.0]
model.dispose()
```

Placement keeps each module's state with it and inserts `COPY` operations
where data crosses devices.
Nonzero CUDA and HIP ordinals, automatic sharding, pipeline scheduling,
offload and GPU memory planning are unsupported.

Polygrad's portable graph format (PGIR) preserves named module boundaries.
Choose a fresh device map when importing the graph.

## Runtime ownership

A runtime owns compiler caches, buffers and backend handles. Ordinary imports
use the default runtime. Create a runtime to isolate a workload. Use one
owner for related Tensors, layers and Models. See the
[Python](py/README.md#devices-and-runtimes) and
[JavaScript](js/README.md#devices-and-runtimes) guides.

When execution fails, Tensors revert to their earlier expressions. If the
failure happened before the first dispatch, existing values are intact and
you can retry. Once dispatch starts, writes cannot be rolled back. Polygrad
rejects reads and reuse of storage that an attempted call could have changed.
Restore affected state from a checkpoint. A lost GPU device requires separate recovery.

### Reclaim memory between workloads

A runtime keeps schedules and compiled kernels for reuse. These caches have
no automatic size cap. For example, slicing at many different literal offsets
can create a different program for each offset. When a fixed-size window
moves, bind a symbolic offset so calls can reuse a schedule. In Python, create
`pos = rt.Variable("pos", 0, 48)` once and use `i = pos.bind(start)` and
`x[i:i+16]` for windows of length 16 in a 64-element tensor.

At a workload boundary, await outstanding operations and finish queued
device work. Serialize access to the runtime. Choose which owners to release.

| Scope | Python | JavaScript | C |
| --- | --- | --- | --- |
| Schedules only | `rt.clear_schedule_cache()` | `rt.clearScheduleCache()` | `poly_schedule_cache_clear(ctx)` |
| Schedules, compiled programs, runtime and launch caches | `rt.clear_caches()` | `rt.clearCaches()` | `poly_ctx_clear_caches(ctx)` |

Then call `rt.collect()` or `poly_ctx_collect(ctx)` to reclaim unowned graphs
and buffers. Collection alone preserves cached programs. The Python module
also exposes these methods for its default runtime. Live tensors, Models
and JIT functions keep their own resources. Subsequent calls can trigger
recompilation, so avoid clearing caches inside a training loop.

## Embedding the C core

See the [C examples](https://github.com/polygrad/polygrad/tree/main/examples) for Model construction, training and export.
The [disk inference example](examples/c/run_model.c) loads a bundle, binds a
float32 input named `x`, calls `forward`, and reads an owned output snapshot.
Its example input is `[1, 2]`. The saved Model validates the expected shape.

### Headers and object lifetimes

The C core owns graph construction, scheduling, placement, runtime caches, and
backend dispatch. Frontends are thin wrappers over the same concepts.

Include `polygrad.h` for the full C API, or include just the headers you need.

| Header | Use it for |
| --- | --- |
| `core.h` | Shared types and context controls |
| `tensor.h` | Tensor operations in the `poly_tensor_*` family |
| `uop/` and `mixin/` headers | Building and composing graphs with `poly_uop_*` |
| `model.h` | Named state with Model declarations or `poly_model_from_bindings` |
| `nn/nn.h` | Layer programs with caller-owned parameters |
| `models/layers.h` | Building layers with Model-owned parameters and `poly_model_*` helpers |
| `frontend.h` | Adapting dtype IDs, flattened arguments and opaque handles for language bindings |

The adapters call the core. The core itself never calls the adapters.

C Model construction uses `poly_model_from_config(ctx, type, json, len, device,
&error)` from `models/models.h`. A non-NULL context is borrowed and must outlive
the Model. Explicit NULL requests an owned context. Typed constructors include
`poly_mlp_into`, `poly_gpt2_into` and `poly_qwen3_into`. Checkpoint import uses
`poly_hf_load` / `poly_gguf_load`, or `_into` variants for a caller-owned context.

Low-level `UOp.variable` bounds retain integer, floating-point and boolean
endpoints independently of the variable dtype. C takes scalar `PolyArg` values.
Python accepts `int`/`float`/`bool`. JavaScript uses `pg.uop.variable(...)`, with
`BigInt` for exact wide integers. NaN, reversed and nonnumeric bounds are rejected.
The graph can describe bounds outside the signed 64-bit range. Values you
bind at runtime must fit in that range.

Raw C `PolyUOp *` results are borrowed. Retain roots crossing execution or
collection boundaries with `poly_uop_retain()`, and release them with
`poly_uop_release()`. Allocation-only loops that never execute must call
`poly_ctx_collect()`. `poly_ctx_stats()` does not collect.

### Read an error from C

Use `poly_ctx_error_copy` immediately after a failed operation on a context.
During startup use `poly_ctx_new_checked`. The record owns its text, so
you can read it after other calls or after destroying the context.

Model, Transformer and streaming HF import handles expose `poly_model_error_copy`,
`poly_transformer_error_copy` and `poly_hf_import_error_copy`. Constructors and
context-free imports take a caller-owned `PolyDiagnostic *` output because no
handle exists on failure. JIT replay and optimizer graph failures use
the owning context. Success clears that owner's previous error. Copies
you already hold remain valid. Always check pointer and status returns.
Some low-level builders can fail without publishing a diagnostic.

The `outcome` field distinguishes unknown (0), work that never started
(1), possible writes (2) and completed work (3). Check this field before
retrying operations that change state.

The v1 record also separates `device`, `native_domain` and `native_code` from
display text. Empty device/domain means unknown or inapplicable. Flags bit 1
marks a present native code. CPU diagnostics use `errno`, `compiler.exit`,
`compiler.signal` or `dlerror` domains as applicable. Wasm traps use `wasm.trap`
without an invented numeric code. Device names use the C backend spelling
(`cpu`, `x86`, `interp`, `wasm`, `cuda`, `hip`, `webgpu`).

For C callers, `size` reports the valid copied prefix. Short copies terminate
partial strings and set `truncated` where it fits. Oversized tails are zeroed.

In C, check for a null result from single-output Tensor builders and a
nonzero return from multi-output decompositions. Invalid shapes or
cutoffs can fail without publishing a new `PolyDiagnostic`. Only use
the output slots after a successful call.

## Native command line

The native CLI inspects and runs saved Polygrad bundles without Python or Node.
Build it and create a small model and its input file entirely in C.

```bash
make cli build/examples/c/create_model
mkdir -p build/cli-example
build/examples/c/create_model build/cli-example/model.pgb build/cli-example/inputs.safetensors
build/polygrad inspect build/cli-example/model.pgb --json
build/polygrad run build/cli-example/model.pgb --device INTERP \
  --inputs build/cli-example/inputs.safetensors \
  --outputs build/cli-example/outputs.safetensors
```

The output file contains the float32 tensor `result`, shape `[2]`, with values
`[2, 4]`. `inspect` shows stored entrypoints, named buffers, dtypes, shapes,
bounds and controls without executing the model or initializing its weights.
Older artifacts with omitted signatures are identified as `empty_or_legacy`.

`run` accepts portable bundles exported by C, Python or JavaScript, regardless
of filename extension. It selects `forward`, or the sole entrypoint. Use
`--entry NAME` for another entrypoint. Inputs must match the declared names,
dtypes and shapes. Safetensors files preserve float16, bfloat16, float32,
float64, boolean and 8/16/32/64-bit integer values without implicit conversion.
FP8 file transport is unsupported, and Model rejects zero-element input tensors.
Omit `--inputs` for an entrypoint with no inputs. Supply declared integer
controls with repeated `--control NAME=VALUE` options.

Each invocation executes once. State changes are process-local and do not
modify the saved model. A failed readback can follow a completed state update.
The CLI reports failure without retrying the call. Output files are published
atomically, and replacing an existing file requires `--force`. Model and input
files must remain unchanged while the command runs.

Install the executable with `make install-cli PREFIX="$HOME/.local"`. Remove it
with `make uninstall-cli` using the same prefix. It links the Polygrad core
statically and uses system libraries. Use `X86` or `INTERP` when no runtime
compiler is available. The CLI has been tested on Linux x86-64. Train models
and import checkpoints through the Python, JavaScript or C APIs.

### Build a model from a configuration

`build` constructs a portable bundle through the same C registry used by Python
and JavaScript. Try the [sequential network](#build-a-sequential-network) below. Save its
configuration as `network.json` first.

```bash
build/polygrad build network.json --type Sequential --device INTERP --output build/network.pgb
build/polygrad inspect build/network.pgb
```

Omit `--type` when the file already declares `format: "poly.modeldef@1"` and its
registered `type`. MLP, Sequential and Graph retain their existing config schemas
and initialization rules. Config validation is the same as the selected Model
factory, including its handling of extra fields. `build` does not train the model.

Use `--weights checkpoint.safetensors` to supply a complete named Model
checkpoint before saving, including persistent auxiliary state. Missing names
and dtype/shape mismatches fail before replacing an output, even with `--force`.
Families that require pretrained weights reject a
build without them. This option uses Model checkpoint names and shapes. It does
not translate arbitrary Hugging Face checkpoints. `--force` controls replacement
as it does for `run`, and config/weights files cannot be used as the output path.

## Reference

### Guides by topic

| Topic | Python | JavaScript |
| --- | --- | --- |
| Tensor math | [Operators](py/README.md#math-and-indexing) | [Methods](js/README.md#math-and-indexing) |
| Training | [First gradient](py/README.md#training) | [First gradient](js/README.md#training) |
| Model capture and batches | [Python Models](py/README.md#models) | [JavaScript Models](js/README.md#models) |
| API by operation | [Python index](py/README.md#api-overview) | [JavaScript index](js/README.md#api-overview) |
| JIT | [Capture a function](py/README.md#jit-and-compile) | [Capture and replay](js/README.md#jit-and-compile) |
| Custom kernels | [Python example](py/README.md#custom-kernels) | [JavaScript example](js/README.md#custom-kernels) |
| Package integration | [Pass Tensors](py/README.md#package-integration) | [Share a runtime](js/README.md#package-integration) |

In Python, `polygrad.optim` and `polygrad.nn.optim` expose the same optimizers.
For C signatures, see the [Tensor declarations](src/tensor.h).

### Supported models

| Model type | JSON construction | HF import | GGUF import | Generation |
| --- | --- | --- | --- | --- |
| MLP, TabM, NAM, Sequential, Graph | Yes | No | No | No |
| GPT2, DistilGPT2 | Yes | Yes | Yes | Legacy Python helper (uncached) |
| Llama | Yes | Yes | No | C-backed Transformer in Python/JS |
| Qwen3 | No | No | Yes | C-backed Transformer in Python/JS |
| Qwen35Text | Yes | Text backbone only | No | Returns hidden states with optional caches |
| Qwen35 | Yes | Text and packed images | No | Cached logits and sampling with externally processed images on fixed grids |
| Whisper | Yes | Yes | No | Internal caches and fused token sampling on externally processed audio |
| CLIP, ViT, DINOv2, DINOv3 | Yes | Yes | No | No |
| EmbeddingGemma2 (text/image/audio), EmbeddingGemma2Text | Yes | Yes | No | No |

Checkpoint-required types must have all weights loaded before execution or
export. `models.list()` reports construction/import capabilities. Cached Llama/Qwen3 generation
requires `cache_capacity` / `cacheCapacity`. Specialize an imported Model with
`Transformer.from_model()` / `Transformer.fromModel()`.

Tokenization is separate from model loading. Python `Tokenizer.from_json` and
JavaScript `Tokenizer.fromJSON` use the same C tokenizer and accept validated
byte-level BPE pipelines. Loading fails for unsupported normalizers and
tokenizer algorithms. To skip NFC with a warning, use `strict=False` in Python,
`{strict:false}` in JavaScript or `poly_tokenizer_from_json_ex` in C.
Skipping normalization can change token IDs. Both frontends also expose GGUF tokenization.
Embedded NUL and leading U+FEFF are token content in Python and JavaScript.
C callers can pass an explicit UTF-8 byte length to `poly_tokenize_utf8`.
See [tokenizer support](js/README.md#tokenization).

HF import accepts safetensors and a restricted subset of PyTorch ZIP state
dictionaries (`.bin`/`.pt`). It reads weights without executing Python code.
It does not load pickled models or add support for an unknown architecture.
Python and JavaScript share checkpoint file selection in C. Network access
stays in the frontends. See the [Python](py/README.md#hugging-face-checkpoints)
and [JavaScript](js/README.md#hugging-face-checkpoints) guides for selection,
supported formats and limits.

EmbeddingGemma 2 produces text, image and audio embeddings using external
Hugging Face preprocessing. See the [Python](py/README.md#embeddinggemma-2) and
[JavaScript](js/README.md#embeddinggemma-2) guides for inputs and modality selection.

### Configuration-driven models

Sequential and Graph use the same JSON definitions in Python and JavaScript.
Named factories accept untagged configs. `Model(config)` / `new Model(config)`
requires `format: "poly.modeldef@1"` and a registered `type`.
`models.list()` reports which types support construction or checkpoint import.
Sequential and Graph return ordinary Models. Cached language-model constructors
also expose their architecture's decoding interface.

#### Build a sequential network

Save this example as `network.json`. It maps four input features through
two hidden layers to four outputs.

<!-- readme-test: config -->
```json
{
  "input": {"name": "x", "shape": [1, 4], "dtype": "float32"},
  "layers": [
    {"name": "first", "type": "linear", "out_features": 2, "activation": "relu"},
    {"name": "second", "type": "linear", "out_features": 3, "activation": "relu"},
    {"name": "head", "type": "linear", "out_features": 4}
  ],
  "output": "prediction",
  "seed": 42
}
```

<!-- readme-test: config -->
```python
from pathlib import Path
from polygrad import models
model = models.Sequential(Path("network.json").read_text())
try:
    print(model.forward(x=[[1., 2., 3., 4.]])["prediction"])
finally:
    model.dispose()
```

In Node, read the same JSON file.

<!-- readme-test: config -->
```javascript
const pg = require('polygrad')
const config = require('./network.json')
const model = pg.models.Sequential(config)
try {
  const x = new Float32Array([1, 2, 3, 4])
  console.log([...model.forward({ x }).prediction])
} finally {
  model.dispose()
}
```

Both calls return four values. Python accepts an explicit `runtime=rt`.
Use `await pg.models.SequentialAsync(config)` for WebGPU, or `Graph` and
`GraphAsync` for the connected form below.

`models.DistilGPT2(config)` (`pg.models.DistilGPT2(config)` in JavaScript) is a six-block
GPT-2 preset using the same builder and checkpoint names. Config fields can
override defaults. Like GPT-2, it requires weights before execution or export.
HF DistilGPT-2 checkpoints still declare `model_type: "gpt2"` and load normally.

#### Components

| Component | Configuration |
| --- | --- |
| `linear` | `out_features`, optional `bias` (default true), `activation` (default `none`) |
| `embedding` | Integer indices with `vocab_size` and `embed_dim` |
| `layernorm`, `rmsnorm` | Normalize the fixed last dimension. The default `eps` is `1e-5` for layer norm and `1e-6` for RMS norm. Both default to `affine=true` |
| `rope` | Split-half rotation of `[batch,heads,sequence,head_dim]` with a fixed sequence and even head width. The default `theta` is 10000 |
| `attention` | Query, key, value and optional mask. Set `is_causal` and `enable_gqa` (default false). Dropout is unavailable |
| `relu`, `sigmoid`, `tanh`, `silu`, `gelu` | One input |
| `identity`, `square`, `neg`, `exp`, `log`, `softplus` | One input. `softplus` uses beta 1 |
| `add`, `sub`, `mul`, `div` | Two inputs, Tensor broadcasting |
| `matmul` | Two inputs, Tensor dot semantics |
| `maximum`, `lt`, `eq` | Two inputs, Tensor broadcasting/comparisons |
| `where` | Condition, true value, false value |
| `arange` | No inputs. Set integer `start`, `stop`, positive `step` and concrete `dtype` for a nonempty bounded range |
| `const_like` | One floating input and a finite `value`. Uses the input's shape and dtype |
| `gradient` | Build the derivative graph for a floating scalar loss and a floating target |
| `sum`, `mean`, `max` | Set a nonempty `axes` list and boolean `keepdim`. Omitting `axes` reduces all axes |
| `reshape` | Positive `shape`, optionally the same bounded leading dimension. Preserve the symbolic element count |
| `permute` | Set `axes` to a permutation of all input axes |
| `cast` | Explicit destination `dtype` |
| `repeat` | Positive integer `count`. `body` is one unnamed component or a named layer list |

#### Connect nodes and state

A Graph names intermediate values. Replace the Sequential fields
`input`, `layers` and `output` with the following fields.

| Field | What to provide |
| --- | --- |
| `inputs` | Map each name to `{shape, dtype, role?}`. Use `input` or `target` for the role. State-only entrypoints can use an empty mapping. |
| `nodes` | List `{name, type, inputs: [earlier_value_names], ...}` records in evaluation order. |
| `outputs` | Map each output name to an input or node name. |
| `state` (optional) | Map names to `{shape, dtype}`. These fixed-shape auxiliary buffers start at zero, persist across calls and are saved in checkpoints. |
| `controls` (optional) | Map names to integer `{min, max}` bounds. Nodes can use these scalars as values. Declare dimensions separately. |
| `entrypoints` (optional) | List `{name, inputs, outputs, objective?, controls?, writes?}` records. The default `forward` exposes all inputs and outputs. A scalar objective enables training. |

For each entrypoint, `controls` lists the control names it uses. Each
`writes` entry maps a state name to a value of the same shape and dtype.
Writes read the old values and commit together on success. A failure during
execution can leave partial changes. Give a writing entrypoint distinct
output names and at least one output, even if it just reports a scalar status.

Stateful loops can call `model.call('step', {}, controls={...}, readback=False)`
in Python or `await model.callAsync('step', {}, {controls: {...}, readback: false})`
in JS. This returns an empty mapping without collecting outputs. Use
`read_buffer` / `readBufferAsync` for occasional snapshots. It does not make an
in-flight GPU operation cancellable or relax runtime serialization.
See [the state/control example](https://github.com/polygrad/polygrad/blob/main/test/fixtures/model_state.json).

#### Modules and parameters

Both model types accept `modules`, a table of named leaf-component configurations.
Use `{name, call: "shared", inputs: [...]}` instead of `type` in a Graph node
(omit `inputs` in Sequential). Replace `shared` with the key you chose in
`modules`. Repeated calls use the same parameters. Ordinary Repeat bodies
create fresh parameters. These names describe how to build a graph. To
place parts of it on different devices, [declare the module boundaries](#choose-devices-for-named-modules).

See [the shared-layer Graph configuration](https://github.com/polygrad/polygrad/blob/main/test/fixtures/model_definition.json).

Parameter names are `layers.<name>.weight/bias`, `nodes.<name>.weight/bias`, or
`modules.<name>.weight/bias`. Repeat inserts zero-based indices. Linear weights
and embedding weights use the existing seed/name-keyed C model Kaiming uniform
initializer. Biases are zero. Normalization weights start at one. Parameters are
float32. Tensor promotion rules apply to other input dtypes. RoPE owns deterministic
`freqs_cos`/`freqs_sin` AUX tables under its component name. This does not promise
Keras/Tinygrad initial-weight equivalence or automatic conversion between split-half
and interleaved checkpoint layouts.

#### Shapes and construction limits

Inputs require an explicit concrete scalar dtype supported by the selected backend,
rank <=8 and positive dimensions.
A leading dimension may be `{"name":"batch","min":1,"max":32}`. All bounded
declarations in one definition must use that same name and bounds. Trailing
dimensions remain fixed. Calls resolve concrete extents through the normal Model
input contract, and reductions use the actual size for each call.
See [the typed, bounded transformer-component fixture](https://github.com/polygrad/polygrad/blob/main/test/fixtures/model_components.json).

Names are ASCII identifiers of 1-63 characters. Configuration limits
are 1 MiB JSON, nesting 32, 16,384 JSON values, 1,024 expanded component calls,
construction depth 16, and 64 inputs/outputs/entrypoints. Expanded paths are at
most 191 bytes. Named storage totals at most 16,777,216 elements. Node shapes,
linear contractions, embedding selectors and attention scores have the same limit,
evaluated at maximum extents.
Allow extra memory for compilation and execution.

Optional `format: "poly.modeldef@1"` and `type: "sequential"`/`"graph"` tags are
checked when present. The selected factory already identifies the model type.
Unknown fields, duplicate keys/names, forward/cyclic references, unused shared
components and incompatible shapes fail. There are no config expressions,
recursive modules, runtime loops, data-dependent shapes or Keras JSON compatibility.

The configuration builds the model. To save trained state, use a
[bundle or separate graph and weights](#export-products).

### ONNX import

Python `Model.from_onnx` and JavaScript `Model.fromONNX` share a C loader that
lowers into ordinary Tensor/UOp graphs and seals a portable Model. No ONNX
runtime or Python dependency is needed at execution. See the
[Python](py/README.md#onnx-import) and [JavaScript](js/README.md#onnx-import) calls.

Call the imported Model with its ONNX input names, or save it as a Polygrad
bundle to run elsewhere without redefining the model. Import is currently
inference-only. Unsupported operators and shapes produce an import error.
Static Loop control must be independent of runtime inputs. Closed carried
tensors are evaluated during import while named state stays in the portable
graph. Import rejects a combined total above 1 GiB for initializers and
generated checkpoint and readback data. Peak memory can be higher.

### Linear algebra

Use Tensor methods or pass the input first to `polygrad.linalg`.
Both build the same lazy graphs. The functional namespace is a
Polygrad extension.

```python
import polygrad as pg

x = pg.Tensor([[3., 0.], [0., 4.], [0., 0.]])
u, s, vh = pg.linalg.svd(x, full_matrices=False)
assert pg.linalg.matrix_rank(x).item() == 2
assert pg.linalg.norm(x).item() == 5
```

The columns are independent and have lengths three and four. The rank
is two and the Euclidean norm of all entries is five.

#### Solve and factor a matrix

`p, lower, upper = x.lu()` uses partial pivoting and gives
`x = p @ lower @ upper` for square or rectangular matrices. For square
inputs use `det` or `slogdet` (sign and log absolute determinant). Use
`solve` for nonsingular linear systems and `inv` for an explicit inverse.
Singular systems can produce nonfinite results. Keep dimensions small
and fixed for decompositions, and avoid pivot ties when differentiating LU.

For QR with widely differing column magnitudes, use
`q, r = x.qr('reduced', stable=True)` in Python or
`const [q, r] = x.qr({mode: 'reduced', stable: true})` in JavaScript.
This Polygrad option scales each column before the Householder steps and
restores its scale in R. The default keeps Tinygrad's unscaled QR graph,
whose sum of squares can overflow or underflow. Use float32 or float64
input if values are too small for the backend's float16 arithmetic.

For R alone, use `x.qr(mode='r')` in Python or `x.qr('r')` in JavaScript.
With fixed columns and fixed batch dimensions, the row count can vary
if every allowed matrix is at least as tall as it is wide. R stays square
and can be stored in a Model. C authors can use `poly_tensor_qr_ex`.

#### Singular values and gradients

In an explicit Python or JavaScript runtime, use `rt.linalg.svd(x, false)`
(`False` in Python) with a tensor from that runtime. In Python the
equivalent method is `u, s, vh = x.svd(full_matrices=False)`.
Reconstruct each matrix with `(u * s.unsqueeze(-2)) @ vh`. In JavaScript,
`const [u, s, vh] = x.svd(false)` returns the same factors. Both APIs
default to full matrices, including for batches.

SVD uses the [pinned QR and Jacobi algorithm](https://github.com/tinygrad/tinygrad/blob/c93099d08dd844e304a6aceeaf74ef57faa5d2ed/tinygrad/mixin/op.py#L1841-L1908)
with per-matrix scaling, at least float32 working precision, direct updates
to paired columns, size-dependent sweeps and a second QR to complete the basis
for rank-deficient inputs.

Singular vectors can differ in sign or basis. Empty and single-column
matrices are supported. SVD requires fixed shapes. Eager execution and
Models reuse compiled Householder and Jacobi steps. Each iteration still
adds a call, and the initial QR builds a square basis even for reduced
SVD. Start with small matrices.

Use distinct, well-separated singular values when differentiating individual
singular vectors. At a repeated positive singular value the vectors can
rotate together. The polar factor `u @ vh` of a nonsingular matrix
still has a unique first derivative. Use `svdvals` when you only need
singular values to skip basis completion and its gradient calculations.

For the first derivative, the solver treats a pair as tied when its gap
is at most `sqrt(eps) * (s[i] + s[j])` in the working precision. Higher
derivatives of the singular vectors are unsupported.

#### Least squares and numerical rank

Use `x.pinv()` for the Moore–Penrose inverse. If you only need the
minimum-norm solution to a least-squares problem, `x.lstsq(b)` applies
the factors directly. Both accept the same optional relative cutoff,
for example `x.pinv(1e-4)` and `x.lstsq(b, 1e-4)`.

`pinv` and `lstsq` apply the Jacobi rotations directly to the matrix.
Each drops singular values at or below `rcond` times the largest in that
matrix. Defaults are `1e-5` for float32 and `1e-12` for float64. Choose
a finite nonnegative cutoff. A zero cutoff can amplify roundoff and
cannot recover directions lost to rounding or underflow.

The first derivative accounts for changes in the retained subspace.
Rank transitions can be discontinuous. Higher derivatives of these two
methods are unverified. For consistent rank diagnostics, set
`matrix_rank(rtol=t, atol=0)` and use the same `t` as `rcond` in both
solvers. Their defaults differ.

On WebGPU, [WGSL floating-point rules](https://www.w3.org/TR/WGSL/#floating-point-evaluation)
allow arithmetic to treat subnormal inputs as zero. For example, a system
scaled by 2^-149 can lose a nonzero float32 direction before the solver
can rescale it. If those values matter, rescale the matrix and right-hand
side together before uploading them or use the CPU backend.

Saved SVD and least-squares models can contain precompiled functions.
The loading runtime must support placing these functions in a Model.
For C extensions, check the runtime's exported Tensor methods as well as
the ABI number. In particular, an author importing `poly_tensor_qr_stable`
requires that method even when a particular input uses ordinary QR.

#### Symmetric eigenproblems and norms

`w, v = x.eigh()` in Python and `const [w, v] = x.eigh()` in JavaScript
diagonalize a real symmetric matrix or a batch of them. Eigenvalues are
ascending. Column `i` of `v` belongs to `w[i]` for a single matrix.
Only the lower triangle is read. Use `x.eigh('U')` for the upper triangle.

Use `svdvals` for descending singular values and `eigvalsh` for ascending
eigenvalues. For matrix batches, `matrix_norm` reduces the last two axes
by default. Plain `norm(x)` computes one Euclidean norm over all elements.
`cond(x)` returns the ratio of largest to smallest singular value.

`eigh` requires fixed shapes. The matrix order and working precision
determine the number of two-sided Jacobi sweeps. Float64 uses extra
sweeps above order two to resolve clusters of eigenvalues.
For a symmetric input `x`, check the residual
`x @ v - v * w.unsqueeze(-2)` and the orthogonality of the columns of `v`.
Eigenvector signs and bases within repeated eigenspaces can vary. Use
distinct, well-separated eigenvalues for eigenvector gradients. These
extensions use float64 for float64 inputs and float32 otherwise.

`x.newton_schulz(5, (2, -1.5, 0.5))` in Python and
`x.newtonSchulz(5, [2, -1.5, 0.5])` in JavaScript apply five iterations of
an odd polynomial. Coefficients start at degree one. Each matrix is first
divided by its Frobenius norm plus `eps` (default `1e-7`).

## Settings

For a first run, choose a [device](#devices-and-runtimes) and keep the
defaults. If a calculation fails, start with [diagnostics](#diagnostics).
For performance experiments, change one setting at a time and measure
both the first call and repeated calls.

### Environment variables

```bash
DEV=CPU                 # also CUDA, HIP, X86, INTERP, CPU:X86
POLY_DEV=CPU            # Polygrad-specific override of DEV
POLY_LIB=/path/to/libpolygrad.so
POLY_CORE=native        # or wasm
POLY_GATHER_COLLAPSE=1  # set to 0 to keep Tinygrad's reduction splitting for gathers
POLY_DUMP_KERNELS=1
BEAM=4
```

An explicit device takes priority over `POLY_DEV`, which takes priority
over `DEV`. Environment values accept single backend names in either case
and `CPU:X86`. Unsupported renderer, architecture, interface, ordinal and
multi-target requests raise an error. For example, tinygrad interprets
`DEV=CUDA:1` as a renderer request. It cannot select a second GPU here.

Set `POLY_LIB` to choose Python's native library. An invalid path
stops loading. Node uses `POLY_CORE` to choose its packaged addon or
Wasm. The old names `POLY_DEVICE` and `POLYGRAD_LIB` have no effect.

`POLY_DEBUG` overrides `DEBUG`, including `POLY_DEBUG=0` to suppress inherited
verbosity. `BEAM` and `NOOPT` retain their Tinygrad names. Explicit setters
override their initial environment values. Native runtimes share compiler
policy. Each Wasm module owns its policy. Node initializes Wasm compiler
settings once per module. Browsers accept an explicit `env` string map through
`create({env})` or `createAsync({env})`. Node Wasm accepts the same map as
overrides. See the [JavaScript environment rules](js/README.md#devices-and-runtimes)
for module sharing and startup timing.

#### CUDA compiler selection

For CUDA, use NVRTC 12.8 or newer. Older compilers can fold signed integer
add-then-compare expressions near the int32/int64 limits to an incorrect constant,
even when the supplied inputs do not overflow. This was reproduced with NVRTC
12.0, 12.2 and 12.5. 12.8 and 12.9 compile the reproducer correctly. Versions 12.6
and 12.7 have not been checked.

Polygrad can start with an older compiler. To check which one it loaded,
set `POLY_DEBUG=1` and look for the NVRTC version and path when CUDA initializes.

On Linux, put the directory containing the desired `libnvrtc.so.12` and
matching `libnvrtc-builtins` first in `LD_LIBRARY_PATH` before starting the
process. The loader falls back to `libnvrtc.so` if it cannot find
`libnvrtc.so.12`. `CUDA_PATH` selects the header directory only.

### Default dtypes

Set default storage dtypes in Python with
`Context(DEFAULT_FLOAT='float64', DEFAULT_INT='int64')`, or in JavaScript with
`runtime.defaultFloat` / `runtime.defaultInt`. Change JS settings while idle
and restore them after use. Explicit dtypes and typed-array inputs are preserved.
Backend dtype capabilities still apply. These settings participate in compiler
cache keys. They do not change fixed accumulation/RNG compute widths or the
bounds-based int32/int64 lowering of weak integer indices.

### DISK storage

Native file-backed tensors use C-owned `DISK:<path>` storage. Python
`Tensor(pathlib.Path(...))` passes the path to C for memory mapping.
`.to('DISK:<path>')` copies to that exact file, preserving filename case.
`Tensor.empty(..., device='DISK:<path>')` constructs lazy storage with that
identity. It does not open or initialize the file. JS uses
`Tensor.empty(shape, {device: 'disk:<path>'})`.

For a transposed or strided view, use an explicit transfer such as
`Tensor(path).reshape(4, 6).T.to("CPU")` in Python. Polygrad copies a
contiguous range and applies the remaining view operations on the receiving
device. A small strided result can require copying the entire backing
buffer. Slice a contiguous range first when possible.

DISK supports storage only. Move the tensor to a compute device before
arithmetic or numeric casts. A direct file-to-file copy must be contiguous.
Wasm callers can load bytes in JavaScript and pass typed arrays through
the host-buffer API.
JS does not currently provide Python's Tensor path constructor.

### Compiler tuning

#### Kernel size and scheduling

Python `Context(NOOPT=1)` and JS `runtime.noopt = 1` disable automatic
kernel scheduling heuristics. Required lowering passes and explicit BEAM
search still run. The setting participates in program-cache keys and does
not change already compiled JIT captures. It is shared by native contexts.
Each Wasm module has its own setting. Restore it after a scoped experiment.

Each compiled kernel can contain up to 65,535 instructions in its
`LINEAR` node. If automatic scheduling exceeds that limit, Polygrad retries
the kernel once with optional optimizations disabled. The retry leaves
other kernels and global settings alone. Explicit schedules and partially
compiled programs keep their chosen options. A terminal overflow reports
`LINEAR_CAPACITY_EXCEEDED` in `compile.linearize` with the instruction count
and device. A kernel that fits can still exceed a backend compiler's limits.

The CPU C scheduler also estimates the cost of expanding lane-dependent
FP32 and FP64 `exp2`, `log2` and `sin` calls in single-axis pointwise
kernels. It can skip an automatic four-lane upcast before building the
expanded graph. Explicit options and BEAM search bypass this estimate.

Set `POLY_GATHER_COLLAPSE` before importing Polygrad for the default Python
runtime, or before creating a new runtime. Each C context keeps its setting
for its lifetime. For Wasm, pass `env: { POLY_GATHER_COLLAPSE: '0' }` at
module initialization. With `SPLIT_REDUCEOP=0`, splitting is already disabled.

Python `Context(DEBUG=..., MAX_KERNEL_BUFFERS=..., TRANSCENDENTAL=...)` changes
C policy and restores it when the scope exits, including after an exception.
JavaScript runtimes expose `debug`, `maxKernelBuffers` and `transcendental`
properties. These settings share the native library or Wasm module, so callers
must coordinate overlapping scopes. `MAX_KERNEL_BUFFERS=0` uses the device
limit. `POLY_MAX_KERNEL_BUFFERS` overrides the environment's canonical spelling.

`TRANSCENDENTAL=2` forces SIN/EXP2/LOG2/SQRT decomposition even when the renderer
supports native operations. Polygrad and the Tinygrad pin reject forced SIN on
WebGPU because its decomposition uses uint64 operations that WGSL cannot render.
Changes affect subsequent compilation, including
program-cache selection. They do not rewrite previously captured JIT programs.
Like Tinygrad, a cached schedule retains its buffer splits. To reschedule the
same graph after changing the buffer limit, use Python `clear_schedule_cache()`
or JavaScript `clearScheduleCache()` on its runtime.

#### Choose kernel boundaries and kernel schedules

The compiler first decides which operations share a kernel. It then
optimizes the loops in each kernel. The two experimental controls can be
used independently. Both default to the existing Tinygrad-based policies.

| Kernel boundaries | Behavior |
|---|---|
| `POLY_PARTITION=base` | Keep the ordinary fusion and reduction-splitting rules. |
| `POLY_PARTITION=cost` | Consider storing a reused transform, separating a CPU map from a sum, or splitting a long CUDA sum across more thread blocks. |

Set this before creating the runtime, or pass `partition="cost"` to Python
`create()` or `partition: 'cost'` in the JavaScript options. Each runtime
keeps its policy. The cost pass uses static device capacities and graph
dimensions. `POLY_PARTITION_MAX_BYTES` sets a per-graph upper bound on the
extra intermediate data it requests, including any padding in a shared
CUDA temporary. Zero disables these cuts. This budget does not limit total
device memory. An explicit `REDUCEOP_SPLIT_THRESHOLD`
or `SPLIT_REDUCEOP=0` takes precedence over the extra CUDA splits.

| Loop optimization with `BEAM=0` | Behavior |
|---|---|
| `POLY_TUNE=heuristic` or `0` | Apply the ordinary kernel heuristic. |
| `POLY_TUNE=static` or `-1` | Predict one loop schedule from dtype, dimensions and access patterns. Compile without timing alternatives. |
| `POLY_TUNE=1` through `8` | Time up to this many alternative schedules against the heuristic at full size. Keep the heuristic unless a candidate beats it by more than 5% in the timing run. |

Static prediction targets native CPU with Clang, CUDA and large WebGPU
row sums. Set `CC=clang` explicitly for CPU predictions and for splitting
a single-use map from a sum. With `CC` unset the native compiler can fall
back to GCC. Timed tuning also supports Wasm.
WebGPU timing requires timestamp queries and a large reduction or matrix
product. It can add substantial capture time, and device timings exclude
some browser overhead. Unsupported cases use the ordinary heuristic.

Run a paired comparison against the default schedule from the source tree.

```bash
make bench-optimization CC=clang OPT_BENCH_ARGS="--device CPU --partition base,cost --optimizer heuristic static"
```

The benchmark pairs the policies in order. With a single partition, both
optimizers use it. For example, `--partition base --optimizer beam=2 tune=3`
compares searches with the same kernel boundaries. The benchmark checks
outputs against NumPy and reports warm-up plus capture separately from
replay. Use `--output results.json` for host details and paired samples.
`samples_us` includes one readback of all outputs per batch, amortized
over the calls. On CPU, `replay_us` excludes that readback. CUDA uses the
readback to wait for completion. Changing kernel boundaries or grouping
a sum can change floating-point rounding.

Python `Context(POLY_TUNE="static")` and JS `runtime.tune = 'static'`
set the same library-wide or Wasm-module-wide policy. Reads return the
numeric form. Budgets above eight are capped. Setters reject integers below
-1. An invalid environment value produces a diagnostic and uses the
heuristic. Set the policy before compiling. Existing JIT captures retain
their programs. Explicit kernel options, positive BEAM and NOOPT take
precedence over POLY_TUNE.

#### Search for a schedule with BEAM

Python `Context(BEAM=2)` and JS `runtime.beam = 2` select kernel beam-search
width through the same C policy. Zero disables BEAM. Search compiles and
times candidates on the selected backend. WebGPU timing requires the adapter's
optional `timestamp-query` feature. Without it, candidates are not timed and
the original kernel is kept.

Change JS settings while idle and restore them
after use. Existing compiled JIT captures are unchanged.

Search compares its winner with the default schedule at full size and caches
the selection. Python `Context(BEAM_COMPARE=0)` or JS `runtime.beamCompare = 0`
disables this comparison to use the pinned tinygrad search policy.

Python `Context(IGNORE_BEAM_CACHE=1)` or JS `runtime.ignoreBeamCache = 1`
bypasses saved search results. `BEAM_TIMEOUT_SEC` bounds candidate compilation
(default 10 seconds, disabled with 0). Native compiler subprocesses are
stopped on expiry. In-process driver calls are checked when they return.
`BEAM_STRICT_MODE=1` also propagates native compiler process failures instead
of rejecting those candidates. Ordinary candidate-limit and device compiler
rejections remain recoverable, matching the pinned search policy.

For native search diagnostics, `BEAM_DEBUG=1` prints the input graph and final
options. `BEAM_DEBUG=2` also prints candidate compilation and execution times.
These diagnostics are disabled by default and use the existing C graph printer.

#### Floating-point behavior

The grouping of floating-point additions and multiplications can
change both rounding and overflow. For example, `a * (b * c)` can be
finite even if `(a * b) * c` overflows. CPU C, CUDA, HIP and WGSL keep
the requested grouping in generated source. Reduction order and fused
multiply-add can still differ across devices.

On native CPU, `POLY_CPU_ORDERED_REDUCTIONS=1` lets LLVM vectorize a
reduction while preserving the order of additions in the chosen schedule.
The option is off by default. Enabling it leaves fast-math off and has no
effect on Wasm or WebGPU.

- Use a version of Clang that accepts
  `-mllvm -force-ordered-reductions`. Compilation fails if the flag is unsupported.
- Set the option **before creating the runtime**. The cost partitioner
  samples it at creation to avoid a separate map when a single ordered
  loop can handle the sum. The runtime, binary
  and BEAM caches distinguish the two settings, but changing it won't rerun
  BEAM on a graph that already has a schedule.
- With `BEAM=2`, the search may find a faster schedule that
  sums terms in a different order. Check the results and measure both
  search time and repeated execution on your workload.

#### Optional kernels

To try the experimental AVX2/FMA CPU kernels or tiled FP32 WebGPU kernels,
use `Runtime(kernels=True)` in Python or `create({ kernels: true })` in
JavaScript. The CPU kernels can also store bounded softmax tables to reuse
exponentials. Check rounding and execution time on your workload.

`POLY_KERNELS=1` enables all providers by default for new runtimes. An
explicit `kernels` option takes precedence. Existing runtimes keep their
settings when the environment changes. Kernel selection takes effect at first
compilation, so portable bundles still contain the original operations.

Wasm uses a no-pack SIMD128 UOp matmul kernel for supported fixed FP32 shapes.
Contiguous K rows use four partial sums per output,
combined as `(s0+s2)+(s1+s3)`. Contiguous output columns use serial K accumulation.
Both paths round the multiply and add separately. The striped order can
change results under cancellation. Either order can be more accurate.

For an FP32 Tensor `softmax(-1)` output or an explicit `contiguous()`
on that result, Wasm selects a predefined SIMD128 kernel for fixed shapes
with 32 to 4,096 columns and 2,048 to 8,388,608 elements. With a contiguous
input it takes one launch. The kernel stores each shifted exponential in
the output, sums each of four lanes with compensation, then normalizes
the output in place. This helps retain
small contributions when one logit dominates. Rounding can differ from
the generic reduction. Explicit stores, including Model output buffers,
keep their existing scheduling. See [PG-DIV-122](test/fixtures/parity_divergences.json)
and the [softmax benchmark](bench/README.md#wasm-softmax).

For fixed FP32 attention with batched values, Wasm can store the last-axis
softmax once before multiplying by the values. This uses the existing CPU
materialization rule when there are at least 32 keys, 32 value columns and
4,096 to 8,388,608 probabilities. The table occupies at most 32 MiB.
For up to 4,096 keys the same SIMD128 kernel can compute it once for all
value projections that share it. A noncontiguous score input can require
another buffer of the same size. Other intermediate products remain
available for fusion. See [PG-DIV-121](test/fixtures/parity_divergences.json)
and the [attention benchmark](bench/README.md#wasm-attention).

Use `create({ kernels: false })` or `POLY_KERNELS=0` to disable kernel
selection. Disabled kernels and unsupported shapes use the normal optimizer
and Wasm renderer. For both generated and predefined kernels, the renderer
omits scalar locals when every use can read the original SIMD vector or
use a folded load address. Shared scalar operands and store addresses
remain live. This preserves the order of scalar reductions.

The CPU provider uses complete tiles with 1, 2 or 4 rows and 8, 16 or
24 columns. Beyond the original 4×24 tiles, the reduction length must be
at least 64 and divisible by eight, with at least 8,192 products. With
more than one CPU worker, these additional shapes must also have fewer
than 262,144 products. Other cases use generic lowering.

Set `NUM_CPU_THREADS=1` or `THREADS=0` to enable the additional shapes for
larger workloads. The kernel accumulates with serial fused multiply-add,
so rounding can differ from a generic reduction.

The explicit opt-in policy also optimizes FP32 interval sums expressed as
`((arange(N) >= lo) & (arange(N) < hi)).where(values, 0).sum(1)`, with
int32 bounds `[S,1,1]` and values `[1,N,W]`. CPU, X86, interpreter, Wasm,
CUDA and WebGPU execute direct interval loops instead of scanning all N values
for every segment. Bounds clip to `[0,N]`. Empty or reversed intervals return
zero. Overlapping intervals are allowed. The Tensor graph, gradients and
portable bundle keep the original operations. Serial summation can round
differently from the default reduction tree. Unsupported patterns use the
ordinary reduction.

## Diagnostics

Start with the exception. For kernel graph verification errors, Python
and JavaScript expose `code`, `phase` and a `diagnostic` record, even at
debug level zero. Read the rejected node, source summaries and known
range arguments to locate the failure. A graph may first fail when you
read its result. The record identifies the failing node, which may be
several rewrites away from the original cause.

If a native extension reports only a status, call `model.last_error()`
in Python or `model.lastError()` in JavaScript before the next Model
operation. Await pending runtime work first. The method returns a copy
of the current native error that survives disposal, or `None` / `null`
when the Model has no error.

| Failure | What to check |
| --- | --- |
| Context startup or tokenizer JSON | The structured diagnostic on the error |
| CPU compilation | Launch error, exit status, signal, deadline or shared-library failure and the available compiler stderr |
| CUDA or HIP | Native driver status and any NVRTC or comgr compiler details |
| WebGPU | The exception from the awaited pipeline, dispatch or transfer. Enable shader dumps for WGSL |
| `LINEAR_CAPACITY_EXCEEDED` | Instruction count and device in `compile.linearize`. See [kernel size](#kernel-size-and-scheduling) |

### Integer division and failed writes

For integer tensors, division by zero gives a quotient of zero and
leaves the numerator as the remainder. For example, `-7 // 0` gives
`0` and `-7 % 0` gives `-7`. Dividing the smallest signed value by
`-1` wraps to that same value with remainder zero. These rules apply
to floor and truncating operations, including JIT replay. Check the
divisor explicitly if your application requires nonzero inputs.

After a failed write, recreate the affected Tensor, Model or JIT state.
Its storage and aliases are unusable. Untouched inputs and fresh
work can still use the same runtime. C callers should check the
[operation outcome](#read-an-error-from-c).

### Compiler output

| Setting | Output |
| --- | --- |
| `POLY_DEBUG=4` | Generated kernels |
| `POLY_DEBUG=5` or `6` | Kernels and their input graphs |
| `POLY_DUMP_KERNELS=1` | Kernel source alone |
| `POLY_DUMP_GRAPHS=1` | Graphs after rewrite passes |
| `DEBUG_LINEARIZE=1` | Final UOp order, open ranges and sorting priorities |
| `POLY_DUMP_LINEAR=1` | Internal pre-sort and backend progress traces |
| `POLY_TRACE_CODEGEN_KERNEL=N` | Passes for kernel N |

In browsers, pass debug flags as strings in the runtime's `env` option.
Emscripten sends C stdout to `console.log` and stderr to `console.error`.
Kernel and graph dumps use stderr even when execution succeeds. WebGPU kernel
dumps show WGSL source. These console messages do not themselves throw JavaScript exceptions.

Warnings can accompany successful operations. Python uses warning
filters for tokenizer warnings. JavaScript writes them to the console
unless you pass `onWarning(diagnostic)` to `Tokenizer.fromJSON`.
Debug verbosity controls weight-loading debug messages.

## Tinygrad relationship

Polygrad implements tinygrad's compiler concepts in C, including UOps, rewrites, LINEAR schedules,
PROGRAMs, JIT capture/replay and backend lowering. The pinned reference is
[tinygrad v0.15.0](https://github.com/tinygrad/tinygrad/tree/v0.15.0), commit
`c93099d08dd844e304a6aceeaf74ef57faa5d2ed`.

For Python code using the shared API, you can change the first line below to
`import tinygrad as polygrad`. Both versions select the same elements and
accumulate a gradient of two at the repeated index.

<!-- readme-test: tinygrad -->
```python
import polygrad

x = polygrad.Tensor([1., 2., 3.])
idx = polygrad.Tensor([2, 0, 2])
y = x.gather(dim=0, index=idx)
grad, = y.sum().gradient(x)
assert y.numpy().tolist() == [3., 1., 3.]
assert grad.numpy().tolist() == [1., 0., 2.]
```

The alias binds one local name. A separate `from polygrad.nn import Linear`
still loads Polygrad. Use `polygrad.nn.Linear` for code that
switches libraries this way. Explicit runtimes and portable Model bundles
are Polygrad extensions.

### Shared APIs and differences

Polygrad supports bounded loops in custom kernels. It does not support
Tinygrad's condition-controlled loops (`UOp.loop` and `UOp.backedge`).
These execute the body once and then repeat while a scalar condition is true.

#### Matrix axes

Suppose `x` holds two matrices with three rows and four columns each.
Its shape is `(2, 3, 4)`. In both Python and JavaScript, the axes you
choose determine whether the batch stays intact.

| Expression | Result shape | What changes |
| --- | --- | --- |
| `x.T` or `x.transpose()` | `(3, 2, 4)` | Swaps the first two axes. Scalars and vectors raise an error. |
| `x.transpose(-2, -1)` | `(2, 4, 3)` | Transposes each matrix, keeping the batch intact. This was the default in earlier Polygrad versions. |

#### Dtypes and arithmetic

In Python, the Tensor constructor accepts positional `device` and `dtype`.
Both `matmul(x=...)` and `matmul(other=...)` work.

`Tensor.einsum("ij,jk->ik", a, b, dtype=polygrad.dtypes.float64)`
multiplies in the operands' promoted dtype and sums in float64. In
JavaScript, pass `{dtype: "float64"}` after the operands. For a typed
constant with the same shape as `x`, use `x.const_like(3, dtype=polygrad.dtypes.int32)`
or `x.constLike(3, "int32")` in JavaScript.

For `softmax`, `log_softmax` and `softmin`, the optional `dtype` casts the
shifted logits before exponentiation. The original maximum and subtraction
use the input dtype.

#### Training and checkpoints

SGD, Adam, AdamW, LARS and LAMB update each parameter separately by default.
Enable `fused=True` in Python or `{fused: true}` in JavaScript to pack
parameters into one update. This changes training for LARS and LAMB because
they compute one trust ratio across the packed parameters.

Adam, AdamW and LAMB store the powers of both betas in FP32.
Each beta must be finite and nonnegative, and round to less than 1 in FP32.
A value such as 0.99999999 rounds to 1 and the optimizer rejects it before
updating any state. Even accepted values near 1 (around 0.999999 and above)
can make early updates inaccurate because subtracting the rounded power
from 1 loses precision.

LARS and LAMB widen FP16 inputs to FP32 before squaring them for the
trust ratio. This keeps the norm finite for layers such as 256 × 256
unit weights. Parameters retain their storage dtype. CUDA can reuse a
single LARS ratio across an update, which can change reduction rounding.

In Python, `polygrad.nn.state.safe_save(weights, path)` writes a dictionary
of Tensors with concrete dtypes, including lazy Tensors. To add file metadata,
pass `metadata={"epoch": "3"}`. Load the weights with
`polygrad.nn.state.safe_load(path)`.

#### Devices and memory

In Python, `polygrad.Device.default` gives the selected device and
`list(polygrad.Device.get_available_devices())` lists the backends this build
can open. The device name `PYTHON` resolves to `HOST`.

Use `x.nonzero(size=n)` or `x.masked_select(mask, size=n)` inside a Python
JIT. Omitting `size` requires reading the result length on the host. See
the [JavaScript indexing examples](js/README.md#math-and-indexing) for WebGPU.

Python's [`Tensor.from_blob`](py/README.md#borrow-a-cpu-allocation) borrows
a writable, aligned CPU allocation. Keep it alive through all views,
deferred uses and JIT replays.

#### Graph inspection

The [Python example](py/README.md#inspect-the-computation) shows how to
trace a Tensor's inputs with the supported subset of tinygrad's UOp API.
The [compatibility checks](#tinygrad-compatibility) list known failures,
including tests that import Python compiler internals.

### Numerical behavior and limits

By default, Polygrad avoids splitting a large gather when it proves a
bounds-checked indexed read can replace the reduction. This removes the
partial-sum buffer and second kernel. A selected `-0.0` can stay negative
where adding partial sums gives `+0.0`, changing the sign of a subsequent
reciprocal. NaN sign, payload and signaling bits can also differ. Set
`POLY_GATHER_COLLAPSE=0` to compare with the original split policy.
The switch affects only this optimization.

Tensor shapes support at most 64 dimensions. Portable Model inputs and outputs
support at most 8 dimensions.

Floating-point sort is stable for equal values, including signed zeros. NaNs
come last in ascending order and first in descending order. On a nonempty axis,
`argmax` and `argmin` return the first NaN index when a NaN is present.

WebGPU does not guarantee NaN truthiness or preservation through clipping under
WGSL finite-math rules. Unsupported features and reviewed divergences are listed
in the [register](https://github.com/polygrad/polygrad/blob/main/test/fixtures/parity_divergences.json).

Signed addition, subtraction, multiplication, negation and left shifts
wrap in their dtype before comparison or widening. See the
[release scope](https://github.com/polygrad/polygrad/blob/main/test/fixtures/release_scope.json) for the limits of
symbolic verification, including unsigned constant negation and division.

### Differences from tinygrad

| Area | Polygrad difference |
|---|---|
| Core runtime | Compiler state, buffers, caches, and backend runners live in `PolyCtx` inside a C library |
| Frontends | Python and JavaScript wrap the same C core |
| WASM/browser | Browser execution uses the unified C/WASM runtime path, with WebGPU orchestrated from the C backend |
| Model tooling | Models provide named inputs, outputs and state, training helpers, and portable save/load |
| Custom kernels | Public custom kernels lower into UOp `CALL` bodies and still run through normal scheduling and runtime caches |
| WebGPU int64 | WGSL represents each 64-bit integer with two 32-bit lanes. Polygrad supports valid dynamic and uint32 shift counts and preserves the sign on signed right shifts. C, CUDA, HIP, Wasm and x86 use native int64. |
| WebGPU narrow integers | Preserve 8/16-bit integer overflow and cast behavior, correcting lost narrowing in the pinned WGSL renderer |
| WebGPU scheduling | Use different matrix-vector tiles for small outputs and longer reductions. Other shapes and explicit tuning settings retain the reference policy |
| CPU scheduling | Use bounded maximum sizes for native CPU tiling and threading. Small runtime batches avoid worker wake-ups |
| Wasm scheduling | Use a [predefined kernel](#optional-kernels) with compensated summation for eligible standalone softmax outputs (PG-DIV-122). Store reused attention probabilities separately (PG-DIV-121). |
| Clang on x86-64 | Polygrad's two C runtime entry points share one typed kernel body. Keeping it out of line avoids duplicating the loop and changing strided loads into gathers in each wrapper (PG-DIV-120). |
| X86 arithmetic | The pinned renderer assembles FP32 results one lane at a time. Polygrad keeps four independent operations packed and uses at most one shuffle for lanes from the same register. Each operation still rounds separately (PG-DIV-123). |
| Wasm and X86 instruction order | When ordering independent instructions, Polygrad compares integer offsets and cast types numerically. Tinygrad compares their printed forms, which can place offset 12 before 2 (PG-DIV-138). |
| Scheduled updates | If a scheduled update references a pending transfer, assigning a new value keeps its destination. For example, changing the learning rate before running the update affects that step (PG-DIV-116). |

## Versioning

Newer releases read older portable bundles. A newer writer may use
features that require an updated reader. Check the release notes before
moving a file between package versions.

Python and JavaScript share the same core release line. Wrapper-only fixes may
increment only the affected package. Additive APIs and internal fixes preserve
existing binary interfaces. Binary and saved-model compatibility are checked
separately from package versions. Incompatible changes are identified in the
release notes.

Rebuild native consumers against the 0.9.0 headers for C ABI 110.
`PolyTensor` now holds the gradient, parameter flag and gradient state.
The Python and JavaScript bindings require ABI 110 and frontend revision 1.
Upgrade any custom shared library, Node addon or Wasm build with the bindings.
The [diagnostic schema](#read-an-error-from-c) stays at version 1.

## Building from source

Bare `make` builds the native static and shared libraries with a C11 compiler
and GNU Make. Python and Node are not required for this native build.

```bash
make

POLY_LIB=$PWD/build/libpolygrad.so PYTHONPATH=py python - <<'PY'
from polygrad import Tensor
print((Tensor([1, 2, 3]) * 2 + 1).numpy())
PY

cd js
npm install
node - <<'JS'
const { Tensor, disposeDefault } = require('.')
const y = new Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
disposeDefault()
JS
```

Build the standalone browser bundles from the repository root.

```bash
make wasm-pkg
cd js
npm run build:browser
```

Package builds regenerate binding glue from C headers and
`scripts/binding_rules.json`, requiring Python, Clang and `clang-format-14`.
Published packages include the glue. Installing them does not run the generator.

For portable Python wheels, run `make build-py-manylinux` from the host with
Apptainer installed. It builds from the staged release sdist, audits and tests
CPython 3.9-3.13 wheels, then stages them under `build/release/<version>/wheels/`.
It does not publish packages. Logs are under `build/manylinux/run.*/build.log`.

### Install the Linux C SDK

Install the Linux C SDK into a private prefix.

```bash
make install PREFIX="$HOME/.local"
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc examples/c/create_model.c $(pkg-config --cflags --libs polygrad) -o create_model
cc examples/c/run_model.c $(pkg-config --cflags --libs polygrad) -o run_model
LD_LIBRARY_PATH="$HOME/.local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./create_model model.pgb
LD_LIBRARY_PATH="$HOME/.local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./run_model model.pgb X86
```

This creates a two-element float32 model computing `x * 2`. The runner prints
`result: 2 4`. It is a separate fixture from the five-element `linear.pgb`
in the Python quickstart. Use `INTERP` instead of `X86` on other architectures.

The SDK includes public headers, static/shared libraries and `polygrad.pc`.
`PREFIX`, `DESTDIR`, `includedir` and `libdir` support staged packaging.
The shared library's SONAME uses the C ABI number, independently of the package
version. `make uninstall` with the same paths removes the installed SDK files.
For static Polygrad linkage, pass the installed `libpolygrad.a` followed by
`-lm -ldl` when linking. Its system libraries can remain dynamically linked.

`X86` runs on x86-64 without a runtime compiler. `INTERP` also needs none.
The ordinary `CPU` backend compiles kernels at runtime. Static linkage to
Polygrad does not remove that backend requirement or the system C/math libraries.
`make test-native-install` checks a clean build with Python and Node absent from
PATH, installed C/C++ headers, and external static/shared clients.

## Tests

`make test-readme` checks local links, runs the Python and Node examples,
parses JSON and checks shell syntax. It compares the gather example with
the clean v0.15.0 checkout at `references/tinygrad_latest` using `PARITY_PY`.
The download example requires `README_NETWORK=1` and `huggingface_hub`.
Browser examples are skipped in this command. Use `make test-readme-browser`
for the model and replay examples.

### Functional checks

```bash
make test
make test-parity
make test-py
make test-js-native
TMPDIR=$PWD/temp/cc_tmp EM_CACHE=$PWD/temp/emscripten-cache make test-js-wasm
make test-browser  # use an existing working DISPLAY
make test-browser-matrix
```

`test-all` runs the functional backend/frontend matrix. `test-browser` covers
real browser WebGPU. `test-browser-matrix` adds other browser executables.

```bash
BROWSER_MATRIX="chromium,firefox,old-chrome=chromium@/path/to/chrome" make test-browser-matrix
BROWSER_MATRIX_DEVICES="auto,interp" make test-browser-matrix
```

Browser specs are `chromium`, `firefox`, `webkit`, `chrome`, or
`label=engine@/absolute/path`.

### Release acceptance

Run the checks on the exact revision you intend to ship. The source
fingerprint includes all three READMEs because tests execute their examples.
See [functional checks](#functional-checks) for faster checks while editing.

```bash
make test-release-list  # inspect the gate list without running it
make test-release PYTHON=/path/to/test/python PARITY_PY=/path/to/parity/python \
  PYTHON_MIN=/path/to/python3.9 HF_PYTHON=/path/to/hf/python \
  SPECIAL_PYTHON=/path/to/scipy/python
```

Run `make test-semantic-invariants` to compare typed outputs, gradients and
JIT replay with independent NumPy results. Override `INVARIANT_SEED` to vary
the graphs and their inputs. Acceptance includes CPU, interpreter and CUDA,
with separate processes for fresh and cached compiler searches. It also
repeats the graph and extremum-gradient checks with GCC. Use
`make test-semantic-invariants INVARIANT_CC="gcc gcc-13"` to exercise
additional installed compilers locally.

This gate includes `make test-gc-stress`. To investigate an ownership failure
in another test, set `POLY_GC_STRESS=1` before creating the context. This
forces buffer collection at allocation safe points even when no tensor was
released. It preserves the allocation's temporary root and skips IR collection.
Add `POLY_CHECK_RESIDENCY=1` to check the ownership index against live roots.
Both checks are off by default and can increase test time.

Release acceptance runs each target in sequence. It covers sanitizers, backend and
frontend suites, browser/Qwen, Qwen3.5/gated-delta references, independent
special-function references, installed extension SDK, isolated package installs, interchange,
parity, reviewed analysis, fuzzing and performance checks. CUDA and browser
WebGPU are required. HIP, HCQ2/GETADDR, genuine multi-GPU and PYLITERAL are
[outside the release scope](https://github.com/polygrad/polygrad/blob/main/test/fixtures/release_scope.json). Optional
MSan/TSan/Fil-C and additional browser executables have separate targets.

#### Prepare the test environment

- Fetch pinned fixtures with `make fetch-llama-pretrained fetch-onnx-encoder
  HF_PYTHON=/path/to/hf/python`, or set `LLAMA_CHECKPOINT` and `ONNX_ENCODER_DIR`
  to existing copies. Preflight verifies their hashes. It does not download them.
- Use CPython 3.11 for `PYTHON` and `PARITY_PY` with the selected test dependencies.
  The source audit hashes depend on that version. `PYTHON` defaults to `PARITY_PY`.
- Set `PYTHON_MIN` to Python 3.9 for the minimum-version installation test.
- Point `HF_PYTHON` to an environment with Torch, Transformers, Hugging Face and
  ONNX Runtime. Use a SciPy environment for `SPECIAL_PYTHON`.
- Set `EMCC` and `NODE` for Wasm and extension SDK tests.
- Use an AVX2/FMA CPU for the native custom-kernel tests.
- Release preflight requires [NVRTC 12.8 or newer](#cuda-compiler-selection)
  for the CUDA checks.
- Release runs default to Clang for `CC`. The CPU renderer needs `__fp16` support.
  Use `CLANG_FORMAT=clang-format-14` and the reviewed `ANALYZER_CC=clang-14` version.
- Install `build` in `PYTHON` and `z3` in `PARITY_PY`. Provide writable caches,
  a display for the browser and the required model fixtures. Override `QWEN3_GGUF` for its local path.
- Set `BROWSER_TMPDIR` to a short writable path with at least 2 GiB free for Chromium
  profiles and model-transfer files (default `/tmp`). It is separate from
  compiler scratch space selected by `TMPDIR` / `POLY_TMPDIR`.

Preflight stops on missing prerequisites. The runner does not download model
fixtures, update baselines or approve debts. Individual package checks can use
the network.

Results go to a fresh `temp/release-*` directory or a new `RELEASE_DIR`.
`summary.json` records gate commands, exits, times and source/log/artifact hashes.
Individual test counts and skips remain in gate logs. Source changes fail the
run. Non-preflight failures do not stop later gates. Any failed gate makes the
final exit nonzero. Interruptions terminate child processes and mark remaining
gates unrun. This target never publishes packages.

For npm releases, run `make build-js-prebuild` on a Linux x64 host with
Apptainer, Node, its matching headers (`NODE_INCLUDE`) and a standalone
`node-gyp`. It builds the addon in the same manylinux image as the
Python wheels. Export the printed `POLYGRAD_PREBUILD_DIR` in the environment
running `make test-js-package-install` or `make test-release`. The directory
must be visible there. Packing verifies the addon and native source hashes.
Omitting that variable produces a source and Wasm package for development.

For npm publication, use the tarball from the successful
`test-js-package-install` run with the prebuild enabled. In the artifact
directory printed by the gate, run `sha256sum --check SHA256SUMS`. Stage
these exact bytes with the Python distributions. Before pushing a release,
test the staged packages with supported Node versions, installer defaults
and disabled scripts, both C compilers, the TypeScript examples, browsers
and downstream applications. Compare startup and training times with the
previous release under normal and single-core affinity. Recheck the
artifacts after publication using fresh registry installs. Running
`make publish-js` would rebuild the package from `js/`.

`make test-release-runner` tests orchestration without running acceptance.
`make analyze` is the raw zero-warning check. Release acceptance uses
`test-analyze-reviewed` with [source-bound reviews](https://github.com/polygrad/polygrad/blob/main/test/fixtures/analyzer_reviews.json).
New warnings, stale reviews, compiler errors and incomplete scans fail.

`test-symbolic-z3-supported` checks general integers and division.
`test-symbolic-z3-fixed` additionally checks strict fixed-width overflow semantics.
It remains a diagnostic outside release acceptance. See
[release scope](https://github.com/polygrad/polygrad/blob/main/test/fixtures/release_scope.json) for the outstanding case.
`test-symbolic-z3` runs all modes.

### Model and package checks

```bash
make test-release-gates                    # negative controls: missing HF dependencies / CUDA
make test-qwen3                            # requires POLY_QWEN3_GGUF or the default temp/ fixture
make test-vision                           # small CLIP/ViT/DINO reference, import and native/Wasm checks
POLY_TEST_FILTER=Vision make test-browser   # the same models on browser auto/INTERP/WebGPU
make HAS_CUDA=1 test-qwen3-cuda              # requires a working CUDA GPU, not a skipped test
make test-hf-e2e HF_PYTHON=/path/to/python  # requires huggingface_hub, transformers and torch
make test-release-packages                  # fresh sdist and npm native/fallback installations
```

HF tests can skip missing dependencies in ordinary runs. The strict target fails.
For offline fixtures, set `HF_HUB_CACHE`, `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`. Package checks verify installed library origins and
native-build failure with Wasm fallback. Node browser-export checks do not
replace real-browser execution.

`make fetch-llama-pretrained` downloads the pinned TinyStories Llama 2-style
fixture. `make test-llama-pretrained` compares logits, greedy choices and bundle
reload against Transformers. Set `LLAMA_TEST_DEVICES='cpu cuda'` to require both.
For Llama 3.2 1B, use `make test-llama32-pretrained` with
`LLAMA32_CHECKPOINT=/path/to/Llama-3.2-1B` and
`LLAMA32_TEST_DEVICES='cuda cpu'`. That target does not download weights or test
KV caching/bundle export. Float32 weights alone exceed 4 GB. Allow additional
host RAM/swap and device memory.

### Tinygrad compatibility

`make test-compat-tinygrad-tier1` compares the names, order, parameter kinds
and defaults of the [tested Python calls](https://github.com/polygrad/polygrad/blob/main/test/tinygrad_compat_cases.py).
It runs shared model programs to compare graphs, outputs, gradients,
optimizer updates and JIT replay. The report lists missing, differing and
Polygrad-only public Tensor members under `tensor_api`.

To reproduce the upstream CPU checks on a fresh Linux x86-64 checkout,
install Git, Clang 18, Make and uv. Use a clean copy of the pin.
The commands below assume `references/tinygrad_latest` does not yet exist.

```bash
git clone --branch v0.15.0 --depth 1 https://github.com/tinygrad/tinygrad.git references/tinygrad_latest
test "$(git -C references/tinygrad_latest rev-parse HEAD)" = c93099d08dd844e304a6aceeaf74ef57faa5d2ed
export UV_PYTHON_INSTALL_DIR="$PWD/references/.uv-python"
uv python install 3.11.12
uv venv --managed-python --python 3.11.12 references/.venv-tinygrad-py311
export PARITY_PY="$PWD/references/.venv-tinygrad-py311/bin/python"
uv pip install --python "$PARITY_PY" --extra-index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
uv pip install --python "$PARITY_PY" pytest==8.3.5 numpy==2.4.6 hypothesis==6.131.9 scipy==1.17.1 z3-solver==4.15.3.0
```

Each run executes both engines locally. Use a new output directory for
each run. No previous results are needed.

```bash
make test-upstream-runner PYTHON="$PARITY_PY"
run=$(mktemp -d)
make test-compat-tinygrad-upstream-ratchet UPSTREAM_COMPAT_DIR="$run/tensor"
make test-compat-tinygrad-ops UPSTREAM_COMPAT_DIR="$run/ops" \
  UPSTREAM_COMPAT_ARGS='--timeout 3600 --baseline scripts/tinygrad_upstream.json'
make test-compat-tinygrad-nn UPSTREAM_COMPAT_DIR="$run/nn"
```

The [reviewed checks](scripts/tinygrad_upstream.json) pin the environment,
source files and test membership. Every test must pass unless its name,
outcome and failure signature match a reviewed entry. A missing test,
changed failure or newly passing test requires review. Each local
`report.json` includes the individual results and collection errors.
The [runner](scripts/tinygrad_upstream.py) checks the source hashes before
adapting upstream helpers.

For individual files or pytest node IDs, use `test-compat-tinygrad-upstream`
with `UPSTREAM_COMPAT_TESTS`. It defaults to `test/runtime/test_ops.py`.
The separate `test-compat-tinygrad-dtype` diagnostic includes forced
emulation and requires a BF16-capable Clang.

To certify a migration, run `reference-migration-check`. It
requires source-wave audits and source-bound execution evidence. Open debts are
not approvals. Durable reviews live in `test/fixtures/migration/`.

#### Graph and debug comparisons

The CPU IR checks keep the stock comparison against the clean pin at
`references/tinygrad_latest`. For PG-DIV-135, Polygrad unpacks kernel
arguments in its C wrapper. The check requires an exact match before
packing and verifies that repacking reproduces the stock graph.
PG-DIV-067 separately covers fixed-width signed C arithmetic. All
values are checked against the original pin.

`make test-debug-parity` compares CPU square/SGD compiler events at levels
0/2/3/4/5/6 and scheduled, rewritten and linearized
graphs against pinned Tinygrad. It checks operations, arguments, dtypes and
node sharing, and verifies printed linearizer order against the returned sequence.
It does not require identical console text or runtime timing messages.

Entries labeled `kind: upstream_backport` identify fixes from newer tinygrad
commits, separately from Polygrad-specific policies. Their exact `upstream_commits`
must be included in a future pin, with affected parity and regression tests passing,
before closing the allowance. A version bump alone does not close it. The regression
tests remain afterward.

### Performance

`make test` runs only the C suite. `make test-browser` runs deterministic Wasm
performance snapshots after its browser tests. The serial release runner lists
the snapshot as a separate gate. Node-only `make test-js-wasm` needs no browser.

Snapshots cover five MLP/FFN workloads with default, explicitly enabled and
explicitly disabled kernel selection. They require Emscripten, the JS
dependencies, Playwright Chromium and Binaryen's `wasm-dis` (`WASM_DIS` overrides
its path).

Kernel hashes, decoded instruction counts, dispatches and frontend
crossings must match. Allocation counts cover exported allocation calls only.
The C suite separately checks internal LINEAR scratch allocation.

```bash
make test-wasm-performance-structure
make update-wasm-performance-structure  # review the fixture diff; not a timing approval
make bench-wasm-qualify BENCH_WASM_BASELINE=evidence/baseline/polygrad.sync.js
make bench-wasm-regression BENCH_WASM_BASELINE=evidence/baseline/polygrad.sync.js
make bench-jax-js-browser-model-wasm BENCH_JAX_JS_EXTRA='--kernel-qualify --pipeline whole --kernels'
```

#### Interpret the timing controls

Use a separately built, frozen baseline inside the checkout (a symlink is fine).
Qualification requires same-build equivalence within 5% and detection of actual
kernel/host work added by the harness. Ten balanced fresh-page pairs per control
are fixed before running. A failed control exits 2. `bench-wasm-regression`
runs qualification first and stops if it fails, before comparing the candidate.
Reports retain individual samples, bundle/harness hashes and machine conditions.

The report uses the mean timed-call duration per page. Compare builds
within the same run. Older reports used medians. With ten pairs and the
correction across fifteen comparisons, the interval spans the smallest
and largest ratios. One outlier can prevent a pass. A failed control
leaves whole-call performance unresolved.

`--kernel-qualify` checks the measuring method on a single bundle.
Twenty fresh pages alternate identical code with real extra work. This
measures individual dispatches on hot buffers and the full dispatch
sequence for stateless FFN workloads. Inputs, outputs and the JIT stay
alive between dispatches without new runtime allocations.

Kernel hashes and output bits must match. Reports include every block,
execution counts and one aggregate ratio per page. An unresolved control
exits 2. Measure whole-call costs separately for runtime, frontend and
build changes even when kernels match.

#### Choose a performance check

| Check | Role |
| --- | --- |
| `test-wasm-performance-structure` | Deterministic browser/Wasm regression check. Fixture changes require review. |
| `bench-wasm-regression` | Frozen-build browser comparison, blocked until its timing controls qualify. |
| `test-release-c-performance`, `test-release-py-performance` | Existing paired native release checks. |
| [`bench-renderers`](bench/README.md) | Compare Clang, direct X86 and Wasm kernels with a separate Tinygrad checkout. The report identifies any benchmark-only Wasm export renaming. |
| `bench-smoke-regression`, `bench-ratios`, `bench-compare` | Local diagnostics. Historical numbers are not browser release evidence. |
| `test-bench-wasm` | Tests the benchmark harness. |

Browser model, stage and WebGPU profiles share the model benchmark.
Use separate checkouts for concurrent builds to avoid overwriting bundles.

```bash
make bench-local-baseline
make bench-smoke-regression
make bench-ratios
```

Absolute smoke baselines are machine-specific and stored under ignored paths.
Compare Python eager execution, training, JIT readback and NumPy copies in pairs.

```bash
make bench-py-eager PY_PERF_BASELINE=/path/to/baseline/venv/bin/python
```

Use an idle machine and matching Python/NumPy versions. Nine alternating
candidate/baseline pairs retain all samples without retries. Every workload must
meet its 1.02 median ratio limit. Numerical results and library origins are checked.
The report is `temp/python-eager-performance.json`.

Run `make bench-optimizer-scaling OPTIMIZER_BASELINE=HEAD` before committing
changes to graph traversal, autograd or realization. It builds both CPU
libraries from source and times eager SGD and Adam separately with 16 and
96 parameter tensors. Omit the baseline to compare against 0.8.2. The
corresponding commit must be in the local Git history.

Release checks also include 256 tensors. Run the same sizes locally with
`make bench-optimizer-scaling OPTIMIZER_PARAMS="16 96 256"`. Each process
warms up for three steps and times the next three. For every optimizer
and size, the median candidate/baseline step ratio across six alternating
pairs must be at most 1.05. The report also flags slower first steps,
backward passes and full training iterations. The first step can reuse
cached kernels. Find the local results in `temp/optimizer-scaling.json`.

Deep residual stacks can amplify small rounding differences between
builds. A separate untimed run checks that both builds start with identical
inputs and weights. At each step NumPy recomputes the backward pass in
FP64 from that build's pre-step weights and maintains its own Adam moments.
The maximum absolute error in any update must stay at or below 0.0001,
and the L2 norm of the error must stay within 0.02% of the reference
update norm. All six timed runs must match the verified final parameter
bytes for their build.

For opt-in CPU tile selection, `make bench-cpu-tiles` accepts
`CPU_TILE_BENCH_ARGS='--baseline /path/to/baseline/build/libpolygrad.so --candidate /path/to/candidate/build/libpolygrad.so --output /path/to/results.json'`.
Before timing, the harness tries the baseline, candidate and benchmark checkouts'
`py` directories in order and selects the first that loads both libraries.
Use `--pythonpath /path/to/common/py` to select the shared bindings explicitly. Repeat with `--layout nk`
for transposed weights and `--threads 8` for worker coverage. This diagnostic
checks values, alternates process order and includes small cases and previous
tile shapes as controls.

Release acceptance creates its own isolated, hash-pinned 0.7.1 baseline install,
requiring PyPI access for dependencies. `PY_PERF_BASELINE_SDIST` can supply that
exact source archive locally. Evidence is under `python-performance/`.
The C gate separately builds the pinned 0.7.1 release tag and current source
with matching flags and nine alternating pairs. That checkpoint must exist locally.
Reports flag high load and record affinity. All samples count toward the
result. Measure large models and Model API workloads separately.

#### Linear algebra benchmarks

[Compare CPU QR, SVD, eigh and pinv](https://github.com/polygrad/polygrad/blob/main/bench/bench_linalg.py) on fresh NumPy
inputs with synchronous readback. Use `--section spectral` for the two
extensions with a common rank threshold across frameworks. Use
`--section gradients` for polar-factor and pseudoinverse derivatives,
including rotated matrices and nonzero discarded singular values.
Run one framework per process, for example
`PYTHONPATH=py python bench/bench_linalg.py polygrad`.

Use `--section functional` for `det`, `inv`, `eigvalsh` and `svdvals` in
float32 and float64. The report includes input hashes, output dtypes and
errors against float64 NumPy. Compare `polygrad` with `polygrad-model` to
measure the effect of capturing a graph once and reusing it for new inputs
of the same shape. First-call times are reported separately.

Add `--section eager` to measure graph construction and joint realization
separately on resident inputs. This Polygrad diagnostic includes least
squares and records per-sample kernel launches, numerical errors and a
digest of each case’s output arrays. Readback is outside the timer.

### Browser performance comparisons

For Wasm performance changes, compare against a frozen browser bundle built in
a separate checkout with the same toolchain.

```bash
make bench-wasm-regression BENCH_WASM_BASELINE=temp/old-checkout/js/dist/polygrad.sync.js
```

The command first compares identical copies of the baseline to check
measurement noise. If the controls pass, the benchmark compares the
candidate and baseline on balanced pairs of fresh browser pages.
Both run Polygrad. Use the previous release and a known fast historical
revision as baselines when investigating a slowdown.

The default slowdown budget is 10%. Set `BENCH_WASM_MAX_SLOWDOWN`
to change it. A regression exits 1 and an inconclusive comparison exits 2.
Setup errors and incorrect results also fail the command. Reports under
`temp/performance/` include samples, bundle and kernel hashes and browser
identity. Keep all runs when interpreting the result.

The same workloads can compare WebGPU, including completed output readback.

```bash
make bench-jax-js-browser-model-webgpu BENCH_JAX_JS_EXTRA='--paired --rounds 4 --baseline temp/old-checkout/js/dist/polygrad.async.js'
```

WebGPU reports include shader sources, dispatch and submission counts,
and GPU pass timestamps from separate diagnostic calls. Use whole-call
latency to include host work and gaps between passes. The browser test
launcher fails if the requested backend cannot initialize.

Use `--pipeline whole --baseline-pipeline staged` to compare one whole-function
JIT with separate stage JITs in ABBA order. `--pipeline captured-stages` is a
In the WebGPU diagnostic, Polygrad captures the original materialization boundaries
in one JIT while jax-js stays staged as a control. Check saved shader/grid identities
before attributing differences to batching. `--no-profile-timestamps` records
host events without adding GPU queries. Neither profile mode instruments the
ordinary latency samples.

## Repository

| Path | Purpose |
|---|---|
| `src/` | C core, compiler, schedulers, runtimes, backends |
| `py/` | Python frontend |
| `js/` | Node, WASM, and browser frontend |
| `r/` | Unmaintained R prototype, incompatible with the current C API and excluded from release validation |
| `test/` | C tests |

## License

MIT
