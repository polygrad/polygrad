import pg = require("polygrad")
import asyncPg = require("polygrad/async")

const runtime = pg.create({ core: "native", device: "cpu" })
const x: pg.Tensor = new runtime.Tensor([[1, 2]], { dtype: "float32" })
const weight = runtime.Tensor.ones(2, 1)
const activation: pg.Tensor = x.matmul(weight).relu().softmax(-1, "float32")
const values: pg.NumericArray = activation.toArray()
const asyncRuntime: Promise<pg.Runtime> = asyncPg.create({ core: "wasm" })
const layer = new runtime.nn.Linear(2, 1)
const loss = layer.call(x).square().mean()
const [grad] = loss.gradient(layer.weight)
const model = runtime.Model.load("model.pgb")
const cause = model.lastError()
if (cause) console.log(cause.message, cause.code, cause.phase, cause.diagnostic.outcome)
const output: pg.NumericArray = model.forward({ x: new Float32Array(2) }).prediction
const net = { forward({x}: {x: pg.Tensor}) { return {prediction: x.mul(3).add(2)} } }
const trained: pg.Model = new pg.Model(net, {
  inputs: {x: pg.Tensor.empty(1, 2)}, targets: {y: pg.Tensor.empty(1, 2)},
  loss: (outputs, {y}) => outputs.prediction.sub(y).square().mean()
})
new runtime.Model({
  weight,
  forward({x}) { return x.matmul(this.weight) }
}, {inputs: {x}})
// @ts-expect-error the author has no bias field
new runtime.Model({weight, forward({x}) { return x.matmul(this.weight).add(this.bias) }}, {inputs: {x}})
const program: Uint8Array = trained.exportProgram()
const ir: Uint8Array = trained.exportIR()
const spec = {inputs: {x}, outputs: net.forward({x})}
const direct: pg.Model = new runtime.Model(spec)
const pending: Promise<pg.Model> = runtime.Model.fromTensors(spec)
const objective: Promise<pg.Model> = runtime.Model.fromTensors({inputs: {x}, losses: x.mean()})
declare const pos: pg.UOp
new runtime.Model(({x, pos}) => x.add(new runtime.Tensor(pos)), {inputs: {x}, controls: {pos}})
// @ts-expect-error integer controls are restricted to inference
new runtime.Model(net, {inputs: {x}, controls: {pos}, loss: () => x.mean()})
// @ts-expect-error the loss receives the author's named outputs
new runtime.Model(net, {inputs: {x}, loss: out => out.missing.mean()})
// @ts-expect-error fromTensors always returns a promise, including on native CPU
runtime.Model.fromTensors(spec).forward({x})
// @ts-expect-error the author runs synchronously during capture
new pg.Model(async ({x}: {x: pg.Tensor}) => x, {inputs: {x}})
// @ts-expect-error use Model.load to read bytes
new pg.Model(program)
// @ts-expect-error a Tensor specification needs outputs or losses
new pg.Model({inputs: {x}})
// @ts-expect-error Tensor capture takes Tensors, not the arrays used for inference
pg.Model.fromTensors({inputs: {x: [1, 2]}, outputs: {x}})
// @ts-expect-error invalid dtype
x.cast("unknown")
// @ts-expect-error indices must be a Tensor
x.gather(0, [0])
// @ts-expect-error the async entry point returns a Promise
asyncPg.create().Tensor
// @ts-expect-error no unknown backend
pg.create({ core: "gpu" })
const [pooled, indices] = x.maxPool2d(2, {returnIndices:true})
const unpooled: pg.Tensor = pooled.max_unpool2d(indices)
const trainingLosses: number[] = model.fit({x}, {optimizer: "adam", epochs: 2})
const source: pg.UOp | undefined = x.uop.src[0]
// @ts-expect-error multi-device sharding is unsupported in JS
x.shard_(["cpu", "cuda"], 0)
const sourceShape: pg.Shape = runtime.uop.shape(x.uop)

const ns: pg.Tensor = x.newtonSchulz(3, [1.5, -0.5])
const nsAlias: pg.Tensor = x.newton_schulz(0, new Float64Array(), 0)
const svd: [pg.Tensor, pg.Tensor, pg.Tensor] = x.svd(false)
const factors: typeof svd = runtime.linalg.lu(x)
const reduced: typeof svd = pg.linalg.svd(x, false)
const functionalR: pg.Tensor = runtime.linalg.qr(x, {mode: "r", stable: true})
const functionalPair: [pg.Tensor, pg.Tensor] = pg.linalg.qr(x)
const logDet: typeof functionalPair = runtime.linalg.slogdet(x)
const norm: pg.Tensor = pg.linalg.matrix_norm(x, "nuc", [0, 1], true)
const rank: pg.Tensor = runtime.linalg.matrixRank(x, {hermitian: true, rtol: 1e-5})
const optim: typeof pg.nn.optim = runtime.optim
const optimizerFactory: typeof runtime.nn.Adam = pg.optim.Adam
// @ts-expect-error R-only mode returns one tensor.
const badPair: typeof functionalPair = runtime.linalg.qr(x, "r")
// @ts-expect-error A matrix norm must select two dimensions.
pg.linalg.matrixNorm(x, "fro", [0])
// @ts-expect-error SVD returns three tensors
const svdPair: [pg.Tensor, pg.Tensor] = x.svd()
const eigenpair: [pg.Tensor, pg.Tensor] = x.eigh("U")
const pseudo: pg.Tensor = x.pinv(1e-4)
const solution: pg.Tensor = x.lstsq(x, 1e-4)
// @ts-expect-error Only the lower or upper triangle is selectable
x.eigh("both")
const qrDefault: [pg.Tensor, pg.Tensor] = x.qr()
const qrComplete: [pg.Tensor, pg.Tensor] = x.qr("complete")
const qrReduced: [pg.Tensor, pg.Tensor] = x.qr({mode: "reduced"})
const rOnly: pg.Tensor = x.qr("r")
const rFromOptions: pg.Tensor = x.qr({mode: "r"})
const qrStable: [pg.Tensor, pg.Tensor] = x.qr({stable: true})
const rStable: pg.Tensor = x.qr({mode: "r", stable: true})
declare const mode: "r" | "reduced"
const qrResult: pg.Tensor | [pg.Tensor, pg.Tensor] = x.qr({mode})
const qrByName: pg.Tensor | [pg.Tensor, pg.Tensor] = x.qr(mode)
// @ts-expect-error a dynamic mode can return a pair
const single: pg.Tensor = x.qr(mode)
// @ts-expect-error R-only mode does not produce a pair
const pair: [pg.Tensor, pg.Tensor] = x.qr("r")
// @ts-expect-error unsupported QR mode
x.qr({mode: "raw"})

for (const key of ["debug", "maxKernelBuffers", "transcendental", "beam", "beamCompare", "ignoreBeamCache", "noopt"] as const) {
  const saved: number = runtime[key]
  runtime[key] = saved
}
// @ts-expect-error compiler switches require integer values
runtime.noopt = true

declare const addon: pg.NativeExtension
const loading: Promise<pg.Extension> = runtime.loadExtension(addon)
loading.then(async author => {
  const outputs: pg.Tensor[] = author.build([x, x, x], [0])
  author.build()
  // @ts-expect-error extension inputs must be Tensors
  author.build([values])
  // @ts-expect-error scalar arguments must be numbers
  author.build([x], ["0"])
  // @ts-expect-error stateless authors have no methods
  author.methods.example_live()
  if (author.methods) {
    // @ts-expect-error the manifest determines the result type
    const count: number = author.methods.example_live()
  }
  await author.dispose()
})
// @ts-expect-error load an addon or Wasm source, not a path
runtime.loadExtension("author.node")

const { TRAINING, Context, ContextAsync } = runtime
const kept: pg.Tensor = runtime.Tensor.tidy(keep => keep(x.square()))
const value: Promise<number | bigint> = runtime.Tensor.tidyAsync(async () => loss.itemAsync())
// @ts-expect-error asynchronous callbacks require tidyAsync
runtime.Tensor.tidy(async () => loss)
// @ts-expect-error keep accepts only tensors
runtime.Tensor.tidy(keep => keep(1))
const key: "TRAINING" = TRAINING.key
TRAINING.value = 1
const trainingMode: boolean = runtime.Tensor.training
runtime.Tensor.training = false
const opt = new runtime.nn.SGD(runtime.nn.getParameters(layer), {lr: 0.01})
const cost: pg.Tensor = Context({TRAINING: true}, () => {
  opt.zeroGrad()
  loss.backward()
  opt.step()
  return loss
})
const next: Promise<boolean> = ContextAsync({TRAINING: 1}, async () => {
  await opt.stepAsync()
  return TRAINING.value
})
// @ts-expect-error promises require ContextAsync
Context({TRAINING: true}, async () => loss)
// @ts-expect-error compiler settings are outside this scope
Context({BEAM: 1}, () => false)
// @ts-expect-error the mode is a boolean or 0/1
TRAINING.value = "false"
new runtime.Tensor([1, 2], {isParam: false})
new runtime.Tensor([1, 2], {is_param: false})
// @ts-expect-error use reshape after construction
new runtime.Tensor([1, 2], {shape: [1, 2]})
const cell = new runtime.nn.LSTMCell(2, 2, {bias: false})
const [hidden, cellState] = cell.call(x)
cell.call(x, [hidden, cellState])
const conv = new runtime.nn.Conv1d(2, 4, 3)
runtime.nn.ConvTranspose1d(4, 2, 3)
new runtime.nn.BatchNorm3d(2)
new runtime.nn.BatchNorm2d(2).calcStats(x)
const [delta, finalState] = runtime.nn.gatedDeltaRule(x, x, x, x, x)
const muon = new runtime.nn.optim.Muon([weight], {lr: 0.1})
const group = new runtime.optim.OptimizerGroup(muon, opt)
const step: Promise<void> = group.stepAsync()
const base: typeof runtime.nn.Optimizer = runtime.optim.Optimizer
