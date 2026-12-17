import pg, { Tensor, createAsync, type Runtime } from "polygrad"
import lazy, { TRAINING as lazyMode, create as asyncCreate, type Extension, type NativeExtension } from "polygrad/async"
import { create, Model } from "polygrad/browser"
import { createAsync as browser } from "polygrad/browser/async"
import { createAsync as direct } from "polygrad/dist/polygrad.async.mjs"
import { Tensor as browserTensor } from "polygrad/dist/polygrad.sync.mjs"

const sync: Runtime = pg.create({device: "cpu"})
const tensor: Tensor = sync.Tensor.arange(4).reshape(2, 2).add(1)
const authored = new sync.Model(({x}) => x.mul(3), {
  inputs: {x: tensor}, targets: {y: sync.Tensor.empty(2, 2)},
  loss: (out, {y}) => out.sub(y).square().mean()
})
const bytes: Uint8Array = await authored.exportProgramAsync()
const restored = sync.Model.fromProgram(bytes, authored.exportWeights())
sync.Model.fromCallable(({x}) => ({prediction: x.relu()}), {inputs: {x: tensor}})
new sync.Model({format: "poly.modeldef@1", type: "sequential",
  input: {name: "x", shape: [1, 2]}, layers: [{type: "linear", out_features: 2}]})
// @ts-expect-error callable authors receive a named input object
sync.Model.fromCallable((x: Tensor) => x.relu(), {inputs: {x: tensor}})
const fill: Tensor = tensor.constLike(3n, "int32")
Tensor.einsum("ij,jk->ik", tensor, tensor, {dtype: "float64"})
Tensor.einsum("ij->i", [fill], {dtype: "int32"})
// @ts-expect-error invalid accumulation dtype
Tensor.einsum("ij->i", tensor, {dtype: "double64"})
const rt = await createAsync({core: "wasm", device: "webgpu", webgpuSubmissionPolicy: "batched-reuse"})
await rt.Tensor.ones(2, 2).sum().itemAsync()
declare const addon: NativeExtension
const nativeAuthor: Extension = await (await lazy.create({core:"native"})).loadExtension(addon)
await nativeAuthor.dispose()
await asyncCreate()
await browser({core:"wasm", device:"webgpu"})
await direct({device:"cpu"})
create({device:"interp"}).dispose()
await browserTensor.zeros(2).realizeAsync()
Model.load(new Uint8Array(4))
// @ts-expect-error browser bundles do not accept native
create({core:"native"})
// @ts-expect-error browser inputs are binary
Model.load("model.pgb")
// @ts-expect-error async-only ESM has no Tensor export
import { Tensor as missing } from "polygrad/async"

interface ExampleMethods {
  example_static_dim(value: Tensor, axis: number): number
}
// @ts-expect-error a method table contains callable signatures
rt.loadExtension<{example_static_dim: number}>(new Uint8Array(8))
const author = await rt.loadExtension<ExampleMethods>(new Uint8Array(8))
if (author.methods) {
  const dim: number = author.methods.example_static_dim(tensor, 0)
  // @ts-expect-error method arguments follow the supplied manifest types
  author.methods.example_static_dim(1, 0)
  // @ts-expect-error the method table is frozen
  author.methods.example_static_dim = () => 1
}
await author.dispose()

import { TRAINING, Context, ContextAsync } from "polygrad"
const enabled: boolean = Context({ TRAINING: 1 }, () => TRAINING.value)
const restoredTraining: boolean = await ContextAsync({ TRAINING: false }, async () => Tensor.training)
const configured: pg.Model = authored.setOptimizer("adam").setLearningRate(0.01)
const groups = [{params: ["weight"], lr: .02, weight_decay: .01}]
const grouped: pg.Model = await configured.setOptimizerGroupsAsync(groups)
grouped.setOptimizerGroups(groups).resetTransient()
const bounds: [number, number][] = grouped.bindings()[0].shapeBounds
const objectives: (string | null)[] = grouped.entrypoints().map(e => e.objective)
const data: pg.NumericArray = (await grouped.paramsAsync())[0][2]
const description: string = grouped.summary()
grouped.setDeviceMap({encoder: "CPU"}).place("CPU")
const plan = pg.Model.planHF(["model.safetensors"])
const checkpoint = pg.Model.fromHF(bytes, [bytes])
const incremental: pg.Model = await pg.Model.fromHFAsync("{}", [
  ...plan.files, { size: 128, read: async (start, length) => bytes.slice(start, start + length) }
])
// @ts-expect-error synchronous checkpoint loading requires bytes
pg.Model.fromHF("{}", ["model.safetensors"])
// @ts-expect-error group membership uses parameter names
configured.setOptimizerGroups([{params: [tensor]}])
