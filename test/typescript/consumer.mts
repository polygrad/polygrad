import pg, { Tensor, createAsync, type Runtime } from "polygrad"
import lazy, { create as asyncCreate } from "polygrad/async"
import { create, Model } from "polygrad/browser"
import { createAsync as browser } from "polygrad/browser/async"
import { createAsync as direct } from "polygrad/dist/polygrad.async.mjs"
import { Tensor as browserTensor } from "polygrad/dist/polygrad.sync.mjs"

const sync: Runtime = pg.create({device: "cpu"})
const tensor: Tensor = Tensor.arange(4).reshape(2, 2).add(1)
const rt = await createAsync({core: "wasm", device: "webgpu", webgpuSubmissionPolicy: "batched-reuse"})
await rt.Tensor.ones(2, 2).sum().itemAsync()
await lazy.create({core:"native"})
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
