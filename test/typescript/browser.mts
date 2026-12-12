import { create, Tensor } from "polygrad"
import { createAsync } from "polygrad/async"
const x: Tensor = create({core: "wasm"}).Tensor.ones([1, 3])
const rt = await createAsync({device: "webgpu"})
rt.beam = 0
const r: Tensor = rt.Tensor.eye(2).qr({mode: "r"})
const logProbabilities: Tensor = r.logSoftmax(-1, "float32")
const out = await rt.Model.load(new Uint8Array(4)).forwardAsync({x})
await rt.dispose()
// @ts-expect-error browser condition must select Wasm
create({core: "native"})
// @ts-expect-error browser ESM exports named factories only
import pg from "polygrad"
