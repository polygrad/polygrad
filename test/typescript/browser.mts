import { create, Tensor } from "polygrad"
import { createAsync } from "polygrad/async"
const x: Tensor = create({core: "wasm"}).Tensor.ones([1, 3])
const rt = await createAsync({device: "webgpu"})
rt.beam = 0
const r: Tensor = rt.Tensor.eye(2).qr({mode: "r"})
const logProbabilities: Tensor = r.logSoftmax(-1, "float32")
const out = await rt.Model.load(new Uint8Array(4)).forwardAsync({x})
declare const bytes: ArrayBuffer
const author = await rt.loadExtension(await WebAssembly.compile(bytes))
const gradient: Tensor = author.build([r, r, r], [0])[1]
await author.dispose()
await (await create().loadExtension(bytes)).dispose()
declare const native: import("polygrad").NativeExtension
// @ts-expect-error browser runtimes accept only Wasm sources
rt.loadExtension(native)
// @ts-expect-error wait for compilation before loading the module
rt.loadExtension(WebAssembly.compile(bytes))
await rt.dispose()
// @ts-expect-error browser condition must select Wasm
create({core: "native"})
// @ts-expect-error browser ESM exports named factories only
import pg from "polygrad"
