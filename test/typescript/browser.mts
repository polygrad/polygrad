import { create, Tensor } from "polygrad"
import { createAsync } from "polygrad/async"
const x: Tensor = create({core: "wasm"}).Tensor.ones([1, 3])
const gpu = create({core: "wasm", device: "webgpu"})
await gpu.dispose()
const rt = await createAsync({device: "webgpu"})
const enabled: boolean = await rt.ContextAsync({TRAINING: true}, async () => rt.TRAINING.value)
rt.beam = 0
const r: Tensor = rt.Tensor.eye(2).qr({mode: "r"})
const joined: Tensor = rt.Tensor.cat(r, r, 1)
const stacked: Tensor = rt.Tensor.stack([r, r], {dim: 1})
const logProbabilities: Tensor = r.logSoftmax(-1, "float32")
const captured = await rt.Model.fromTensors({inputs: {r}, outputs: {logProbabilities}})
const program: Uint8Array = await captured.exportProgramAsync()
const authored = await rt.Model.fromCallableAsync({forward: ({r}) => r.relu()}, {inputs: {r}})
// @ts-expect-error a captured browser model cannot save to a filesystem path
captured.save("model.pgb")
// @ts-expect-error the async factory still requires a synchronous author
rt.Model.fromCallableAsync(async () => r, {inputs: {r}})
const out = await rt.Model.load(new Uint8Array(4)).forwardAsync({x})
const prediction: (number | bigint)[] = [...out.prediction]
declare const bytes: ArrayBuffer
await rt.Model.fromHFAsync(bytes, [new Blob([bytes]), new URL("https://example.org/model.safetensors")],
                           {signal: new AbortController().signal})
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
