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
const output: pg.NumericArray = model.forward({ x: new Float32Array(2) }).prediction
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
