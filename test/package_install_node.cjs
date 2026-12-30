'use strict'

const assert = require('node:assert/strict')
const path = require('node:path')
const { createHash } = require('node:crypto')
const { readFileSync } = require('node:fs')
const { createRequire } = require('node:module')
const local = createRequire(path.join(process.cwd(), 'package.json'))
const resolved = local.resolve('polygrad')
const relative = path.relative(path.join(process.cwd(), 'node_modules', 'polygrad'), resolved)
assert(!relative.startsWith('..') && !path.isAbsolute(relative), resolved)
const pg = local('polygrad')
const expected = process.argv[2]
const rt = pg.create({ device: 'cpu' })
assert.equal(rt.core, expected)
assert.equal(rt.optim, rt.nn.optim)
assert.equal(pg.linalg.det(new rt.Tensor([[0, 3], [2, 1]])).item(), -6)
assert.deepEqual(Array.from(rt.linalg.svdvals(new rt.Tensor([[3, 0], [0, 4]])).toArray()), [4, 3])
assert.deepEqual(Array.from(new rt.Tensor([1, 2, 3]).mul(2).toArray()), [2, 4, 6])
const model = rt.models.Sequential({
  input: { name: 'x', shape: [1], dtype: 'float32' },
  layers: [{ name: 'copy', type: 'identity' }], output: 'prediction'
})
const bytes = model.saveBundle({ includeOptimizer: false })
model.dispose()
const restored = rt.Model.fromBundle(bytes)
rt.clearScheduleCache()
rt.collect()
assert.deepEqual(Array.from(restored.forward({ x: new Float32Array([7]) }).prediction), [7])
restored.dispose()
const Tensor = rt.Tensor
assert.throws(() => new Tensor(new Float32Array(4), {shape: [2, 2]}), /unsupported.*shape/)
assert.deepEqual(new Tensor(new Float32Array(4)).reshape(2, 2).shape, [2, 2])
const { LOOP, WEAK } = rt.uop.AxisType
for (const [axis, convert] of [[LOOP, false], [LOOP, true], [WEAK, false], [WEAK, true]]) {
  const input = new Tensor([11, 22, 33, 44], {dtype: 'int32'})
  const output = Tensor.empty(4, {dtype: 'float32'})
  const result = output.customKernel(input, (out, value) => {
    const i = rt.uop.range(4, 0, axis)
    const item = value.index(i)
    return out.index(i).store(convert ? item.cast('float32') : item).end(i).sink(
      new rt.uop.KernelInfo('package_store')
    )
  })[0]
  try {
    if (axis === WEAK && !convert) assert.throws(() => result.toArray())
    else assert.deepEqual(Array.from(result.toArray()), [11, 22, 33, 44])
  } finally {
    result.dispose(); output.dispose(); input.dispose()
  }
}

// A correct prediction can still carry the unused training data in the bundle.
const x = Tensor.empty([1]), scale = new Tensor(Float32Array.of(2))
const samples = Float32Array.from({ length: 19 }, (_, i) => i)
const history = new Tensor(samples)
const child = rt.Model.fromCallable(({ x }) => ({ fit: x.add(history), serve: x.mul(scale) }),
  { inputs: { x }, params: { history, scale } })
const parent = rt.Model.fromCallable(({ x }) => child.forward({ x }).serve, { inputs: { x } })
child.dispose()
const payload = parent.save()
parent.dispose()
assert(!Buffer.from(payload).includes(Buffer.from(samples.buffer)))
const predictor = rt.Model.load(payload)
assert.deepEqual([...predictor.forward({ x: Float32Array.of(3) }).output], [6])
assert.deepEqual(predictor.bindings().map(b => b.name).sort(), ['__model.0', 'output', 'x'])
assert.throws(() => predictor.forward({ x: Int32Array.of(3) }))
const cause = predictor.lastError()
predictor.dispose()
assert(cause.code && cause.message.includes('float32'))
scale.square().sum().backward()
assert.equal(scale.grad.item(), 4)

const cell = new rt.nn.LSTMCell(2, 2, {bias: false})
cell.weightIh = Tensor.zeros(8, 2)
cell.weightHh = Tensor.zeros(8, 2)
const [h, c] = cell.call(Tensor.ones(1, 2), [Tensor.zeros(1, 2), Tensor.ones(1, 2)])
assert.deepEqual(Array.from(c.toArray()), [.5, .5])
const hidden = Array.from(h.toArray())
assert.equal(hidden.length, 2)
assert(hidden.every(v => Math.abs(v - .23105858) < 1e-6))
const parameter = new Tensor([1, 2, 3, 4], {dtype: 'float32'}).reshape(2, 2)
const optimizer = new rt.nn.optim.Muon([parameter], {lr: .1, nsSteps: 2})
rt.Context({ TRAINING: 1 }, () => {
  for (let i = 0; i < 2; i++) {
    parameter._grad = new Tensor([.1, -.2, .3, -.4]).reshape(2, 2)
    optimizer.step()
  }
  const expectedValues = [1.03743243, 2.11009645, 2.77558279, 4.05183554]
  const actual = Array.from(parameter.toArray())
  assert.equal(actual.length, expectedValues.length)
  assert(actual.every((v, i) => Math.abs(v - expectedValues[i]) < 2e-5))
})
assert.equal(rt.TRAINING.value, false)
rt.dispose()
const library = path.resolve('node_modules/polygrad',
  expected === 'native' ? 'build/Release/polygrad_napi.node' : 'wasm/core.sync.js')
assert(require.cache[library], library)
const sha256 = createHash('sha256').update(readFileSync(library)).digest('hex')
console.log(JSON.stringify({ package: resolved, core: expected, library, sha256, capture: true,
  backward: true, tensor: true, modelBundle: true, lstm: true, muon: true, cacheClear: true }))
