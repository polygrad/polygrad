'use strict'

const assert = require('assert')
const polygrad = require('..')

async function collectUntil(pg, predicate) {
  for (let i = 0; i < 100; i++) {
    global.gc()
    await new Promise(resolve => setImmediate(resolve))
    pg.collect()
    const stats = pg.stats().coreStats
    if (predicate(stats)) return stats
  }
  return pg.stats().coreStats
}

function gradientRetry(pg) {
  const T = pg.Tensor
  const t = values => new T(values, {dtype:'float32'})
  const w = t([10, 20]), y = t([3, 4])
  const a = t([1, 2, 3, 4]).realize(), b = t([5, 6, 7, 8]).realize()
  let calls = 0
  const [x] = T.empty([2], {dtype:'float32'}).customKernel(w, {
    fxn(dst, src) {
      const i = pg.uop.range(2, 0)
      return dst.index(i).store(src.index(i)).end(i).sink({arg:new pg.uop.KernelInfo('gc_grad')})
    },
    gradFxn(g) {
      pg.collect()
      if (++calls === 1) throw Error('callback failure')
      return [null, g]
    }
  })
  for (const [z, multiplier] of [[a, x], [b, y]]) {
    const slice = {start:0, stop:2}, view = z.getitem(slice), value = view.mul(multiplier)
    view.assign(value)
    value.dispose()
    z.setitem(slice, view)
  }
  const loss = a.square().sum().add(b.square().sum())
  // Avoid capturing loss, w, y in the lexical scope shared with the registered gradFxn.
  assert.throws(loss.gradient.bind(loss, w, y), /callback failure/)
  pg.collect()
  const [dy, dw] = loss.gradient(y, w)
  pg.collect()
  assert.strictEqual(calls, 2)
  assert.deepStrictEqual(Array.from(dy.toArray()), [150, 288])
  assert.deepStrictEqual(Array.from(dw.toArray()), [20, 160])
  assert.strictEqual(loss.item(), 2639)
}

async function main() {
  if (typeof global.gc !== 'function') throw new Error('test_gc.js requires --expose-gc')
  const core = process.argv[2] || 'native'
  const pg = await polygrad.create({ core })
  try {
    const before = pg.stats().coreStats
    // Let finalizers retire the failed and successful graphs between rounds.
    const ownership = s => [s.tensorRecords, s.bufferEntries, s.bufferOwnedBytes]
    for (let round = 0; round < 3; round++) {
      gradientRetry(pg)
      pg.clearCaches()
      const after = await collectUntil(pg, s => s.tensorRecords === before.tensorRecords &&
        s.bufferEntries === before.bufferEntries && s.bufferOwnedBytes === before.bufferOwnedBytes)
      assert.deepStrictEqual(ownership(after), ownership(before))
    }
    ;(() => { pg.Tensor.empty([8], { dtype: 'float32' }) })()
    let stats = await collectUntil(pg, s => s.tensorRecords === before.tensorRecords)
    assert.strictEqual(stats.tensorRecords, before.tensorRecords,
      'Tensor finalizer did not retire its core owner')

    ;(() => {
      const tensor = pg.Tensor.empty([1024], { dtype: 'float32' })
      tensor.copyFrom(new Float32Array(1024))
      void tensor.uop
    })()
    stats = await collectUntil(pg, s =>
      s.tensorRecords === before.tensorRecords && s.memUsed === before.memUsed)
    assert.strictEqual(stats.tensorRecords, before.tensorRecords,
      'Tensor finalizer left a core owner')
    assert.strictEqual(stats.memUsed, before.memUsed,
      'raw UOp finalizer left physical residency')

    const liveTensor = pg.Tensor.empty([4])
    const weakRoot = new WeakRef(liveTensor.uop)
    // Do not dereference between GC turns: WeakRef.deref keeps its target
    // alive until the end of that job. The Tensor must not own this wrapper.
    await new Promise(resolve => setImmediate(resolve))
    global.gc()
    await new Promise(resolve => setImmediate(resolve))
    assert.strictEqual(weakRoot.deref(), undefined,
      'live Tensor accessor cache retained a UOp wrapper')
    assert(liveTensor.uop.raw, 'Tensor lost its independently owned C root')
    await liveTensor.dispose()

    await (async () => {
      const copyKernel = (out, src) => {
        out = out.flatten(); src = src.flatten()
        const i = pg.uop.range(out.numel(), 0)
        return out.index(i).store(src.index(i)).end(i).sink({
          arg: new pg.uop.KernelInfo('gc_custom_copy')
        })
      }
      const out = pg.Tensor.empty([1 << 20], { dtype: 'float32' })
      const src = new pg.Tensor(new Float32Array(1 << 20))
      const result = out.customKernel(src, {
        fxn: copyKernel,
        gradFxn: grad => [null, grad]
      })[0]
      await result.realize()
      assert(pg.stats().coreStats.memUsed >= before.memUsed + (2 << 22),
        'customKernel residency probe did not allocate both buffers')
    })()
    stats = await collectUntil(pg, s => s.memUsed === before.memUsed)
    assert.strictEqual(stats.memUsed, before.memUsed,
      'customKernel gradient metadata retained physical residency')

    const x = pg.Tensor.empty([2], { dtype: 'float32' })
    const uop = x.uop
    const inst = await pg.Model.fromTensors({
      inputs: { x }, outputs: { output: x.add(1) }
    })
    x.copyFrom(new Float32Array([3, 4]))
    const imported = pg.Model.load(inst.save())
    const result = (await imported.forwardAsync({ x })).output
    await imported.dispose()
    pg.clearScheduleCache(); pg.collect()
    assert.deepStrictEqual(Array.from(await result.toArrayAsync()), [4, 5])
    await pg.dispose()
    assert.strictEqual(inst._handle, null,
      'Runtime disposal left a borrowed Model handle alive')
    assert.throws(() => uop.op, /disposed/,
      'UOp read through a destroyed runtime arena')
    assert.throws(() => pg.Tensor.empty([1]), /disposed/,
      'bound Tensor factory used a destroyed runtime context')
    await assert.rejects(async () => result.toArrayAsync(), /disposed/,
      'imported Model result used a destroyed runtime context')
    console.log(`[PASS] ${core} Tensor/UOp finalizers retire core owners`)
  } finally {
    await pg.dispose()
  }
}

main().catch(err => { console.error(err); process.exit(1) })
