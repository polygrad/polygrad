'use strict'

function assert(cond, msg) {
  if (!cond) throw new Error(msg || 'assertion failed')
}

function assertClose(actual, expected, tol = 1e-4) {
  if (actual.length !== expected.length) {
    throw new Error(`length mismatch: ${actual.length} vs ${expected.length}`)
  }
  for (let i = 0; i < actual.length; i++) {
    if (Number.isNaN(expected[i])) {
      if (!Number.isNaN(actual[i])) {
        throw new Error(`mismatch at [${i}]: ${actual[i]} vs ${expected[i]}`)
      }
      continue
    }
    const diff = Math.abs(actual[i] - expected[i])
    if (!Number.isFinite(diff) || diff > tol) {
      throw new Error(`mismatch at [${i}]: ${actual[i]} vs ${expected[i]}`)
    }
  }
}

async function assertThrowsAsync(fn, expected) {
  try {
    await fn()
  } catch (err) {
    if (expected && !String(err.message || err).includes(expected)) {
      throw new Error(`expected error containing "${expected}", got "${err.message || err}"`)
    }
    return
  }
  throw new Error('expected function to throw')
}

async function runJitTests(pg, filter = '', createRuntime) {
  const Tensor = pg.Tensor
  let passed = 0
  let failed = 0

  async function test(name, fn) {
    if (filter && !name.includes(filter)) return
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  console.log('\n== JIT ==')

  await test('lifetime: async capture resolves a pending gradient after a detached local read', async () => {
    const w = new Tensor(Float32Array.of(2)), x = new Tensor(new Float32Array(16).fill(3))
    const y = new Tensor(new Float32Array(16).fill(5))
    const step = pg.jitAsync(async v => {
      const q = w.detach().is_param_()
      v.mul(q).mean().backward()
      return await q.grad.realizeAsync()
    })
    try {
      await pg.ContextAsync({TRAINING:1}, async () => {
        await x.realizeAsync(w, y)
        // Leave the warmup input gradient pending until capture finishes.
        for (const [v, expected] of [[x, 3], [x, 3], [y, 5], [x, 3]])
          assert(await (await step(v)).itemAsync() === expected, 'wrong local gradient')
        assertClose(await x.grad.toArrayAsync(), new Float32Array(16).fill(3/8))
        assertClose(await y.grad.toArrayAsync(), new Float32Array(16).fill(1/8))
      })
    } finally {
      await step.dispose()
      for (const t of [x.grad, y.grad, x, y, w]) t?.dispose()
    }
  })

  await test('lifetime: async capture resolves a pending gradient supplied by the caller', async () => {
    const x = new Tensor(Float32Array.of(2, 3))
    const step = pg.jitAsync(v => {
      v.square().sum().backward()
      return v.grad
    })
    try {
      await pg.ContextAsync({TRAINING:1}, async () => {
        assertClose(await (await step(x)).toArrayAsync(), [4, 6])
        x.grad = x.add(1)
        assertClose(await (await step(x)).toArrayAsync(), [7, 10])
        assertClose(await (await step(x)).toArrayAsync(), [11, 16])
      })
    } finally {
      await step.dispose()
      x.grad?.dispose()
      x.dispose()
    }
  })

  await test('lifetime: async step can return gradients after await', async () => {
    const [w, x, y] = [2, 1, 1].map(n => new Tensor(Float32Array.of(n)))
    const opt = new pg.nn.SGD([w], {lr:.125})
    const step = pg.jitAsync(async v => {
      opt.zeroGrad()
      const loss = w.add(v).add(y).sum()
      loss.backward()
      await opt.stepAsync()
      return [loss, v.grad, y.grad]
    })
    try {
      await pg.ContextAsync({TRAINING:1}, async () => {
        for (let i = 1; i <= 4; i++) {
          const [, gx, gy] = await step(x)
          assert(await gx.itemAsync() === i && await gy.itemAsync() === i, 'late gradient')
          assert(await w.itemAsync() === 2 - i*.125)
        }
      })
    } finally {
      await step.dispose()
      await opt.dispose()
      for (const t of [x.grad, y.grad, w.grad, w, x, y]) if (t) t.dispose()
    }
  })

  if (pg.device === 'cpu') for (const reset of ['before', 'after', 'external']) await test(`lifetime: mixed gradient reset ${reset}`, async () => {
    const w = new Tensor([[1,2,3],[4,5,6]], {dtype:'float32'}).realize()
    const x = new Tensor([[1,0],[0,1]], {dtype:'float32'}).realize()
    const opt = new pg.nn.SGD([w], {lr:.125})
    const loss = v => v.matmul(w).square().sum()
    const step = pg.jit(v => {
      if (reset === 'before') opt.zeroGrad()
      const l = loss(v)
      l.backward()
      if (reset === 'external') {
        const g = w.grad
        g.assign(g.mul(.5))
        w.grad = g
      }
      opt.step()
      if (reset === 'after') opt.zeroGrad()
      return l
    })
    try {
      pg.Context({TRAINING:1}, () => {
        let weight = 1, grad = 0
        for (let i = 1; i <= 4; i++) {
          if (reset === 'external' && i % 2) opt.zeroGrad()
          if (reset === 'before' || (reset === 'external' && i % 2)) grad = 0
          grad += 2 * weight
          if (reset === 'external') grad *= .5
          weight -= .125 * grad
          step(x)
          assertClose(Array.from(w.toArray()).flat(), [1,2,3,4,5,6].map(k => k * weight))
          if (reset === 'after') grad = 0
          else assertClose(Array.from(w.grad.toArray()).flat(), [1,2,3,4,5,6].map(k => k * grad))
          if (i === 2) {
            loss(x).backward()
            grad += 2 * weight
          }
        }
      })
    } finally {
      await step.dispose()
      await opt.dispose()
      for (const t of [w.grad, w, x]) if (t) t.dispose()
    }
  })

  if (pg.device === 'cpu') await test('lifetime: mixed gradient reset keeps returned slices live', async () => {
    const w = new Tensor(Float32Array.of(1, 2)).realize()
    const x = new Tensor(Float32Array.of(3, 4)).realize()
    const base = new Tensor(Float32Array.of(-1, 10, 20)).realize()
    const held = base.shrink([[1, 3]])
    const step = pg.jit(v => {
      v.mul(w).sum().backward()
      return w.grad.shrink([[0, 1]])
    })
    try {
      step(x)
      step(x)
      w.grad = held
      const first = step(x)
      assert(w.grad === held)
      first.assign(first.add(1)).realize()
      assertClose(base.toArray(), [-1, 14, 24])
    } finally {
      await step.dispose()
      for (const t of [held, base, w, x]) t.dispose()
    }
  })

  if (pg.device === 'cpu') await test('lifetime: clipping uses the same norm on warmup and replay', async () => {
    const w = new Tensor([[1,2],[3,4],[1,1]], {dtype:'float32'})
    const x = new Tensor([[1,0,0],[1,1,1],[0,1,0],[0,0,1]], {dtype:'float32'})
    const opt = new pg.nn.SGD([w], {lr:.5})
    const step = pg.jit(v => {
      opt.zeroGrad()
      v.matmul(w).square().mean().backward()
      const norm = w.grad.square().sum().sqrt()
      w.grad = w.grad.mul(.1).div(norm)
      opt.step()
      return norm.realize()
    })
    try {
      // Reference update with g = x.T @ (x @ w) / 4 and w -= .05 * g / norm(g).
      pg.Context({TRAINING:1}, () => {
        for (const n of [5.01248441, 4.96317103, 4.91386790])
          assert(Math.abs(step(x).item() - n) < 1e-5, 'wrong clipping norm')
      })
    } finally {
      await step.dispose()
      await opt.dispose()
      for (const t of [w.grad, w, x]) if (t) t.dispose()
    }
  })

  if (pg.device === 'cpu') for (const asyncMode of [false, true]) await test(`lifetime: return only requested gradient without update async=${asyncMode}`, async () => {
    const [x, w] = [2, 3].map(n => new Tensor(Float32Array.of(n)))
    function backward(v) {
      v.grad = null
      v.mul(w).square().sum().backward()
    }
    const step = asyncMode
      ? pg.jitAsync(async v => { backward(v); await Promise.resolve(); return v.grad })
      : pg.jit(v => { backward(v); return v.grad })
    try {
      await pg.ContextAsync({TRAINING:1}, async () => {
        await step(x)
        await step(x)
        const before = pg.stats().coreStats.kernelCount
        const result = await step(x)
        assert(pg.stats().coreStats.kernelCount - before === 1, 'replayed an unread gradient')
        assert(await result.itemAsync() === 36)
        await assertThrowsAsync(async () => w.grad, 'gradient was omitted')
      })
    } finally {
      await step.dispose()
      for (const t of [x.grad, x, w]) if (t) t.dispose()
    }
  })

  if (pg.device === 'cpu') for (const previous of [false, true]) for (const count of [1, 2]) await test(`lifetime: replay skips unused derivatives previous=${previous} count=${count}`, async () => {
    const [w, x, frozen] = [2, 1, 1].map(n => new Tensor(Float32Array.of(n)))
    const opt = new pg.nn.SGD([w], {lr:.125})
    const step = pg.jit(v => {
      opt.zeroGrad()
      const loss = v.mul(frozen).mul(w).square().sum()
      for (let i = 0; i < count; ++i) loss.backward()
      opt.step()
      return loss.realize()
    })
    try {
      pg.Context({TRAINING:1}, () => {
        if (previous) x.mul(frozen).mul(w).square().sum().backward()
        // Reusing the batch also makes warmup intermediates reachable.
        step(x)
        step(x)
        const before = pg.stats().coreStats.kernelCount
        step(x)
        assert(pg.stats().coreStats.kernelCount - before === 3, 'redundant gradient kernels')
        assert(w.item() === 2 * (1 - count / 4) ** 3)
      })
      for (const t of [frozen, x]) await assertThrowsAsync(async () => t.grad, 'gradient was omitted')
    } finally {
      await step.dispose()
      await opt.dispose()
      for (const t of [w.grad, w, x, frozen]) if (t) t.dispose()
    }
  })

  for (const asyncMode of [false, true]) {
    if (!asyncMode && pg.device === 'webgpu') continue
    await test(`lifetime: rebind scalar UOp arguments async=${asyncMode}`, async () => {
      const step = (asyncMode ? pg.jitAsync : pg.jit)((x, a) => x.mul(new Tensor(a)))
      const x = await new Tensor([1, 2, 3], {dtype:'int32'}).realizeAsync()
      const scale = pg.uop.variable('scale', 1, 8, 'int32')
      try {
        for (const n of [2, 3, 7, 5]) {
          const arg = scale.bind(n)
          const result = await step(x, arg)
          arg.dispose()
          assertClose(await result.toArrayAsync(), [n, 2*n, 3*n], 0)
        }
        await assertThrowsAsync(() => step(x, scale), 'bound')
        await assertThrowsAsync(() => step(x, pg.uop.variable('other', 1, 8, 'int32').bind(5)), 'args mismatch')
      } finally {
        await step.dispose()
        scale.dispose()
        x.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}indexed write after assign`, async () => {
      const step = (asyncMode ? pg.jitAsync : pg.jit)(t => {
        t.assign(t.add(1))
        t.setitem(0, 5)
        return t
      })
      try {
        for (let i = 0; i < 4; ++i) {
          const t = await new Tensor(Float32Array.of(i, i, i)).realizeAsync()
          const out = await step(t)
          const expected = [5, i + 1, i + 1]
          assertClose(await t.toArrayAsync(), expected, 0)
          assertClose(await out.toArrayAsync(), expected, 0)
          if (out !== t) out.dispose()
          t.dispose()
        }
      } finally { await step.dispose() }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}loaded state replaces captured storage`, async () => {
      const model = { weight: new Tensor(Float32Array.of(1, 2)) }
      const x = new Tensor(Float32Array.of(1, 1))
      const weight = new Tensor(Float32Array.of(10, 20))
      const step = (asyncMode ? pg.jitAsync : pg.jit)(v => v.mul(model.weight).sum())
      try {
        for (let i = 0; i < 3; i++) assert(await (await step(x)).itemAsync() === 3)
        await pg.nn.loadStateDictAsync(model, { weight })
        for (let i = 0; i < 3; i++) assert(await (await step(x)).itemAsync() === 30)
      } finally {
        await step.dispose()
        for (const t of [x, weight, model.weight]) t.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}reload linear with fused initializer`, async () => {
      const layer = new pg.nn.Linear(2, 1, { bias: false })
      const x = new Tensor([[1, 1]], { dtype: 'float32' })
      const weight = new Tensor([[10, 20]], { dtype: 'float32' })
      const step = (asyncMode ? pg.jitAsync : pg.jit)(v => layer.call(v))
      try {
        for (let i = 0; i < 3; i++) await step(x)
        await pg.nn.loadStateDictAsync(layer, { weight })
        for (let i = 0; i < 3; i++) assert(await (await step(x)).itemAsync() === 30)
      } finally {
        await step.dispose()
        for (const t of [x, weight, layer.weight]) t.dispose()
      }
    })
    for (const clear of [false, true]) await test(`lifetime: ${asyncMode ? 'async ' : ''}input gradient publication clear=${clear}`, async () => {
      const x = new Tensor(Float32Array.of(2)), y = new Tensor(Float32Array.of(3))
      const bad = new Tensor(Float32Array.of(3, 4))
      const step = (asyncMode ? pg.jitAsync : pg.jit)(v => {
        if (clear) v.grad = null
        const loss = v.square().sum()
        loss.backward()
        return loss
      })
      let first
      try {
        await step(x)
        first = x.grad
        await step(x)
        await step(y)
        assert(await y.grad.itemAsync() === 6, 'fresh input gradient')
        await step(x)
        assert(await x.grad.itemAsync() === (clear ? 4 : 12))
        assert(await first.itemAsync() === (clear ? 4 : 12))
        await assertThrowsAsync(() => step(bad), 'mismatch')
        assert(!bad.grad, 'failed replay attached a gradient')
      } finally {
        await step.dispose()
        for (const t of new Set([x, y, bad, first, x.grad, y.grad])) if (t) t.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}clear gradients after backward`, async () => {
      const w = new Tensor(Float32Array.of(4)), x = new Tensor(Float32Array.of(2))
      const y = new Tensor(Float32Array.of(3)), held = new Tensor(Float32Array.of(10))
      const step = (asyncMode ? pg.jitAsync : pg.jit)(v => {
        const loss = v.mul(w).sum()
        loss.backward()
        v.grad = w.grad = null
        return loss
      })
      try {
        for (const expected of [14, 18]) {
          assert(await (await step(x)).itemAsync() === 8)
          assert(!x.grad && !w.grad, 'discarded gradient reattached')
          y.grad = held
          assert(await (await step(y)).itemAsync() === 12)
          assert(!y.grad && !w.grad && await held.itemAsync() === expected)
        }
      } finally {
        await step.dispose()
        for (const t of [x, y, w, held]) t.dispose()
      }
    })
    for (const clip of [false, true]) {
      await test(`lifetime: ${asyncMode ? 'async ' : ''}shared training steps clip=${clip}`, async () => {
        const w = new Tensor(Float32Array.of(4)), opt = new pg.nn.optim.SGD([w], {lr:.125})
        const jit = asyncMode ? pg.jitAsync : pg.jit
        const update = x => {
          opt.zeroGrad()
          const loss = w.mul(x).sum()
          loss.backward()
          if (clip) w.grad = w.grad.mul(.5)
          if (asyncMode) return opt.stepAsync().then(() => loss)
          opt.step()
          return loss
        }
        const full = jit(update), last = jit(update)
        try {
          await pg.ContextAsync({TRAINING:1}, async () => {
            let expected = 4
            for (let i = 1; i <= 4; i++) {
              for (const [step, batch] of [[full, [i, 2]], [last, [i]]]) {
                const x = new Tensor(Float32Array.from(batch))
                try {
                  await step(x)
                  const grad = (clip ? .5 : 1) * (step === full ? i+2 : i)
                  expected -= .125 * grad
                  assert(await w.itemAsync() === expected && await w.grad.itemAsync() === grad)
                } finally { x.dispose() }
              }
            }
          })
        } finally {
          await full.dispose()
          await last.dispose()
          await opt.dispose()
          if (w.grad) w.grad.dispose()
          w.dispose()
        }
      })
    }
    for (const manual of [true, false]) {
      await test(`lifetime: ${asyncMode ? 'async ' : ''}training input gradients manual=${manual}`, async () => {
        const w = new Tensor(Float32Array.of(2)), x = new Tensor(Float32Array.of(1)), y = new Tensor(Float32Array.of(3))
        const opt = new pg.nn.optim.SGD([w], {lr:.125})
        const step = (asyncMode ? pg.jitAsync : pg.jit)((v, target) => {
          opt.zeroGrad()
          const loss = w.mul(v).add(target).sum()
          loss.backward()
          if (manual) w.assign(w.sub(w.grad.mul(.125)))
          else if (asyncMode) {
            const result = [loss, v.grad]
            return opt.stepAsync().then(() => result)
          } else opt.step()
          return [loss, v.grad]
        })
        try {
          await pg.ContextAsync({TRAINING:1}, async () => {
            let expected = 0
            for (let i = 0; i < 4; i++) {
              expected += 2 - .125*(manual ? i : i+1)
              const [, grad] = await step(x, y)
              assert(await w.itemAsync() === 2 - .125*(i+1))
              assert(await w.grad.itemAsync() === 1)
              await assertThrowsAsync(async () => y.grad, 'gradient was omitted')
              assert(await x.grad.itemAsync() === expected && await grad.itemAsync() === expected, 'requested gradient')
            }
            const held = y.grad = new Tensor(Float32Array.of(11))
            await step(x, y)
            assert(await w.itemAsync() === 1.375 && await held.itemAsync() === 11)
            await assertThrowsAsync(async () => y.grad, 'gradient was omitted')
            y.grad = null
            held.dispose()
          })
        } finally {
          await step.dispose()
          await opt.dispose()
          for (const t of [x.grad, w.grad, w, x, y]) if (t) t.dispose()
        }
      })
    }
    await test(`lifetime: ${asyncMode ? 'async ' : ''}closed tensors only keep requested gradients`, async () => {
      const [w, y, frozen, p, seeded, x] = [10, 1, 2, 1, 1, 1].map(n => new Tensor(Float32Array.of(n)))
      const opt = new pg.nn.SGD([w], {lr:.125}), other = new pg.nn.SGD([p], {lr:.125})
      await new pg.nn.SGD([frozen], {lr:.125}).dispose()
      const seed = seeded.grad = new Tensor(Float32Array.of(10))
      y.is_param_(false)
      const step = (asyncMode ? pg.jitAsync : pg.jit)(v => {
        opt.zeroGrad()
        const loss = v.mul(w.mul(2).add(y).add(p).add(frozen).add(seeded)).sum()
        loss.backward()
        if (y.grad) w.grad = w.grad.add(y.grad)
        void p.grad // Needed by the other optimizer after this call.
        if (asyncMode) return opt.stepAsync().then(() => loss)
        opt.step()
        return loss
      })
      try {
        await pg.ContextAsync({TRAINING:1}, async () => {
          for (let i = 1; i <= 4; i++) {
            await x.copyFromAsync(Float32Array.of(i))
            await step(x)
          }
          assert(await w.itemAsync() === 5 && await y.grad.itemAsync() === 10, 'used gradient')
          assert(seeded.grad === seed && await seed.itemAsync() === 20, 'supplied gradient')
          await other.stepAsync()
          assert(await p.itemAsync() === -.25, 'second optimizer')
          await assertThrowsAsync(async () => frozen.grad, 'gradient was omitted')
          await assertThrowsAsync(async () => x.grad, 'gradient was omitted')
          const held = frozen.grad = new Tensor(Float32Array.of(11))
          await step(x)
          assert(await w.itemAsync() === 2.25 && await held.itemAsync() === 11)
          await assertThrowsAsync(async () => frozen.grad, 'gradient was omitted')
          frozen.grad = null
          x.grad = null
          held.dispose()
        })
      } finally {
        await step.dispose()
        await opt.dispose()
        await other.dispose()
        for (const t of [w, y, frozen, p, seeded, x]) {
          if (t.grad) t.grad.dispose()
          t.dispose()
        }
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}interleaved optimizers bind current gradients`, async () => {
      const [a, b, x] = [2, 3, 1].map(n => new Tensor(Float32Array.of(n)))
      const opts = [a, b].map(t => new pg.nn.SGD([t], {lr:.125}))
      const steps = opts.map(opt => (asyncMode ? pg.jitAsync : pg.jit)(v => {
        opt.zeroGrad()
        const loss = a.mul(b).mul(v).sum()
        loss.backward()
        if (asyncMode) return opt.stepAsync().then(() => loss)
        opt.step()
        return loss
      }))
      try {
        await pg.ContextAsync({TRAINING:1}, async () => {
          let wa = 2, wb = 3
          for (let i = 0; i < 5; i++) {
            await steps[0](x)
            wa -= .125 * wb
            assertClose(await a.toArrayAsync(), [wa])
            await assertThrowsAsync(async () => b.grad, 'gradient was omitted')
            await steps[1](x)
            wb -= .125 * wa
            assertClose(await b.toArrayAsync(), [wb])
            assertClose(await b.grad.toArrayAsync(), [wa])
          }
        })
      } finally {
        for (const step of steps) await step.dispose()
        for (const opt of opts) await opt.dispose()
        for (const t of [a, b, x]) t.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}rotating batches keep their own gradients`, async () => {
      const w = new Tensor(Float32Array.of(4))
      const batches = [1, 2, 3].map(i => new Tensor(Float32Array.of(i)))
      const held = new Map()
      const jit = asyncMode ? pg.jitAsync : pg.jit
      const step = jit(x => {
        const loss = x.mul(w).sum()
        loss.backward()
        return loss
      })
      try {
        for (const i of [0, 0, 1, 2, 0, 1, 2]) {
          const y = await step(batches[i])
          assert(await y.itemAsync() === 4*(i+1))
          if (!held.has(i)) held.set(i, batches[i].grad)
          assert(held.get(i) && held.get(i) === batches[i].grad, 'missing or replaced accumulator')
        }
        for (const [i, g] of held) assert(await g.itemAsync() === (i ? 8 : 12))
        const old = w.grad
        assert(await old.itemAsync() === 13)
        w.grad = null
        await step(batches[1])
        assert(await w.grad.itemAsync() === 2 && await batches[1].grad.itemAsync() === 12)
        assert(await old.itemAsync() === 13, 'retired gradient was updated')
        old.dispose()
      } finally {
        await step.dispose()
        for (const t of [w, ...batches, ...held.values()]) if (t) t.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}pending recurrence survives pruning`, async () => {
      const count = new Tensor(Float32Array.of(0))
      const jit = asyncMode ? pg.jitAsync : pg.jit
      const step = jit(x => {
        count.assign(count.add(1))
        return x.mul(2)
      }, { prune: true })
      try {
        for (let i = 1; i <= 5; i++) {
          const y = await step(new Tensor(Float32Array.of(i)))
          assert(await y.itemAsync() === 2 * i)
        }
        assert(await count.itemAsync() === 5, 'missed a counter update')
      } finally {
        await step.dispose()
        count.dispose()
      }
    })
    await test(`lifetime: ${asyncMode ? 'async ' : ''}training mode rejects before writes`, async () => {
      const wasTraining = Tensor.training
      const layer = new pg.nn.BatchNorm(1)
      const state = [layer.runningMean, layer.runningVar, layer.numBatchesTracked]
      const f = asyncMode
        ? pg.jitAsync(async x => layer.call(x).realizeAsync(...state))
        : pg.jit(x => layer.call(x).realize(...state))
      const call = () => f(new Tensor(Float32Array.of(1, 3)).reshape(2, 1))
      try {
        Tensor.training = false
        await call()
        Tensor.training = true
        await call()
        const before = []
        for (const t of state) before.push(Array.from(await t.toArrayAsync(), Number))
        Tensor.training = false
        await assertThrowsAsync(call, 'training mode')
        for (let i = 0; i < state.length; ++i) assertClose(Array.from(await state[i].toArrayAsync(), Number), before[i], 0)
        Tensor.training = true
        await call()
        assert(Number(await layer.numBatchesTracked.itemAsync()) === 2)
      } finally {
        Tensor.training = wasTraining
        await f.dispose()
      }
    })
  }

  await test('static numbers reject a stale replay before writes', async () => {
    const x = await new Tensor(Float32Array.of(1)).realizeAsync()
    const f = pg.jitAsync((t, n) => t.assign(t.add(n)))
    try {
      await f(x, 2)
      await f(x, 2)
      await assertThrowsAsync(() => f(x, 3), 'args mismatch')
      assertClose(await x.toArrayAsync(), [5])
    } finally { await f.dispose() }
  })

  await test('lifetime: typed replay matrix across logical policies', async () => {
    for (const logical of ['always', 'never', 'until_realize']) {
      const rt = await createRuntime({logical})
      try {
        for (const prep of ['plain', 'slice', 'contiguous', 'computed']) {
          for (const [dtype, Type] of [['int32', Int32Array], ['uint32', Uint32Array], ['uint8', Uint8Array]]) {
            for (const mode of ['direct', 'slice', 'contiguous']) {
              const f = rt.jitAsync(x => {
                const v = x.bitcast(dtype)
                return [mode === 'slice' ? v.shrink([[0,1]]) : mode === 'contiguous' ? v.contiguous() : v, x.add(1)]
              })
              let captured
              try {
                for (let i = 1; i <= 4; i++) {
                  let a = Float32Array.from({length: 8}, (_, k) => 100*i+k)
                  let x = new rt.Tensor(a)
                  if (prep === 'computed') {
                    x = await x.add(1).realizeAsync()
                    a = a.map(v => v+1)
                  } else if (prep !== 'plain') {
                    x = (await x.realizeAsync()).shrink([[4,8]])
                    if (prep === 'contiguous') x = x.contiguous()
                    a = a.slice(4)
                  }
                  const [v, y] = await f(x)
                  // A WebGPU slice at byte offset 16 needs materialization.
                  // Its capture output is reused, unlike a true input alias.
                  if (i === 2) captured = v
                  const bits = new Type(a.buffer)
                  assertClose(await v.toArrayAsync(), mode === 'slice' ? bits.slice(0,1) : bits, 0)
                  assertClose(await y.toArrayAsync(), a.map(v => v+1), 0)
                  if (v !== captured) await v.dispose()
                  await x.dispose()
                }
              } finally { await f.dispose(); await captured?.dispose() }
            }
          }
        }
      } finally { await rt.dispose() }
    }
  })

  await test('lifetime: Gram matrix of a flattened volume closes the split reduction', async () => {
    const k = 12 ** 3
    const f = pg.jitAsync(v => {
      const rows = v.reshape(6, k)
      return rows.dot(rows.transpose())
    })
    try {
      for (let step = 0; step < 3; step++) {
        const a = Float32Array.from({ length: 6 * k }, (_, i) => i % 5 - 2 + step)
        const x = new Tensor(a).reshape(6, 12, 12, 12).contiguous()
        try {
          await x.realizeAsync()
          const expected = new Float32Array(36)
          for (let i = 0; i < 6; i++)
            for (let j = 0; j < 6; j++)
              for (let l = 0; l < k; l++) expected[i * 6 + j] += a[i * k + l] * a[j * k + l]
          assertClose(await (await f(x)).toArrayAsync(), expected, 0)
        } finally { await x.dispose() }
      }
      assert(f.stats().replayCount === 1, 'Gram matrix did not replay')
    } finally { await f.dispose() }
  })

  await test('lifetime: replay keeps a shaped slice shared by dot and pointwise operations', async () => {
    const n = 64
    for (const typed of [false, true]) {
      const f = pg.jitAsync((u, v) => {
        const row = i => {
          const part = v.shrink([[i, i + 1], [0, n]])
          return typed ? part.bitcast('float32') : part
        }
        const p = row(1)
        return u.dot(p.transpose()).dot(p).add(u.mul(row(0)))
      })
      try {
        for (let step = 0; step < 4; step++) {
          const a = Float32Array.from({ length: 4 * n }, (_, i) => i % 7 - 3 + step)
          const b = Float32Array.from({ length: 2 * n }, (_, i) => i % 5 - 2 - step)
          const x = new Tensor(a).reshape(4, n)
          const data = typed ? new Uint32Array(b.buffer) : b
          const y = new Tensor(data, { dtype: typed ? 'uint32' : 'float32' }).reshape(2, n)
          try {
            await x.realizeAsync(y)
            const expected = new Float32Array(a.length)
            for (let i = 0; i < 4; i++) {
              let dot = 0
              for (let j = 0; j < n; j++) dot += a[i * n + j] * b[n + j]
              for (let j = 0; j < n; j++) expected[i * n + j] = dot * b[n + j] + a[i * n + j] * b[j]
            }
            assertClose(await (await f(x, y)).toArrayAsync(), expected, 0)
          } finally { await x.dispose(); await y.dispose() }
        }
        assert(f.stats().replayCount === 2, 'sliced projection did not replay')
      } finally { await f.dispose() }
    }
  })

  await test('lifetime: specialized GEMM replays a shared left slice', async () => {
    // These dimensions qualify for CPU, Wasm and WebGPU GEMM tiles.
    const m = 32, n = 64
    const rt = await createRuntime({ kernels: true })
    const f = rt.jitAsync((u, v) => {
      const p = v.shrink([[m, 2 * m], [0, n]])
      return p.dot(u.transpose()).add(p.mul(v.shrink([[0, m], [0, n]])))
    })
    try {
      for (let step = 0; step < 4; step++) {
        const a = new Float32Array(n * n)
        for (let i = 0; i < n; i++) a[i * n + (i + step) % n] = 1
        const b = Float32Array.from({ length: 2 * m * n }, (_, i) => i % 7 - 3 + step)
        const x = new rt.Tensor(a).reshape(n, n)
        const y = new rt.Tensor(b).reshape(2 * m, n)
        try {
          await x.realizeAsync(y)
          const expected = new Float32Array(m * n)
          for (let i = 0; i < m; i++)
            for (let j = 0; j < n; j++) {
              const k = (m + i) * n
              expected[i * n + j] = b[k + (j + step) % n] + b[k + j] * b[i * n + j]
            }
          assertClose(await (await f(x, y)).toArrayAsync(), expected, 0)
        } finally { await x.dispose(); await y.dispose() }
      }
      assert(f.stats().replayCount === 2, 'left slice did not replay')
    } finally { await f.dispose(); await rt.dispose() }
  })

  if (pg.core === 'wasm' && (pg.device === 'wasm' || pg.device === 'cpu')) {
    await test('lifetime: standalone Wasm softmax handles tails and nonfinite rows', async () => {
      // PG-DIV-122. Check direct readback, capture and alternating JIT replays.
      for (const kernels of [false, true]) {
        const rt = await createRuntime({ kernels })
        const f = rt.jitAsync(x => x.softmax(-1))
        try {
          for (let step = 0; step < 4; step++) {
            const n = 257
            const data = Float32Array.from({ length: 8 * n }, (_, i) =>
              (i % 5 === 0 ? -Infinity : (step % 2 ? 1e4 : -1e4) + Math.sin(i + step) * 32))
            data.fill(-Infinity, 0, 3 * n)
            data[n + n - 1 - step] = 0
            data.set([0, -87, -88, -100, -103, -104], 2 * n)
            data[3 * n + step] = Infinity
            data[5 * n - 1] = NaN
            data.fill(0, 5 * n, 6 * n)
            // Cover every exponent field in the Wasm range reduction.
            // Move the low end through both the vector loop and scalar tail.
            data.fill(-Infinity, 6 * n, 7 * n)
            for (let k = 0; k <= 150; k++) data[7 * n - 151 + (k + step) % 151] = -k * Math.LN2
            const expected = new Float64Array(data.length)
            for (let start = 0; start < data.length; start += n) {
              const row = data.subarray(start, start + n)
              const maximum = Math.max(...row)
              const weights = Float64Array.from(row, x => Math.exp(x - maximum))
              const total = weights.reduce((s, x) => s + x, 0)
              expected.set(weights.map(x => x / total), start)
            }
            const x = new rt.Tensor(data).reshape(2, 4, n)
            try {
              await x.realizeAsync()
              const before = rt.stats().coreStats.kernelCount
              const y = await f(x)
              const count = rt.stats().coreStats.kernelCount - before
              assert(kernels ? count === 1 : count > 1, 'unexpected softmax launch count ' + count)
              const actual = await y.toArrayAsync()
              assertClose(actual, expected, 2e-6)
              assert(actual[2 * n + 4] === 2 ** -149 && actual[2 * n + 5] === 0, 'underflow boundary')
              for (let i = 6 * n; i < 7 * n; i++) {
                const tolerance = Math.max(2 ** -149, 1e-5 * expected[i])
                assert(Math.abs(actual[i] - expected[i]) <= tolerance, 'softmax exponent at ' + i)
              }
              if (!step) {
                const direct = x.softmax(-1)
                try {
                  const start = rt.stats().coreStats.kernelCount
                  assertClose(await direct.toArrayAsync(), expected, 2e-6)
                  if (kernels) assert(rt.stats().coreStats.kernelCount - start === 1, 'softmax readback copy')
                } finally { await direct.dispose() }
              }
            } finally { await x.dispose() }
          }
          assert(f.stats().replayCount === 2, 'softmax did not replay')
        } finally { await f.dispose(); await rt.dispose() }
      }
    })

    await test('lifetime: Wasm softmax preserves a transposed source across replay', async () => {
      const rt = await createRuntime({ kernels: true })
      const f = rt.jitAsync(x => x.transpose().softmax(-1))
      const rows = 8, n = 258
      try {
        for (let step = 0; step < 4; step++) {
          const data = Float32Array.from({ length: n * rows }, (_, i) => Math.cos(i + step) * 5)
          const x = new rt.Tensor(data).reshape(n, rows)
          try {
            await x.realizeAsync()
            const y = await f(x)
            const expected = new Float64Array(data.length)
            for (let r = 0; r < rows; r++) {
              const weights = Float64Array.from({ length: n }, (_, j) => Math.exp(data[j * rows + r]))
              const sum = weights.reduce((s, v) => s + v, 0)
              expected.set(weights.map(v => v / sum), r * n)
            }
            assertClose(await y.toArrayAsync(), expected, 2e-6)
            assertClose(await x.toArrayAsync(), data, 0)
          } finally { await x.dispose() }
        }
        assert(f.stats().replayCount === 2, 'transposed softmax did not replay')
      } finally { await f.dispose(); await rt.dispose() }
    })

    await test('lifetime: Wasm softmax retains small contributions to a dominant row', async () => {
      const rt = await createRuntime({ kernels: true })
      const n = 4096
      const values = new Float32Array(n).fill(-17)
      values[0] = 0
      const x = new rt.Tensor(values)
      const y = x.softmax(-1)
      try {
        const result = await y.toArrayAsync()
        const p = 1 / (1 + (n - 1) * Math.exp(-17))
        assert(Math.abs(result[0] - p) < 3e-7, 'lost small exponentials')
        assert(Math.abs(result.reduce((s, x) => s + x, 0) - 1) < 3e-7, 'unnormalized row')
      } finally { await y.dispose(); await x.dispose(); await rt.dispose() }
    })

    await test('lifetime: Wasm attention shares one compensated probability table', async () => {
      const rt = await createRuntime({ kernels: true })
      const f = rt.jitAsync((s, v, w) => {
        const p = s.softmax(-1)
        return p.matmul(v).add(p.matmul(w))
      })
      const keys = 4096, cols = 32
      // Each projection reads only the dominant probability in each head.
      const scores = new Float32Array(2 * keys).fill(-17)
      scores[0] = scores[2 * keys - 1] = 0
      const values = new Float32Array(2 * keys * cols)
      values.fill(1, 0, cols)
      values.fill(1, values.length - cols)
      const s = new rt.Tensor(scores).reshape(2, 1, keys)
      const v = new rt.Tensor(values).reshape(2, keys, cols)
      const w = new rt.Tensor(values.map(x => x / 2)).reshape(2, keys, cols)
      try {
        await s.realizeAsync(v, w)
        const expected = new Float64Array(2 * cols).fill(1.5 / (1 + (keys - 1) * Math.exp(-17)))
        for (let step = 0; step < 4; step++) {
          const before = rt.stats().coreStats.kernelCount
          const y = await f(s, v, w)
          const count = rt.stats().coreStats.kernelCount - before
          assert(count === 2, 'expected one softmax and one combined projection, got ' + count)
          assertClose(await y.toArrayAsync(), expected, 3e-7)
        }
        assert(f.stats().replayCount === 2, 'shared attention did not replay')
      } finally { await f.dispose(); await s.dispose(); await v.dispose(); await w.dispose(); await rt.dispose() }
    })
  }

  await test('lifetime: masked attention refreshes the probability table on replay', async () => {
    // PG-DIV-121. Odd sizes force a tail on each axis and cross the Wasm reuse threshold.
    const heads = 2, rows = 33, keys = 63, cols = 47
    for (const kernels of [false, true]) {
      const rt = await createRuntime({ kernels })
      const f = rt.jitAsync((s, v) => s.softmax(-1).matmul(v))
      try {
        for (let step = 0; step < 4; step++) {
          const scores = Float32Array.from({ length: heads * rows * keys }, (_, i) =>
            (i + step) % 7 === 0 ? -Infinity : 1000 + ((i + step * 3) % 17) / 4)
          // Move a fully masked row (NaN) and a single visible key on every call.
          scores.fill(-Infinity, step * keys, (step + 2) * keys)
          scores[(step + 1) * keys + step] = 0
          const values = Float32Array.from({ length: heads * keys * cols }, (_, i) => (i % 19 - 9 + step) / 13)
          const expected = new Float64Array(heads * rows * cols)
          for (let r = 0; r < heads * rows; r++) {
            const row = scores.subarray(r * keys, (r + 1) * keys)
            const max = Math.max(...row)
            const weights = Float64Array.from(row, x => Math.exp(x - max))
            const denom = weights.reduce((sum, x) => sum + x, 0)
            for (let k = 0; k < keys; k++) {
              const start = (Math.floor(r / rows) * keys + k) * cols
              for (let j = 0; j < cols; j++) expected[r * cols + j] += weights[k] / denom * values[start + j]
            }
          }
          const s = new rt.Tensor(scores).reshape(heads, rows, keys)
          const v = new rt.Tensor(values).reshape(heads, keys, cols)
          try {
            await s.realizeAsync(v)
            const before = rt.stats().coreStats.kernelCount
            const y = await f(s, v)
            if (pg.core === 'wasm' && (pg.device === 'wasm' || pg.device === 'cpu')) {
              const count = rt.stats().coreStats.kernelCount - before
              assert(kernels ? count === 2 : count > 2, 'unexpected attention launch count ' + count)
            }
            assertClose(await y.toArrayAsync(), expected, 2e-5)
          } finally { await s.dispose(); await v.dispose() }
        }
        assert(f.stats().replayCount === 2, 'attention did not replay')
      } finally { await f.dispose(); await rt.dispose() }
    }
  })

  await test('lifetime: partition policy preserves projection values when replay inputs change', async () => {
    await assertThrowsAsync(() => createRuntime({ partition: 'unknown' }), 'partition')
    for (const partition of ['base', 'cost']) {
      const rt = await createRuntime({ partition })
      const x = new rt.Tensor(new Float32Array(512))
      const w = new rt.Tensor(new Float32Array(512 * 8).fill(1)).reshape(512, 8)
      const f = rt.jitAsync((a, b) => a.exp().reshape(512, 1).mul(b).sum(0))
      try {
        await x.realizeAsync(w)
        let first = true
        for (const value of [0, 0, Math.LN2, -Math.LN2]) {
          await x.copyFromAsync(new Float32Array(512).fill(value))
          const before = rt.stats().coreStats.kernelCount
          const out = await f(x, w)
          if (first && x.device === 'WASM') {
            const count = rt.stats().coreStats.kernelCount - before
            assert(count === (partition === 'cost' ? 2 : 1), 'unexpected WASM projection kernels ' + count)
          }
          first = false
          assertClose(await out.toArrayAsync(), new Array(8).fill(512 * Math.exp(value)), 2e-3)
        }
        assert(f.stats().replayCount === 2, 'projection did not replay')
      } finally {
        await f.dispose()
        await x.dispose()
        await w.dispose()
        await rt.dispose()
      }
    }
  })

  await test('lifetime: state-only JIT reads current buffers with no Tensor arguments', async () => {
    const pg = await createRuntime()
    const source = new pg.Tensor(Float32Array.of(2, 4)), target = new pg.Tensor(Float32Array.of(0, 0))
    let f
    try {
      await source.realizeAsync(target)
      f = pg.jitAsync(async () => {
        await target.assign(target.mul(.5).add(source.mul(.5))).realizeAsync()
        return target
      })
      let expected = [0, 0]
      for (let i = 1; i <= 6; i++) {
        const value = [2*i, 4*i]
        await source.copyFromAsync(Float32Array.from(value))
        await f()
        expected = expected.map((x, j) => .5*x+.5*value[j])
        assertClose(await target.toArrayAsync(), expected, 0)
      }
      assert(f.stats().captured && f.stats().replayCount === 4, 'state-only capture/replay')
    } finally {
      if (f) await f.dispose()
      await source.dispose(); await target.dispose(); await pg.dispose()
    }
  })

  await test('lifetime: state-only JIT supports side effects without Tensor returns', async () => {
    const pg = await createRuntime()
    try {
      for (const asyncMode of pg.device === 'webgpu' ? [true] : [false, true]) {
        const state = new pg.Tensor(Float32Array.of(0))
        await state.realizeAsync()
        const body = asyncMode ? async () => { await state.assign(state.add(1)).realizeAsync() }
          : () => { state.assign(state.add(1)).realize() }
        const f = asyncMode ? pg.jitAsync(body) : pg.jit(body)
        try {
          for (let i = 0; i < 5; i++) await f()
          assertClose(await state.toArrayAsync(), [5], 0)
          assert(f.stats().replayCount === 3, 'state-only side effects did not replay')
        } finally { await f.dispose(); await state.dispose() }
      }
    } finally { await pg.dispose() }
  })

  await test('lifetime: selected matmul owns one result and preserves mutation semantics', async () => {
    const pg = await createRuntime({kernels:true})
    const Tensor = pg.Tensor
    const owned = [], keep = t => { owned.push(t); return t }
    try {
      for (const n of [4, 5]) {
        const a = keep(keep(new Tensor(Float32Array.from({length: 32}, (_, i) => i))).reshape(1, 32))
        const b = keep(keep(new Tensor(new Float32Array(n * 32).fill(1))).reshape(n, 32))
        await a.realize(b)
        const bt = keep(b.permute(1, 0)), first = keep(a.matmul(bt))
        const before = pg.stats().coreStats.kernelCount
        await first.realize()
        // The selected Wasm provider has one main CALL and, for n=5, one tail.
        // Native/WebGPU keep their existing selection policy.
        if (pg.core === 'wasm' && pg.device !== 'webgpu' && pg.device !== 'interp')
          assert(pg.stats().coreStats.kernelCount - before === (n === 4 ? 1 : 2), 'redundant matmul output copy')
        assertClose(await first.toArray(), new Array(n).fill(496), 0)
        const f = pg.jit((x, w) => x.matmul(w.permute(1, 0)))
        try {
          await (await f(a, b)).realize()
          await (await f(a, b)).realize()
          await b.copyFrom(new Float32Array(n * 32).fill(2))
          assertClose(await (await f(a, b)).toArray(), new Array(n).fill(992), 0)
          // Realized eager results own independent storage, not the inputs or
          // another invocation's output. Sharing a graph is not permission to
          // reuse an old result as scratch.
          assertClose(await first.toArray(), new Array(n).fill(496), 0)
          const next = keep(a.matmul(keep(b.permute(1, 0))))
          const plus = keep(next.add(1))
          await next.realize(plus)
          assertClose(await next.toArray(), new Array(n).fill(992), 0)
          assertClose(await plus.toArray(), new Array(n).fill(993), 0)
          const computed = keep(keep(a.add(1)).matmul(keep(b.permute(1, 0))))
          assertClose(await computed.toArray(), new Array(n).fill(1056), 0)
        } finally { f.dispose() }
      }
      const alias = keep(keep(new Tensor(Float32Array.from({length: 32}, (_, i) => i))).reshape(1, 32))
      const weights = keep(keep(new Tensor(new Float32Array(32 * 32).fill(1))).reshape(32, 32))
      await alias.realize(weights)
      const product = keep(alias.matmul(weights))
      await alias.assign(product).realize()
      assertClose(await alias.toArray(), new Array(32).fill(496), 0)
    } finally {
      for (const t of owned.reverse()) t.dispose()
      await pg.dispose()
    }
  })

  await test('base inspection uses one C query for nested views', async () => {
    const { UOp } = require('../src/uop/ops')
    const x = new Tensor(new Float32Array([1, 2, 3, 4]))
    const shaped = x.reshape(2, 2), transposed = shaped.permute(1, 0)
    const detached = transposed.detach(), computed = detached.add(1)
    try {
      for (const value of [x, shaped, transposed, detached, computed]) {
        const uop = value.uopPhysical, original = uop.ffi
        const ffi = Object.fromEntries(Object.getOwnPropertyNames(original).map(k => [k, original[k]]))
        let calls = 0
        ffi.poly_uop_base = raw => { calls++; return original.poly_uop_base(raw) }
        // A borrowed wrapper is sufficient for inspection; it must not add an owner.
        const borrowed = new UOp(uop.ctx, ffi, uop.raw, false)
        try {
          const actual = borrowed._baseRaw, expected = original.poly_uop_base(uop.raw)
          assert(original.poly_uop_key(actual) === original.poly_uop_key(expected), 'C/JS base differs')
          assert(calls === 1, `expected one C base query, got ${calls}`)
        } finally { borrowed.dispose(); uop.dispose() }
      }
    } finally {
      for (const value of [computed, detached, transposed, shaped, x]) await value.dispose()
    }
  })

  await test('lifetime: failed captures release handles and retry without another warmup', async () => {
    const original = pg._core.ffi
    const ffi = Object.fromEntries(Object.getOwnPropertyNames(original).map(k => [k, original[k]]))
    const active = new Set()
    let lowerFailure = false
    ffi.poly_ctx_error_copy = ctx => {
      const record = original.poly_ctx_error_copy(ctx)
      // Lowering and empty capture share an error code. Simulate the
      // allocation failure injected by the C tests at the binding boundary.
      if (lowerFailure && record.code === 'JIT_CAPTURE_FAILED')
        return {...record, phase: 'jit.lower', message: 'failed to prepare captured JIT schedule'}
      return record
    }
    ffi.poly_jit_new = (...args) => {
      const handle = original.poly_jit_new(...args)
      if (handle) active.add(handle)
      return handle
    }
    ffi.poly_jit_free = handle => {
      assert(active.delete(handle), 'free of an unowned JIT')
      return original.poly_jit_free(handle)
    }
    // The real factory/core are unchanged; the forwarding object counts owners
    // even when N-API exports themselves cannot be replaced.
    const core = pg._core
    let jit
    try {
      pg._core = {...core, ffi}
      jit = require('../src/jit').createBoundJit(pg)
    } finally { pg._core = core }
    const x = new Tensor(new Float32Array([1, 2]))
    await x.realizeAsync()
    try {
      for (const asyncMode of [false, true]) {
        if (!asyncMode && pg.device === 'webgpu') continue
        for (const failure of ['exception', 'empty']) {
          let failing = false
          const f = jit(value => {
            if (failing) {
              if (failure === 'empty') return value
              throw new Error('capture probe')
            }
            return value.add(3)
          })
          const call = asyncMode ? f.async : f
          try {
            const warmup = await call(x)
            assertClose(await warmup.toArrayAsync(), [4, 5])
            await warmup.dispose()
            failing = true
            if (failure === 'empty' && pg.device !== 'webgpu') {
              lowerFailure = true
              try { await assertThrowsAsync(() => call(x), 'failed to prepare captured JIT schedule') }
              finally { lowerFailure = false }
            }
            for (let i = 0; i < 20; i++) {
              await assertThrowsAsync(() => call(x), failure === 'empty' ? "didn't jit anything" : 'capture probe')
              assert(active.size === 0, 'cancelled capture still owns a native JIT')
              assert(f.stats().callCount === 1, 'failure changed the warmup count')
            }
            failing = false
            const out = await call(x)
            assertClose(await out.toArrayAsync(), [4, 5])
            assertClose(await (await call(x)).toArrayAsync(), [4, 5])
            assert(f.stats().replayCount === 1 && active.size === 1, 'retry did not capture/replay')
            await out.dispose()
          } finally {
            await f.dispose()
            for (const handle of [...active]) ffi.poly_jit_free(handle)
          }
        }
      }
    } finally { await x.dispose() }
  })

  await test('captures on second call and replays with new inputs', async () => {
    const f = pg.jit((x) => x.add(1).mul(2))
    const a = new Tensor(new Float32Array([1, 2, 3]))
    const b = new Tensor(new Float32Array([10, 20, 30]))

    assertClose(await (await f(a)).toArray(), [4, 6, 8])
    assert(f.scheduleCount === 0, 'first call should not capture')
    let stats = f.stats()
    assert(stats.callCount === 1, `expected one jit call, got ${stats.callCount}`)
    assert(stats.replayCount === 0, 'first jit call should not replay')
    assertClose(await (await f(a)).toArray(), [4, 6, 8])
    assert(f.scheduleCount === 1, `expected one captured schedule, got ${f.scheduleCount}`)
    assert(f.schedule_count === f.scheduleCount, 'schedule_count alias should match scheduleCount')
    stats = f.stats()
    assert(stats.captured, 'second jit call should capture')
    assert(stats.callCount === 2, `expected two jit calls, got ${stats.callCount}`)
    assert(stats.lastCallMs >= 0, 'lastCallMs should be non-negative')
    assertClose(await (await f(b)).toArray(), [22, 42, 62])
    assert(f.stats().replayCount === 1, 'third jit call should replay')

    f.reset()
    assert(f.scheduleCount === 0, 'reset should release captured schedules')
    assert(f.stats().callCount === 0, 'reset should clear stats')
  })

  await test('supports decorator-style options', async () => {
    const f = pg.jit({ prune: true })((x) => x.add(3))
    const x = new Tensor(new Float32Array([1, 2]))
    assertClose(await (await f(x)).toArray(), [4, 5])
    assertClose(await (await f(x)).toArray(), [4, 5])
    assert(f.schedule_count === 1, 'decorator-style jit should capture on second call')
    f.dispose()
  })

  await test('rejects nested capture and recovers the runtime context', async () => {
    const x = new Tensor(new Float32Array([1, 2, 3]))
    let recurse = false
    let nested
    nested = pg.jit((value) => {
      if (recurse) {
        recurse = false
        return nested(value)
      }
      return value.add(1).realize()
    })

    await nested(x)
    recurse = true
    await assertThrowsAsync(() => nested(x), 'having TinyJit inside another TinyJit')

    const other = pg.jit((value) => value.mul(2).realize())
    await other(x)
    assertClose(await (await other(x)).toArray(), [2, 4, 6])
    nested.dispose()
    other.dispose()
  })

  await test('async rejects nested capture and recovers the runtime context', async () => {
    const x = new Tensor(new Float32Array([1, 2, 3]))
    let recurse = false
    let nested
    nested = pg.jit.async(async (value) => {
      if (recurse) {
        recurse = false
        return await nested(value)
      }
      return value.add(1).realize()
    })

    await nested(x)
    recurse = true
    await assertThrowsAsync(() => nested(x), 'having TinyJit inside another TinyJit')

    const other = pg.jit.async(async (value) => value.mul(2).realize())
    await other(x)
    assertClose(await (await other(x)).toArray(), [2, 4, 6])
    nested.dispose()
    other.dispose()
  })

  await test('compile warms capture and exposes replay stats', async () => {
    const sample = new Tensor(new Float32Array([1, 2, 3]))
    const compiled = await pg.compile((x) => x.add(1).realize(), [sample])

    assert(compiled.scheduleCount === 1, `expected one captured schedule, got ${compiled.scheduleCount}`)
    let stats = compiled.stats()
    assert(stats.captureRuns === 2, 'compile should perform normal run plus capture run')
    assert(stats.compileMs >= 0, 'compileMs should be non-negative')
    assert(stats.inputCount === 1, 'inputCount should be 1')

    const out = await compiled.run([new Tensor(new Float32Array([10, 20, 30]))])
    assertClose(await out.toArray(), [11, 21, 31])
    stats = compiled.stats()
    assert(stats.runCount === 1, `expected one replay run, got ${stats.runCount}`)
    assert(stats.lastRunMs >= 0, 'lastRunMs should be non-negative')
    assert(stats.scheduleCount === 1, 'compiled stats should retain schedule count')

    await assertThrowsAsync(
      () => compiled.run([new Tensor(new Float32Array([1, 2, 3, 4]))]),
      'args mismatch'
    )
    compiled.dispose()
    await assertThrowsAsync(() => compiled.run([sample]), 'disposed')
  })

  await test('rejects duplicate input buffers', async () => {
    const f = pg.jit((x, y) => x.add(y))
    const x = new Tensor(new Float32Array([1, 2]))
    await assertThrowsAsync(() => f(x, x), 'duplicate inputs')
  })

  await test('replay rejects aliases before writes and retries with valid inputs', async () => {
    const x = new Tensor([1, 2]), y = new Tensor([10, 20])
    const f = pg.jit.async((a, b) => a.add(b))
    try {
      await f(x, y)
      const out = await f(x, y)
      await assertThrowsAsync(() => f(x, x), 'duplicate inputs')
      assertClose(await out.toArrayAsync(), [11, 22])
      await x.assign(x.add(3)).realizeAsync()
      assertClose(await (await f(x, y)).toArrayAsync(), [14, 25])
    } finally {
      await f.dispose()
      await x.dispose()
      await y.dispose()
    }
  })

  await test('batches lazy inputs through warmup capture and replay', async () => {
    const x = new Tensor(Float32Array.of(1, 2))
    const f = pg.jit.async((a, b) => a.add(b))
    let out
    try {
      await x.realizeAsync()
      for (let step = 0; step < 3; step++) {
        await x.copyFromAsync(Float32Array.of(1 + step, 2 + step))
        const a = x.add(1), b = x.mul(2)
        try {
          out = await f(a, b)
          assertClose(await out.toArrayAsync(), [4 + 3*step, 7 + 3*step])
        } finally { await a.dispose(); await b.dispose() }
      }
      assert(f.stats().replayCount === 1, 'lazy input replay completed')
    } finally {
      await f.dispose()
      await out?.dispose()
      await x.dispose()
    }
  })

  await test('rejects static shape mismatch after capture', async () => {
    const f = pg.jit((x) => x.add(1))
    const x = new Tensor(new Float32Array([1, 2, 3]))
    const y = new Tensor(new Float32Array([1, 2, 3, 4]))
    assertClose(await (await f(x)).toArray(), [2, 3, 4])
    assertClose(await (await f(x)).toArray(), [2, 3, 4])
    await assertThrowsAsync(() => f(y), 'args mismatch')
  })

  for (const asynchronous of [false, true]) await test(`${asynchronous ? 'async ' : ''}replay delegates dtype and device validation to C`, async () => {
    const f = (asynchronous ? pg.jit.async : pg.jit)(x => x.add(1))
    const x = new Tensor(new Float32Array([1, 2, 3]))
    const replacement = new Tensor(new Float32Array([10, 20, 30]))
    const wrongShape = new Tensor(new Float32Array([1, 2, 3, 4]))
    const wrongDtype = new Tensor(new Int32Array([1, 2, 3]))
    let output
    try {
      if (!asynchronous && pg._usesAsyncHostBridge()) {
        await assertThrowsAsync(() => f(x), 'requires async backend work')
        return
      }
      await (await f(x)).realizeAsync()
      output = await f(x)
      await replacement.realizeAsync()
      let queries = 0
      for (const t of [x, replacement]) Object.defineProperty(t, 'device', {
        configurable: true,
        get() { queries++; return Reflect.get(Object.getPrototypeOf(this), 'device', this) }
      })
      try {
        await f(x)
        await f(replacement)
      } finally { for (const t of [x, replacement]) delete t.device }
      assert(queries === 0, `successful replays repeated ${queries} device-string queries`)
      assertClose(await output.toArrayAsync(), [11, 21, 31])
      await assertThrowsAsync(() => f(wrongShape), 'args mismatch in jit: expected')
      await assertThrowsAsync(() => f(wrongDtype), 'args mismatch in jit: expected')
      // Rejected inputs must not execute the captured program or strand replay.
      assertClose(await output.toArrayAsync(), [11, 21, 31])
      assertClose(await (await f(x)).toArrayAsync(), [2, 3, 4])
    } finally {
      for (const t of [x, replacement]) delete t.device
      await f.dispose()
      for (const t of [output, wrongDtype, wrongShape, replacement, x]) await t?.dispose()
    }
  })

  await test('accepts movement-view inputs and replays against their bases', async () => {
    const f = pg.jit((x) => x.add(1))
    const a = new Tensor(new Float32Array([1, 2, 3, 4])).shrink([[1, 3]])
    assertClose(await (await f(a)).toArray(), [3, 4])
    assert(a.uopPhysical.op === pg._core.ops.SHRINK, 'warm input should remain SHRINK')
    assertClose(await (await f(a)).toArray(), [3, 4])
    assert(a.uopPhysical.op === pg._core.ops.SHRINK, 'capture input should remain SHRINK')
    const b = new Tensor(new Float32Array([10, 20, 30, 40])).shrink([[1, 3]])
    assertClose(await (await f(b)).toArray(), [21, 31])
    f.dispose()
  })

  await test('async accepts movement-view inputs and replays against their bases', async () => {
    const f = pg.jit.async((x) => x.add(1))
    const a = new Tensor(new Float32Array([1, 2, 3, 4])).shrink([[1, 3]])
    assertClose(await (await f(a)).toArray(), [3, 4])
    assert(a.uopPhysical.op === pg._core.ops.SHRINK, 'async warm input should remain SHRINK')
    assertClose(await (await f(a)).toArray(), [3, 4])
    assert(a.uopPhysical.op === pg._core.ops.SHRINK, 'async capture input should remain SHRINK')
    const b = new Tensor(new Float32Array([10, 20, 30, 40])).shrink([[1, 3]])
    assertClose(await (await f(b)).toArray(), [21, 31])
    f.dispose()
  })

  await test('jit matmul 64x64 captures and replays', async () => {
    const n = 64
    const aData = new Float32Array(n * n)
    const bData = new Float32Array(n * n)
    for (let i = 0; i < n * n; i++) {
      aData[i] = ((i * 13) % 37 - 18) * 0.03125
      bData[i] = ((i * 17) % 41 - 20) * 0.015625
    }

    const a = new Tensor(aData).reshape(n, n)
    const b = new Tensor(bData).reshape(n, n)
    const f = pg.jit((x, y) => x.matmul(y))

    await (await f(a, b)).realize()
    const out = await (await f(a, b)).toArray()
    assert(f.scheduleCount === 1, `expected one captured matmul schedule, got ${f.scheduleCount}`)

    const checks = [[0, 0], [3, 5], [17, 23], [63, 63]]
    for (const [row, col] of checks) {
      let expected = 0
      for (let k = 0; k < n; k++) expected += aData[row * n + k] * bData[k * n + col]
      assertClose([out[row * n + col]], [expected], 1e-4)
    }
    f.dispose()
  })

  await test('jit matmul A@B nonmultiple k tail captures and replays', async () => {
    const m = 8, n = 16, kDim = 5
    const aData = new Float32Array(m * kDim)
    const bData = new Float32Array(kDim * n)
    for (let i = 0; i < aData.length; i++) aData[i] = ((i * 7) % 19 - 9) * 0.0625
    for (let i = 0; i < bData.length; i++) bData[i] = ((i * 11) % 23 - 11) * 0.03125

    const a = new Tensor(aData).reshape(m, kDim)
    const b = new Tensor(bData).reshape(kDim, n)
    const f = pg.jit((x, y) => x.matmul(y))

    await (await f(a, b)).realize()
    const out = await (await f(a, b)).toArray()
    assert(f.scheduleCount === 1, `expected one captured tail matmul schedule, got ${f.scheduleCount}`)

    const checks = [[0, 0], [2, 7], [7, 15]]
    for (const [row, col] of checks) {
      let expected = 0
      for (let kk = 0; kk < kDim; kk++) expected += aData[row * kDim + kk] * bData[kk * n + col]
      assertClose([out[row * n + col]], [expected], 1e-4)
    }
    f.dispose()
  })

  await test('jit matmul 64x64 transposed rhs captures and replays', async () => {
    const n = 64
    const aData = new Float32Array(n * n)
    const bData = new Float32Array(n * n)
    for (let i = 0; i < n * n; i++) {
      aData[i] = ((i * 11) % 43 - 21) * 0.03125
      bData[i] = ((i * 19) % 47 - 23) * 0.015625
    }

    const a = new Tensor(aData).reshape(n, n)
    const b = new Tensor(bData).reshape(n, n)
    const f = pg.jit((x, y) => x.matmul(y.permute(1, 0)))

    await (await f(a, b)).realize()
    const out = await (await f(a, b)).toArray()
    assert(f.scheduleCount === 1, `expected one captured transposed matmul schedule, got ${f.scheduleCount}`)

    const checks = [[0, 0], [3, 5], [17, 23], [63, 63]]
    for (const [row, col] of checks) {
      let expected = 0
      for (let k = 0; k < n; k++) expected += aData[row * n + k] * bData[col * n + k]
      assertClose([out[row * n + col]], [expected], 1e-4)
    }
    f.dispose()
  })

  await test('jit fused relu between two transposed matmuls', async () => {
    const tokens = 32, d = 128, hidden = 256, outDim = 128
    const xData = new Float32Array(tokens * d)
    const w1Data = new Float32Array(hidden * d)
    const b1Data = new Float32Array(hidden)
    const w2Data = new Float32Array(outDim * hidden)
    for (let i = 0; i < xData.length; i++) xData[i] = ((i * 17 + 13) % 101 - 50) / 504
    for (let i = 0; i < w1Data.length; i++) w1Data[i] = ((i * 19 + 7) % 103 - 51) / 611
    for (let i = 0; i < b1Data.length; i++) b1Data[i] = ((i * 23 + 5) % 31 - 15) / 257
    for (let i = 0; i < w2Data.length; i++) w2Data[i] = ((i * 29 + 11) % 107 - 53) / 733

    const x = new Tensor(xData).reshape(tokens, d)
    const w1 = new Tensor(w1Data).reshape(hidden, d)
    const b1 = new Tensor(b1Data).reshape(1, hidden)
    const w2 = new Tensor(w2Data).reshape(outDim, hidden)
    const f = pg.jit((x, w1, b1, w2) =>
      x.matmul(w1.permute(1, 0)).add(b1).relu().matmul(w2.permute(1, 0)))

    await (await f(x, w1, b1, w2)).realize()
    const out = await (await f(x, w1, b1, w2)).toArray()
    assert(f.scheduleCount === 1, `expected one captured fused MLP schedule, got ${f.scheduleCount}`)

    const checks = [[0, 0], [3, 5], [17, 23], [31, 127]]
    for (const [row, col] of checks) {
      let expected = 0
      for (let h = 0; h < hidden; h++) {
        let act = b1Data[h]
        for (let k = 0; k < d; k++) act += xData[row * d + k] * w1Data[h * d + k]
        if (act < 0) act = 0
        expected += act * w2Data[col * hidden + h]
      }
      assertClose([out[row * outDim + col]], [expected], 2e-3)
    }
    f.dispose()
  })

  return { passed, failed }
}

module.exports = { runJitTests }
