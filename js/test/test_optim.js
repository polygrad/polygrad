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

async function runOptimTests(pg, filter = '') {
  const Tensor = pg.Tensor
  let passed = 0
  let failed = 0

  async function test(name, fn) {
    if (filter && !name.includes(filter)) return
    try {
      await pg.ContextAsync({ TRAINING: 1 }, fn)
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  console.log('\n== Optimizers ==')

  for (const view of [false, true]) await test(`lifetime: equal initializers have independent gradient targets (view=${view})`, async () => {
    const x = new Tensor(Float32Array.of(2, 4))
    await x.realizeAsync()
    const a = x.mul(.5), b = view ? x.mul(.5).reshape([1, 2]) : x.mul(.5)
    const opt = new pg.nn.optim.SGD([a, b, a], {lr:.125})
    try {
      assert(opt.params.length === 2)
      a.add(b.mul(3)).sum().backward()
      assertClose(await a.grad.toArrayAsync(), [1, 1])
      assertClose(await b.grad.toArrayAsync(), [3, 3])
      assertClose(await x.grad.toArrayAsync(), [2, 2])
      await opt.stepAsync()
      assertClose(await a.toArrayAsync(), [.875, 1.875])
      assertClose(await b.toArrayAsync(), [.625, 1.625])
    } finally {
      await opt.dispose()
      for (const t of [a, b, x]) t.dispose()
    }
  })

  await test('lifetime: replacing sibling slices separates their gradients and storage', async () => {
    const base = new Tensor(Float32Array.of(3, 4, 5, 6)), x = new Tensor(Float32Array.of(1, 2))
    await base.realizeAsync(x)
    const a = base.shrink([[0, 2]]), b = base.shrink([[2, 4]]), old = a.detach()
    for (const t of [a, b]) {
      const value = x.mul(2)
      t.replace(value)
      value.dispose()
    }
    const opt = new pg.nn.optim.SGD([a, b], {lr:.125})
    try {
      a.add(b.mul(3)).sum().backward()
      assertClose(await a.grad.toArrayAsync(), [1, 1], 0)
      assertClose(await b.grad.toArrayAsync(), [3, 3], 0)
      await opt.stepAsync()
      assertClose(await a.toArrayAsync(), [1.875, 3.875], 0)
      assertClose(await b.toArrayAsync(), [1.625, 3.625], 0)
      assertClose(await old.toArrayAsync(), [3, 4], 0)
    } finally {
      await opt.dispose()
      for (const t of [old, a, b, x, base]) t.dispose()
    }
  })

  await test('lifetime: failed optimizer group leaves no update for retry', async () => {
    const t = v => new Tensor(Float32Array.of(v))
    const a = t(1), b = t(3)
    a.grad = t(2)
    const sgd = p => new pg.nn.optim.SGD([p], {lr:.125})
    const left = sgd(a), right = sgd(b)
    const group = new pg.nn.optim.OptimizerGroup(left, right)
    try {
      for (const mode of ['scheduleStep', 'step', 'stepAsync']) {
        let rejected = false
        try { await group[mode]() } catch (e) { rejected = /no gradient/.test(e.message) }
        assert(rejected, 'missing second gradient should reject the group')
        assertClose(await a.toArrayAsync(), [1], 0)
      }
      b.grad = t(4)
      await Promise.all([left.stepAsync(), right.stepAsync()])
      assertClose(await a.toArrayAsync(), [.75], 0)
      assertClose(await b.toArrayAsync(), [2.5], 0)
    } finally { await group.dispose() }
  })

  await test('lifetime: RMSprop reads current gradients, square average and learning rate', async () => {
    for (const momentum of [0, .7]) {
      const p = new Tensor(Float32Array.of(.2, -.4, 1, -2)), g = new Tensor(new Float32Array(4))
      const lr = new Tensor(Float32Array.of(.003))
      const opt = new pg.nn.optim.RMSprop([p], {lr, alpha: .91, eps: .0001, momentum, weightDecay: .02})
      const f = pg.jitAsync(gradient => { p.grad = gradient; return opt.scheduleStep() })
      try {
        await p.realizeAsync(g, lr)
        let expected = [.2, -.4, 1, -2], square = [0, 0, 0, 0], velocity = [0, 0, 0, 0]
        for (let i = 0; i < 8; i++) {
          const rate = i < 4 ? .003 : .001, gradient = [i/10, -i/20, 1e-6, .3-i/10]
          await lr.copyFromAsync(Float32Array.of(rate)); await g.copyFromAsync(Float32Array.from(gradient))
          await f(g)
          expected = expected.map((x, j) => {
            const effective = gradient[j]+.02*x
            square[j] = .91*square[j]+.09*effective**2
            velocity[j] = momentum*velocity[j]+effective/(Math.sqrt(square[j])+.0001)
            return x-rate*velocity[j]
          })
          assertClose(await p.toArrayAsync(), expected, 2e-6)
          assertClose(await opt.squareAvg[0].toArrayAsync(), square, 2e-7)
          if (momentum) assertClose(await opt.momentumBuffer[0].toArrayAsync(), velocity, 2e-5)
        }
        assert(f.stats().replayCount === 6, 'RMSprop must replay')
      } finally { await f.dispose(); await opt.dispose(); await p.dispose(); await g.dispose(); await lr.dispose() }
    }
  })

  await test('lifetime: optimizer disposal preserves parameters and supplied learning rate', async () => {
    for (const name of ['SGD', 'Adam', 'AdamW', 'RMSprop']) {
      const p = new Tensor(Float32Array.of(1)), lr = new Tensor(Float32Array.of(.01))
      const g = new Tensor(Float32Array.of(.5)), opt = new pg.nn.optim[name]([p], {lr})
      try {
        p.grad = g
        await opt.stepAsync()
        const state = opt._stateArgs(), owned = [...(state.m || []), ...(state.v || []), state.bc1, state.bc2].filter(Boolean)
        await opt.dispose(); await opt.dispose()
        assert(owned.every(t => !t._tensor), 'optimizer retained owned state')
        assert(Number.isFinite(Number(await p.itemAsync())) && Number(await lr.itemAsync()) > 0, 'caller ownership')
        let rejected = false
        try { opt.scheduleStep() } catch (e) { rejected = e.message.includes('disposed') }
        assert(rejected, 'disposed optimizer accepted a step')
      } finally { await opt.dispose(); await p.dispose(); await g.dispose(); await lr.dispose() }
    }
  })

  await test('lifetime: optimizer disposal preserves replacement learning rates', async () => {
    for (const name of ['SGD', 'Adam', 'AdamW', 'RMSprop']) for (const ownsLR of [false, true]) {
      const p = new Tensor(Float32Array.of(1)), supplied = new Tensor(Float32Array.of(.01))
      const replacement = new Tensor(Float32Array.of(.02)), g = new Tensor(Float32Array.of(.5))
      const opt = new pg.nn.optim[name]([p], {lr: ownsLR ? .01 : supplied}), original = opt.lr
      try {
        opt.lr = replacement; p.grad = g
        await opt.stepAsync(); await opt.dispose()
        assert(!!replacement._tensor, 'disposed caller-owned replacement LR')
        assert(!!original._tensor === !ownsLR, 'disposed the wrong LR object')
      } finally {
        await opt.dispose()
        for (const t of [p, supplied, replacement, original, g]) await t.dispose()
      }
    }
  })

  await test('lifetime: optimizer disposal preserves shared parameter gradients', async () => {
    for (const backward of [false, true]) {
      const p = new Tensor(Float32Array.of(1)), square = p.square(), loss = square.sum()
      const first = new pg.nn.optim.Adam([p]), second = new pg.nn.optim.SGD([p], {lr: .01})
      let gradient
      try {
        if (backward) loss.backward()
        else p.grad = new Tensor(Float32Array.of(.5))
        // Reading the public getter transfers private-gradient ownership, so
        // keep the wrapper without changing that flag for this disposal check.
        gradient = p._grad
        await first.dispose()
        assert(p._grad === gradient && !!gradient._tensor, 'disposed parameter gradient')
        await second.stepAsync()
        assertClose(await p.toArrayAsync(), [backward ? .98 : .995], 1e-7)
        await second.dispose()
        assert(p._grad === gradient && !!gradient._tensor, 'cleared shared parameter gradient')
      } finally {
        await first.dispose(); await second.dispose()
        for (const t of [p, square, loss, gradient]) if (t) await t.dispose()
      }
    }
  })

  await test('lifetime: optimizer group disposal drains pending steps and preserves borrowed tensors', async () => {
    const p = new Tensor(Float32Array.of(1)), q = new Tensor(Float32Array.of(2))
    const lr = new Tensor(Float32Array.of(.01)), gp = new Tensor(Float32Array.of(.5)), gq = new Tensor(Float32Array.of(1))
    const first = new pg.nn.optim.SGD([p], {lr}), second = new pg.nn.optim.RMSprop([q])
    const group = new pg.nn.optim.OptimizerGroup(first, second)
    let pending
    try {
      p.grad = gp; q.grad = gq
      const states = [...second.squareAvg, second.lr]
      pending = group.stepAsync()
      const closing = group.dispose()
      assert(group.dispose() === closing, 'group disposal did not join pending cleanup')
      await closing; await pending
      assert(states.every(t => !t._tensor), 'group retained optimizer state')
      assert(p._grad === gp && q._grad === gq, 'group cleared parameter gradients')
      assertClose(await p.toArrayAsync(), [.995], 1e-7)
      assertClose(await q.toArrayAsync(), [1.9], 1e-6)
      assert(Number(await lr.itemAsync()) > 0, 'group disposed borrowed LR')
      for (const opt of [first, second, group]) {
        let rejected = false
        try { opt.scheduleStep() } catch (e) { rejected = /disposed/.test(e.message) }
        assert(rejected, 'disposed optimizer or group accepted a step')
      }
      const duplicate = new pg.nn.optim.OptimizerGroup(first, first)
      await duplicate.dispose(); await duplicate.dispose()
      const empty = new pg.nn.optim.OptimizerGroup()
      await empty.dispose()
      let rejected = false
      try { empty.scheduleStep() } catch (e) { rejected = /disposed/.test(e.message) }
      assert(rejected, 'disposed empty group accepted a step')
    } finally {
      if (pending) await pending
      if (group.dispose) await group.dispose()
      await first.dispose(); await second.dispose()
      for (const t of [p, q, lr, gp, gq]) await t.dispose()
    }
  })

  await test('lifetime: optimizer group completes cleanup when a child fails', async () => {
    const p = new Tensor(Float32Array.of(1)), q = new Tensor(Float32Array.of(2))
    const first = new pg.nn.optim.SGD([p]), second = new pg.nn.optim.Adam([q])
    const group = new pg.nn.optim.OptimizerGroup(first, second)
    const failure = new Error('injected child disposal failure'), closeFirst = first.dispose.bind(first)
    const pending = second.lr.realizeAsync(...second.m, ...second.v)
    first.dispose = () => { closeFirst(); throw failure }
    try {
      const closing = group.dispose()
      assert(group.dispose() === closing, 'failed group disposal was not shared')
      let caught
      try { await closing } catch (error) { caught = error }
      assert(caught === failure, 'group lost the child error')
      assert(second._disposed && !second.lr._tensor && second.m.every(t => !t._tensor), 'child cleanup remained pending')
      await pending
      assertClose(await p.toArrayAsync(), [1])
    } finally {
      await pending
      await closeFirst(); await second.dispose()
      await p.dispose(); await q.dispose()
    }
  })

  await test('lifetime: tidy bounds eager training and preserves parameter gradients', async () => {
    const model = new pg.nn.Linear(2, 1)
    const opt = new pg.nn.SGD(pg.nn.getParameters(model), { lr: 0.01 })
    const x = new Tensor([[1, 2], [3, 4]], {dtype: 'float32'})
    const y = new Tensor([[5], [11]], {dtype: 'float32'})
    let first, last, baseline, prediction
    const gpu = pg.device === 'webgpu'
    try {
      for (let i = 0; i < 40; i++) {
        const build = () => {
          opt.zeroGrad()
          prediction = model.call(x)
          const loss = prediction.sub(y).square().mean()
          loss.backward()
          return loss
        }
        const value = gpu ? await Tensor.tidyAsync(async () => {
          const loss = build()
          const value = await loss.itemAsync()
          await opt.stepAsync()
          return value
        }) : Tensor.tidy(() => {
          const loss = build()
          const value = loss.item()
          opt.step()
          return value
        })
        if (!i) first = value
        last = value
        assert(!prediction._tensor, 'temporary prediction survived')
        for (const t of [...opt.params, x, y]) assert(t._grad?._tensor, 'lost gradient')
        const count = pg.stats().coreStats.tensorRecords
        if (i === 3) baseline = count
        if (i > 3) assert(count <= baseline, 'training raised live record count')
      }
      assert(last < first, 'training failed')
    } finally {
      await opt.dispose()
      for (const t of [...opt.params, x, y]) await t.dispose()
    }
  })

  await test('lifetime: tidyAsync transfers returned tensors and cleans up errors', async () => {
    const x = new Tensor([2], {dtype:'float32'})
    let temp, reduction, failed, overlap = false
    const out = await Tensor.tidyAsync(async () => {
      temp = x.square()
      const y = temp.mul(2)
      reduction = y.sum()
      reduction.backward()
      const grad = temp.grad
      await Promise.resolve()
      assert(temp._tensor && reduction._tensor, 'released before callback completed')
      try { await Tensor.tidyAsync(() => x) } catch (e) { overlap = /overlap/.test(e.message) }
      return [y, grad]
    })
    assert(overlap && x._tensor)
    assert(!temp._tensor && !reduction._tensor, 'unreturned intermediates survived')
    assert(out[0]._tensor && out[1]._tensor, 'returned tensor or gradient was released')
    assertClose(await out[0].toArrayAsync(), [8])
    assertClose(await out[1].toArrayAsync(), [2])
    assertClose(await x.grad.toArrayAsync(), [8])
    let caught = false
    try {
      await Tensor.tidyAsync(async () => { failed = x.add(2); throw new Error('test failure') })
    } catch (e) { caught = e.message === 'test failure' }
    assert(caught && !failed._tensor)
    for (const t of [...out, x.grad, x]) await t.dispose()
  })

  if (pg.device !== 'webgpu') await test('lifetime: tidy nests, handles aliases and restores after throws', () => {
    const x = new Tensor([2], {dtype:'float32'})
    const a = x.square()
    a.sum().backward()
    let alias, escaped, inner, temp, caught = false
    const saved = Tensor.tidy(keep => {
      alias = x.square()
      alias.sum().backward()
      escaped = keep(x.add(1))
      inner = Tensor.tidy(() => alias.add(4))
      Tensor.tidy(() => { inner.sum().backward() })
      assert(inner._grad?._tensor)
      return [alias.grad, inner.add(1)]
    })
    assert(!alias._tensor && !inner._tensor)
    assertClose(saved[0].toArray(), [2])
    assertClose(saved[1].toArray(), [9])
    assertClose(a.grad.toArray(), [3])
    assertClose(escaped.toArray(), [3])
    try { Tensor.tidy(() => { temp = x.add(1); throw new Error('test failure') }) }
    catch (e) { caught = e.message === 'test failure' }
    assert(caught && !temp._tensor)
    let invalid
    try { Tensor.tidy(() => [invalid = x.square(), new Map()]) }
    catch (e) { assert(e instanceof TypeError) }
    assert(!invalid._tensor, 'partially validated return leaked a tensor')
    let ran = false
    try { Tensor.tidy(async () => { ran = true }) } catch (e) { assert(/tidyAsync/.test(e.message)) }
    assert(!ran)
    for (const t of [...saved, escaped, a.grad, a, x]) t.dispose()
  })

  await test('lifetime: tidyAsync never collects unrelated work while suspended', async () => {
    let finish, temp, late
    const barrier = new Promise(resolve => { finish = resolve })
    const pending = Tensor.tidyAsync(async () => {
      temp = Tensor.ones(2)
      await barrier
      late = temp.add(1)
    })
    const other = Tensor.ones(2)
    finish()
    await pending
    assert(!temp._tensor && other._tensor, 'unrelated tensor released')
    assertClose(await late.toArrayAsync(), [2, 2])
    await late.dispose()
    await other.dispose()
  })

  if (pg.device !== 'webgpu') await test('lifetime: tidy respects JIT ownership during capture', () => {
    const x = new Tensor([2], {dtype:'float32'})
    const fn = pg.jit(a => a.square())
    try {
      for (let i = 0; i < 3; i++) {
        const value = Tensor.tidy(() => fn(x).item())
        assert(value === 4)
      }
    } finally { fn.dispose(); x.dispose() }
  })

  await test('lifetime: training releases unexposed gradients without waiting for GC', async () => {
    const p = new Tensor([0.5, 0.25], {dtype: 'float32'})
    await p.realizeAsync()
    const opt = new pg.nn.optim.SGD([p], {lr: 0.01})
    let baseline
    try {
      for (let i = 0; i < 30; i++) {
        const square = p.square()
        const loss = square.sum()
        let privateGrads = []
        try {
          loss.backward()
          privateGrads = [p._grad, square._grad, loss._grad].filter(Boolean)
          await opt.stepAsync()
        } finally {
          await loss.dispose()
          await square.dispose()
          opt.zeroGrad()
        }
        assert(privateGrads.every(g => !g._tensor), 'private gradient was not released')
        const count = pg.stats().coreStats.tensorRecords
        if (i === 3) baseline = count
        if (i > 3) assert(count <= baseline, `Tensor records grew: ${baseline} -> ${count}`)
      }
    } finally {
      await p.dispose()
      await opt.lr.dispose()
    }
  })

  await test('lifetime: clearing gradients preserves caller-owned and exposed Tensors', async () => {
    const p = new Tensor([2], {dtype: 'float32'})
    const square = p.square()
    const loss = square.sum()
    loss.backward()
    const held = p.grad
    const opt = new pg.nn.optim.SGD([p], {lr: 0.01})
    opt.zeroGrad()
    assertClose(await held.toArrayAsync(), [4])
    p.grad = held
    const privateClone = p.clone()
    const privateGrad = privateClone._grad
    await privateClone.dispose()
    assert(!privateGrad._tensor, 'clone retained its private gradient')
    const cloned = p.clone()
    const clonedGrad = cloned.grad
    await cloned.dispose()
    await p.dispose()
    assertClose(await held.toArrayAsync(), [4])
    assertClose(await clonedGrad.toArrayAsync(), [4])
    await clonedGrad.dispose()
    await held.dispose()
    await loss.dispose()
    await square.dispose()
    await opt.lr.dispose()
  })

  await test('lifetime: moving gradients preserves exposed values and releases private copies', async () => {
    const p = new Tensor([2], {dtype: 'float32'})
    await p.realizeAsync()
    const square = p.square(), loss = square.sum()
    loss.backward()
    const oldGrad = p._grad
    p.to_(p.device)
    assert(p._grad === oldGrad && oldGrad._tensor, 'same-device transfer changed gradient ownership')
    const destination = pg.device === 'interp' || pg.device === 'webgpu' ? 'cpu' : 'interp'
    p.to_(destination)
    assert(!oldGrad._tensor, 'in-place transfer retained an unexposed gradient')
    const moved = p.grad
    await p.dispose()
    assertClose(await moved.toArrayAsync(), [4])
    await moved.dispose()
    await loss.dispose()
    await square.dispose()
  })

  await test('AdamW snake-case weight decay reaches the shared update graph', async () => {
    const p = new Tensor([1], {dtype: 'float32'}); p._grad = new Tensor([0], {dtype: 'float32'})
    const opt = new pg.nn.optim.AdamW([p], {lr: 0.1, weight_decay: 0.2})
    await opt.step()
    assertClose(await p.toArray(), [0.98])
  })

  await test('nn.optim API surface mirrors tinygrad names', async () => {
    assert(typeof pg.nn.optim.Optimizer === 'function', 'missing Optimizer')
    assert(typeof pg.nn.optim.OptimizerGroup === 'function', 'missing OptimizerGroup')
    assert(typeof pg.nn.optim.SGD === 'function', 'missing SGD')
    assert(typeof pg.nn.optim.Adam === 'function', 'missing Adam')
    assert(typeof pg.nn.optim.AdamW === 'function', 'missing AdamW')
  })

  await test('optimizer partitions parameters with isParam', async () => {
    const frozen = new Tensor([1], { dtype: 'float32' }).is_param_(false)
    const trainable = new Tensor([2], { dtype: 'float32' })
    const opt = new pg.nn.optim.SGD([frozen, trainable], { lr: 0.1 })
    assert(opt.params.length === 1 && opt.params[0] === trainable, 'trainable parameter mismatch')
    assert(opt.buffers.length === 1 && opt.buffers[0] === frozen, 'frozen buffer mismatch')
  })

  await test('SGD standalone step uses shared optimizer graph builder', async () => {
    const p = new Tensor([1], { dtype: 'float32' })
    p._grad = new Tensor([2], { dtype: 'float32' })
    const opt = new pg.nn.optim.SGD([p], { lr: 0.1 })
    await opt.step()
    assertClose(await p.toArray(), [0.8])
    opt.zeroGrad()
    assert(p.grad == null, 'zeroGrad should clear parameter gradients')
  })

  await test('SGD momentum state is part of scheduled effects', async () => {
    const p = new Tensor([1], { dtype: 'float32' })
    p._grad = new Tensor([2], { dtype: 'float32' })
    const opt = new pg.nn.optim.SGD([p], { lr: 0.1, momentum: 0.9 })
    const scheduled = opt.scheduleStep()
    assert(scheduled.length === 2, 'SGD momentum should schedule state and parameter')
    assert(scheduled[0] === opt.b[0], 'momentum state should be scheduled first')
    assert(scheduled[1] === p, 'parameter should be scheduled after momentum state')
    await scheduled[0].realize(...scheduled.slice(1))
    assertClose(await p.toArray(), [0.8])
    assertClose(await opt.b[0].toArray(), [2])
  })

  await test('SGD momentum commits lazy backward gradient before view state assign', async () => {
    const p = await new Tensor([1], { dtype: 'float32' }).realize()
    const x = await new Tensor([1], { dtype: 'float32' }).realize()
    const opt = new pg.nn.optim.SGD([p], {
      lr: 0.02, momentum: 0.85, nesterov: true, weightDecay: 0, fused: false
    })
    const loss = p.mul(x).sum()
    opt.zeroGrad()
    await loss.backward()
    const scheduled = opt.scheduleStep()
    await scheduled[0].realize(...scheduled.slice(1))
    assertClose(await opt.b[0].toArray(), [1])
    assertClose(await p.toArray(), [0.963])
  })

  await test('SGD vector momentum state is writable and elementwise', async () => {
    const p = await new Tensor([1, 2], { dtype: 'float32' }).realize()
    p._grad = new Tensor([0.25, -0.5])
    const opt = new pg.nn.optim.SGD([p], {
      lr: 0.1, momentum: 0.9, nesterov: true, weightDecay: 0.1, fused: false
    })
    const scheduled = opt.scheduleStep()
    assert(scheduled[0] === opt.b[0], 'momentum state should be scheduled first')
    assert(scheduled[1] === p, 'parameter should depend on scheduled momentum state')
    await scheduled[0].realize(...scheduled.slice(1))
    assertClose(await opt.b[0].toArray(), [0.35, -0.3])
    assertClose(await p.toArray(), [0.9335, 2.057])
  })

  if (pg.caps.f16 !== false) await test('Adam accumulates half gradients in float32', async () => {
    const p = new Tensor([0], { dtype: 'float16' })
    p.grad = new Tensor([1 / 256], { dtype: 'float16' })
    const opt = new pg.nn.optim.Adam([p], { lr: .001 })
    try {
      await opt.stepAsync()
      assertClose(await opt.v[0].toArrayAsync(), [.001 / 65536], 1e-13)
      assertClose(await p.toArrayAsync(), [-.0010004043579101562], 0)
    } finally {
      opt.dispose()
      p.dispose()
    }
  })

  if (pg.caps.f16 !== false) for (const [name, opts, expected] of [['LARS', { tcoef: .5 }, 480], ['LAMB', {}, 448]]) {
    await test(name + ' computes half trust norms in float32', async () => {
      const p = new Tensor([512, 512], { dtype: 'float16' })
      p.grad = new Tensor([1, 1], { dtype: 'float16' })
      const opt = new pg.nn.optim[name]([p], { lr: .125, weightDecay: 0, ...opts })
      try {
        await opt.stepAsync()
        assertClose(await p.toArrayAsync(), [expected, expected], 0)
      } finally {
        opt.dispose()
        p.dispose()
      }
    })
  }

  await test('Adam rejects invalid betas before changing optimizer state', async () => {
    for (const kind of ['Adam', 'AdamW', 'LAMB']) {
      const p = new Tensor(Float32Array.of(1)), g = new Tensor(Float32Array.of(2))
      const opt = new pg.nn.optim[kind]([p], {lr: .01})
      try {
        p.grad = g
        await opt.stepAsync()
        const state = [p, ...opt.m, ...opt.v, opt.b1_t, opt.b2_t]
        const before = []
        for (const t of state) before.push(await t.toArrayAsync())
        for (const i of [1, 2]) {
          for (const bad of [-1, .99999999, 1, 2, Infinity, NaN]) {
            opt['b' + i] = bad
            let message = ''
            try { await opt.stepAsync() } catch (e) { message = e.message }
            assert(message.includes('beta' + i + '=') && message.includes('[0, 1)') &&
              message.includes('FP32'), kind + ' gave ' + message)
          }
          opt['b' + i] = 0
        }
        for (const [i, t] of state.entries()) assertClose(await t.toArrayAsync(), before[i], 0)
        await opt.stepAsync()
        assert((await p.toArrayAsync())[0] < before[0][0], kind + ' did not retry')
        for (const t of [opt.b1_t, opt.b2_t]) assertClose(await t.toArrayAsync(), [0], 0)
      } finally { await opt.dispose(); p.dispose(); g.dispose() }
    }
  })

  await test('Adam keeps a zero gradient finite with a tiny epsilon', async () => {
    const p = new Tensor([0, 0], { dtype: 'float32' })
    p._grad = new Tensor([0, 1], { dtype: 'float32' })
    const opt = new pg.nn.optim.Adam([p], { lr: .001, b1: 1 - 2 ** -24, eps: 2 ** -126 })
    await opt.stepAsync()
    const [x, y] = await p.toArrayAsync()
    assert(x === 0 && Math.abs(y + .001) < 1e-8, 'invalid Adam update with tiny epsilon')
  })

  await test('Adam updates beta-power and moment state in graph', async () => {
    const p = new Tensor([1], { dtype: 'float32' })
    p._grad = new Tensor([1], { dtype: 'float32' })
    const opt = new pg.nn.optim.Adam([p], { lr: 0.1 })
    const scheduled = opt.scheduleStep()
    assert(scheduled.length === 5, 'Adam should schedule four state tensors and one parameter')
    assert(scheduled[0] === opt.b1_t, 'Adam beta1 power should be scheduled first')
    assert(scheduled[1] === opt.b2_t, 'Adam beta2 power should be scheduled second')
    assert(scheduled[2] === opt.m[0], 'Adam first moment should precede parameters')
    assert(scheduled[3] === opt.v[0], 'Adam second moment should precede parameters')
    assert(scheduled[4] === p, 'Adam parameter should be scheduled after state')
    await scheduled[0].realize(...scheduled.slice(1))
    assertClose(await opt.m[0].toArray(), [0.1])
    assertClose(await opt.v[0].toArray(), [0.001], 1e-6)
    assertClose(await opt.b1_t.toArray(), [0.9])
    assertClose(await opt.b2_t.toArray(), [0.999])
    assertClose(await p.toArray(), [0.9], 1e-4)
  })

  await test('AdamW weight decay is handled by shared update builder', async () => {
    const p = new Tensor([1], { dtype: 'float32' })
    p._grad = new Tensor([0], { dtype: 'float32' })
    const opt = new pg.nn.optim.AdamW([p], { lr: 0.1, weightDecay: 0.01 })
    await opt.step()
    assertClose(await p.toArray(), [0.999], 1e-4)
  })

  await test('SGD Adam and AdamW graphs read the current LR Tensor', async () => {
    const cases = [
      ['SGD', () => {
        const p = new Tensor([1], { dtype: 'float32' })
        p._grad = new Tensor([1], { dtype: 'float32' })
        return [p, new pg.nn.optim.SGD([p], { lr: 0.1 }), 0.8]
      }],
      ['Adam', () => {
        const p = new Tensor([1], { dtype: 'float32' })
        p._grad = new Tensor([1], { dtype: 'float32' })
        return [p, new pg.nn.optim.Adam([p], { lr: 0.1 }), 0.8]
      }],
      ['AdamW', () => {
        const p = new Tensor([1], { dtype: 'float32' })
        p._grad = new Tensor([0], { dtype: 'float32' })
        return [p, new pg.nn.optim.AdamW([p], { lr: 0.1, weightDecay: 0.01 }), 0.998]
      }]
    ]
    for (const [name, makeCase] of cases) {
      const [p, opt, expected] = makeCase()
      assert(opt.lr instanceof Tensor, `${name} LR must be a Tensor`)
      const scheduled = opt.scheduleStep()
      opt.lr.assign([0.2])
      await opt.lr.realize()
      await scheduled[0].realize(...scheduled.slice(1))
      assertClose(await p.toArray(), [expected], 1e-4)
    }
  })

  console.log(`\nOptimizer tests: ${passed} passed, ${failed} failed`)
  return { passed, failed }
}

module.exports = { runOptimTests }
