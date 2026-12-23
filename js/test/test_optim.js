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

  await test('lifetime: contracts: optimizer after forward preserves parameter roots', async () => {
    const m = new pg.nn.Linear(2, 3)
    const loss = m.call(new Tensor([[1., 2.]], {dtype: 'float32'})).sum()
    const opt = new pg.nn.optim.SGD([m.weight, m.bias], {lr:.125})
    loss.backward()
    assert(m.weight.grad && m.bias.grad, 'missing Linear gradient')
    await opt.stepAsync()
    assertClose(await m.weight.grad.toArrayAsync(), [1,2,1,2,1,2], 0)
    assertClose(await m.bias.grad.toArrayAsync(), [1,1,1], 0)
    await opt.dispose()

    const data = new Tensor(Float32Array.of(1,2))
    await data.realizeAsync()
    const w = data.mul(.5)
    const tied = w.add(w.mul(2)).sum()
    const other = new pg.nn.optim.SGD([w, w], {lr:.125})
    tied.backward()
    await other.stepAsync()
    assertClose(await w.toArrayAsync(), [.125,.625], 0)
    await other.dispose()
  })

  await test('lifetime: contracts: registered constant expressions are distinct parameters', async () => {
    for (const make of [() => Tensor.eye(2), () => Tensor.linspace(0,1,2)]) {
      const a = make().is_param_(true), b = make().is_param_(true)
      a.add(b.mul(3)).sum().backward()
      await a.grad.realizeAsync(b.grad)
      assertClose(await a.grad.toArrayAsync(), Array(a.numel()).fill(1), 0)
      assertClose(await b.grad.toArrayAsync(), Array(b.numel()).fill(3), 0)
    }
  })

  await test('lifetime: contracts: independent parameters from equal expressions', async () => {
    for (const explicit of [true, false]) {
      const s = new Tensor(Float32Array.of(1,2))
      await s.realizeAsync()
      const a = s.mul(.5), b = s.mul(.5)
      await a.realizeAsync(b)
      if (explicit) { a.is_param_(true); b.is_param_(true) }
      const opt = explicit ? null : new pg.nn.optim.SGD([a, b], {lr:.125})
      a.add(b.mul(3)).sum().backward()
      await a.grad.realizeAsync(b.grad)
      assertClose(await a.grad.toArrayAsync(), [1,1], 0)
      assertClose(await b.grad.toArrayAsync(), [3,3], 0)
      if (opt) {
        await opt.stepAsync()
        assertClose(await a.toArrayAsync(), [.375,.875], 0)
        assertClose(await b.toArrayAsync(), [.125,.625], 0)
        await opt.dispose()
      }
    }
  })

  await test('lifetime: contracts: separate optimizers and a later equal initializer', async () => {
    const data = new Tensor(Float32Array.of(1,2))
    await data.realizeAsync()
    const a = data.mul(.5)
    const first = new pg.nn.optim.SGD([a], {lr:.125})
    const b = data.mul(.5)
    const second = new pg.nn.optim.SGD([b], {lr:.125})
    const group = new pg.nn.optim.OptimizerGroup(first, second)
    a.add(b.mul(3)).sum().backward()
    await group.stepAsync()
    assertClose(await a.toArrayAsync(), [.375,.875], 0)
    assertClose(await b.toArrayAsync(), [.125,.625], 0)
    await group.dispose()
  })

  await test('lifetime: contracts: concurrent steps keep submitted gradients and rates', async () => {
    const a = new Tensor(Float32Array.of(1,2)), b = new Tensor(Float32Array.of(3,4))
    await a.realizeAsync(b)
    const p = new pg.nn.optim.SGD([a], {lr:.125}), q = new pg.nn.optim.SGD([b], {lr:.125})
    a.square().sum().backward()
    b.square().sum().backward()
    const first = p.stepAsync(), second = q.stepAsync()
    if (pg.device === 'webgpu') {
      for (const action of [() => a.copyFrom([7,9]), () => a.copyFromAsync([7,9]), () => a.toArrayAsync()]) {
        let failure
        try { await action() } catch (error) { failure = error }
        assert(failure && /pending optimizer/.test(failure.message), 'host access during step')
      }
    }
    q.zeroGrad()
    q.lr = new Tensor(Float32Array.of(.25))
    await Promise.all([first, second, q.dispose()])
    assertClose(await a.toArrayAsync(), [.75,1.5], 0)
    assertClose(await b.toArrayAsync(), [2.25,3], 0)
    await p.dispose()
  })

  await test('lifetime: contracts: jointly realized accumulators remain independent', async () => {
    const a = new Tensor(Float32Array.of(1,2)), b = new Tensor(Float32Array.of(3,4))
    const x = new Tensor(Float32Array.of(2,3))
    await a.realizeAsync(b, x)
    const p = new pg.nn.optim.SGD([a,b], {lr:.125})
    a.add(b).mul(x.square()).sum().backward()
    a.mul(x.square()).sum().backward()
    await a.grad.realizeAsync(b.grad)
    await p.stepAsync()
    assertClose(await a.toArrayAsync(), [0,-.25], 0)
    assertClose(await b.toArrayAsync(), [2.5,2.875], 0)
    await p.dispose()
  })

  await test('lifetime: contracts: rejected optimizer steps leave no pending updates', async () => {
    for (const mode of ['scheduleStep', 'step', 'stepAsync']) {
      const a = new Tensor(Float32Array.of(1,2)), b = new Tensor(Float32Array.of(3,4))
      await a.realizeAsync(b)
      const group = new pg.nn.optim.OptimizerGroup(
        new pg.nn.optim.SGD([a], {lr:.125}), new pg.nn.optim.SGD([b], {lr:.125}))
      a.grad = b
      let failure
      try { await group[mode]() } catch (error) { failure = error }
      assert(failure && /no gradient/.test(failure.message))
      assertClose(await a.toArrayAsync(), [1,2], 0)
      assertClose(await b.toArrayAsync(), [3,4], 0)
      await group.dispose()
    }
    const a = new Tensor(Float32Array.of(1,2)), b = new Tensor(Float32Array.of(3,4))
    await a.realizeAsync(b)
    const opt = new pg.nn.optim.SGD([a,b], {lr:.125})
    a.mul(b).sum().backward()
    let failure
    try { await opt.stepAsync() } catch (error) { failure = error }
    assert(failure && /cycle|realize/i.test(failure.message), String(failure))
    assertClose(await b.toArrayAsync(), [3,4], 0)
    assertClose(await a.toArrayAsync(), [1,2], 0)
    await a.grad.realizeAsync(b.grad)
    await opt.stepAsync()
    assertClose(await a.toArrayAsync(), [.625,1.5], 0)
    assertClose(await b.toArrayAsync(), [2.875,3.75], 0)
    await opt.dispose()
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
