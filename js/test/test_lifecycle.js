'use strict'

// Run the same public-API state transitions without the browser's sync-to-async
// test adapter. A cleanup flag alone does not establish completion or ownership.
async function runLifecycleTests(create, {filter = ''} = {}) {
  let passed = 0, failed = 0
  const assert = (value, message) => { if (!value) throw Error(message) }
  const equal = (actual, expected) => assert(JSON.stringify(actual) === JSON.stringify(expected), `${JSON.stringify(actual)} != ${JSON.stringify(expected)}`)
  const reject = async (fn, pattern) => {
    let error
    try { await fn() } catch (e) { error = e }
    assert(error && pattern.test(error.message), `expected ${pattern}, got ${error?.message || 'success'}`)
  }
  const test = async (name, fn) => {
    if (filter && !name.includes(filter)) return
    const rt = await create({logical:'always'})
    try { await fn(rt); passed++; console.log('  [PASS] lifecycle: ' + name) }
    catch (e) { failed++; console.log('  [FAIL] lifecycle: ' + name + ': ' + e.message) }
    finally { await rt.dispose() }
  }
  const input = async rt => { const x = new rt.Tensor([1,2,3]); await x.realizeAsync(); return x }
  const usable = rt => { rt.stats(); rt.collect() }

  await test('capture survives many disposed Tensor wrappers', async rt => {
    // Keep wrappers reachable so host GC timing cannot hide registry growth.
    // The C owners are already released. They must not enter a JIT snapshot.
    const disposed = []
    for (let i = 0; i < 150000; i++) {
      const tensor = new rt.Tensor(0)
      await tensor.dispose()
      disposed.push(tensor)
    }
    const x = await input(rt)
    const f = await rt.compileAsync(v => v.add(1), [x])
    try {
      equal(Array.from(await (await f.call(x)).toArrayAsync()), [2,3,4])
      assert(disposed.length === 150000, 'disposed wrappers were not retained')
      assert(rt.Tensor._liveTensorSnapshot().every(t => t._tensor), 'snapshot retained disposed wrappers')
    } finally { await f.dispose(); await x.dispose() }
  })

  await test('compiled disposal completes before runtime reuse', async rt => {
    const x = await input(rt), f = await rt.compileAsync(v => v.add(1), [x])
    const first = f.dispose(), repeated = f.dispose()
    assert(first === repeated, 'repeat dispose lost completion')
    await repeated
    usable(rt)
    const model = await rt.Model.fromTensors({inputs:{x}, outputs:{y:x.add(1)}})
    try { equal(Array.from((await model.callAsync('forward', {x:new Int32Array([1,2,3])})).y), [2,3,4]) }
    finally { await model.dispose() }
    await reject(() => f.run([x]), /disposed/)
    await x.dispose()
  })

  await test('compiled disposal preserves an admitted replay', async rt => {
    const x = await input(rt), f = await rt.compileAsync(v => v.add(1), [x])
    const pending = f.run([x]), closing = f.dispose()
    pending.catch(() => {})
    assert(closing === f.dispose(), 'repeat dispose lost completion')
    const output = await pending
    await closing
    assert(output, 'compiled call lost its Tensor')
    equal(Array.from(await output.toArrayAsync()), [2,3,4])
    usable(rt)
    await x.dispose()
  })

  for (const api of ['compile', 'compileAsync']) for (const phase of ['warmup', 'capture', 'empty'])
    await test(`${api} ${phase} failure retires unpublished owner`, async rt => {
      const x = await input(rt), before = rt.stats().jit.liveCount
      if (api === 'compile' && rt._usesAsyncHostBridge()) {
        await reject(() => rt.compile(v => v.add(1), [x]), /async/)
        equal(rt.stats().jit.liveCount, before)
      } else for (let attempt = 0; attempt < 3; attempt++) {
        let calls = 0
        const fn = v => {
          calls++
          if ((phase === 'warmup' && calls === 1) || (phase === 'capture' && calls === 2)) throw Error('author failed')
          return phase === 'empty' ? v : v.add(1)
        }
        await reject(() => rt[api](fn, [x]), /author failed|didn't jit anything/)
        equal(rt.stats().jit.liveCount, before)
        usable(rt)
      }
      await x.dispose()
    })

  for (const action of ['dispose', 'reset']) for (const phase of ['warmup', 'capture', 'replay'])
    await test(`direct JIT ${action} preserves pending ${phase}`, async rt => {
      const x = await input(rt), f = rt.jitAsync(v => v.add(1))
      try {
        if (phase !== 'warmup') await f(x)
        if (phase === 'replay') await f(x)
        const pending = f(x), first = f[action](), repeated = f[action]()
        pending.catch(() => {}) // Retain failure evidence even if a completion assertion fails first.
        assert(first === repeated, 'repeat cleanup lost completion')
        const output = await pending
        await repeated
        assert(output, 'pending call lost its Tensor')
        equal(Array.from(await output.toArrayAsync()), [2,3,4])
        usable(rt)
        if (action === 'reset') equal(Array.from(await (await f(x)).toArrayAsync()), [2,3,4])
        else await reject(() => f(x), /disposed/)
      } finally { await f.dispose(); await x.dispose() }
    })

  await test('overlapping calls reject without corrupting capture state', async rt => {
    const x = await input(rt), f = rt.jitAsync(v => v.add(1))
    try {
      const results = await Promise.allSettled([f(x), f(x)])
      equal(results.map(r => r.status), ['fulfilled','rejected'])
      assert(/active call|concurrent/.test(results[1].reason.message), 'missing concurrent-call diagnostic')
      for (let i = 0; i < 3; i++) equal(Array.from(await (await f(x)).toArrayAsync()), [2,3,4])
    } finally { await f.dispose(); await x.dispose() }
  })

  await test('synchronous capture rejects a foreign scalar and retries', async rt => {
    const other = await create({device:'cpu'})
    const x = new rt.Tensor([1]), scalar = new other.Tensor([10])
    let foreign = true
    const author = v => v.add(foreign ? scalar.item() : 2)
    const f = rt._usesAsyncHostBridge() ? rt.jitAsync(author) : rt.jit(author)
    const run = async () => (await f(x)).itemAsync()
    try {
      await x.realizeAsync()
      equal(await run(), 11)
      await reject(run, /baked in/)
      scalar.copyFrom(new Int32Array([20]))
      equal(scalar.item(), 20)
      foreign = false
      equal(await run(), 3)
      equal(await run(), 3)
    } finally { await f.dispose(); await x.dispose(); await other.dispose() }
  })

  await test('async capture rejects foreign readback at admission', async rt => {
    const other = await create(), x = await input(rt)
    const scalar = new other.Tensor([10])
    await scalar.realizeAsync()
    let check = false
    const f = rt.jitAsync(async v => {
      if (check) {
        const reads = [scalar.itemAsync(), scalar.toArrayAsync(), scalar.tolistAsync(),
          scalar.toTypedArrayAsync(), other.Tensor.toTypedArraysAsync(scalar)]
        for (const result of await Promise.allSettled(reads)) {
          assert(result.status === 'rejected' && /baked in/.test(result.reason.message),
            'foreign read was admitted on the capture author stack')
        }
        throw Error('author retry')
      }
      return v.add(1)
    })
    try {
      await f(x)
      check = true
      await reject(() => f(x), /author retry/)
      equal(await scalar.itemAsync(), 10)
      check = false
      for (let i = 0; i < 2; i++) equal(Array.from(await (await f(x)).toArrayAsync()), [2,3,4])
    } finally { await f.dispose(); await x.dispose(); await other.dispose() }
  })

  await test('capture in one runtime permits another runtime read', async rt => {
    const other = await create(), x = await input(rt), y = await input(other)
    let release, began, hold = false
    const gate = new Promise(r => { release = r }), entered = new Promise(r => { began = r })
    const f = rt.jitAsync(async v => { if (hold) { began(); await gate } return v.add(1) })
    let pending
    try {
      await f(x); hold = true; pending = f(x); await entered
      equal(Array.from(await y.toArrayAsync()), [1,2,3])
      equal(Array.from(await (await y.add(1).realizeAsync()).toArrayAsync()), [2,3,4])
      release(); await pending
    } finally { release(); if (pending) await pending; await f.dispose(); await other.dispose(); await x.dispose() }
  })

  for (const dtype of ['int32', 'float32']) await test(`${dtype} intermediate state realize before await survives warmup capture replay`, async rt => {
    const x = new rt.Tensor([1,2,3], {dtype}), cache = new rt.Tensor([0,0,0], {dtype})
    await x.realizeAsync()
    await cache.realizeAsync()
    let callbacks = 0
    const f = rt.jitAsync(async v => {
      callbacks++
      await cache.assign(cache.add(v)).realizeAsync()
      return cache.mul(2)
    })
    try {
      for (let i = 1; i <= 3; i++) {
        equal(Array.from(await (await f(x)).toArrayAsync()), [2*i,4*i,6*i])
        equal(Array.from(await cache.toArrayAsync()), [i,2*i,3*i])
      }
      equal(callbacks, 2)
      equal(f.scheduleCount, 2)
    } finally { await f.dispose(); await cache.dispose(); await x.dispose() }
  })

  await test('realize after callback await rejects and capture retries', async rt => {
    const x = await input(rt)
    let late = false
    const f = rt.jitAsync(async v => {
      const y = v.add(1)
      if (late) { await Promise.resolve(); await y.realizeAsync() }
      return y
    })
    try {
      await f(x); late = true
      await reject(() => f(x), /before.*first await.*lazily.*return.*Tensors/)
      equal(f.stats().captured, false)
      late = false
      for (let i = 0; i < 2; i++) equal(Array.from(await (await f(x)).toArrayAsync()), [2,3,4])
    } finally { await f.dispose(); await x.dispose() }
  })

  await test('open capture rejects unrelated execution without recording it', async rt => {
    const x = await input(rt), state = new rt.Tensor([10,10,10])
    await state.realizeAsync()
    const model = await rt.Model.fromTensors({inputs:{x}, outputs:{y:x.add(7)}})
    let release, began, hold = false
    const gate = new Promise(r => { release = r }), entered = new Promise(r => { began = r })
    const f = rt.jitAsync(async v => { if (hold) { began(); await gate } return v.add(1) })
    let pending
    try {
      await f(x); hold = true; pending = f(x); await entered
      const update = state.assign(state.add(1))
      await reject(() => update.realizeAsync(), /JIT capture/)
      await reject(() => x.toArrayAsync(), /JIT capture/)
      await reject(() => model.callAsync('forward', {x:new Int32Array([1,2,3])}), /JIT capture/)
      if (!rt._usesAsyncHostBridge()) {
        await reject(() => update.realize(), /JIT capture/)
        await reject(() => x.toArray(), /JIT capture/)
        await reject(() => model.call('forward', {x:new Int32Array([1,2,3])}), /JIT capture/)
      }
      release()
      equal(Array.from(await (await pending).toArrayAsync()), [2,3,4])
      equal(f.scheduleCount, 1)
      // Execute the rejected update once now. A contaminated capture would
      // have executed it already and would repeat it on the next replay.
      await update.realizeAsync()
      equal(Array.from(await state.toArrayAsync()), [11,11,11])
      await f(x)
      equal(Array.from(await state.toArrayAsync()), [11,11,11])
    } finally { release(); if (pending) await pending; await f.dispose(); await model.dispose(); await x.dispose(); await state.dispose() }
  })

  await test('capture rejects a second writer while the author is suspended', async rt => {
    const x = await input(rt), state = await input(rt)
    let release, began, hold = false
    const gate = new Promise(r => { release = r }), entered = new Promise(r => { began = r })
    const f = rt.jitAsync(async v => {
      state.assign(state.add(1))
      if (hold) { began(); await gate }
      return v.add(2)
    })
    let pending
    try {
      await f(x)
      hold = true
      pending = f(x)
      await entered
      await reject(() => state.assign(state.add(10)), /capture|assign/)
      release()
      await pending
      equal(Array.from(await state.toArrayAsync()), [3,4,5])
      await f(x)
      equal(Array.from(await state.toArrayAsync()), [4,5,6])
    } finally { release(); if (pending) await pending; await f.dispose(); await x.dispose(); await state.dispose() }
  })

  await test('synchronous callback closes CPU capture before yielding', async rt => {
    const x = await input(rt), f = rt.jitAsync(v => v.add(1))
    try {
      await f(x)
      const pending = f(x)
      if (rt._usesAsyncHostBridge()) {
        // GPU finalization includes asynchronous execution, so admission stays
        // closed until that operation completes.
        await reject(() => x.toArrayAsync(), /JIT capture/)
      } else equal(Array.from(x.toArray()), [1,2,3])
      await pending
    } finally { await f.dispose(); await x.dispose() }
  })

  await test('capture rollback drains an unawaited intermediate realize', async rt => {
    const x = await input(rt), cache = new rt.Tensor([0,0,0])
    await cache.realizeAsync()
    let fail = false
    const f = rt.jitAsync(v => {
      cache.assign(cache.add(v)).realizeAsync()
      if (fail) throw Error('author failed after enqueue')
      return cache.mul(2)
    })
    try {
      await f(x); fail = true
      await reject(() => f(x), /author failed after enqueue/)
      usable(rt)
      fail = false
      equal(Array.from(await (await f(x)).toArrayAsync()), [4,8,12])
      equal(Array.from(await (await f(x)).toArrayAsync()), [6,12,18])
    } finally { await f.dispose(); await cache.dispose(); await x.dispose() }
  })
  await test('failed factory preserves its error during runtime teardown', async rt => {
    const x = await input(rt), sentinel = Error('author rejected while closing')
    let begin, release
    const entered = new Promise(r => { begin = r }), gate = new Promise(r => { release = r })
    const pending = rt.compileAsync(async () => { begin(); await gate; throw sentinel }, [x])
    const outcome = pending.then(() => null, error => error)
    await entered
    const closing = rt.dispose()
    release()
    assert(await outcome === sentinel, 'factory replaced author error during cleanup')
    await closing
  })

  await test('explicit JIT close joins runtime teardown', async rt => {
    const x = await input(rt)
    let begin, release
    const entered = new Promise(r => { begin = r }), gate = new Promise(r => { release = r })
    const f = rt.jitAsync(async value => { begin(); await gate; return value.add(1) })
    const pending = f(x); pending.catch(() => {})
    await entered
    const closing = rt.dispose(), closed = f.dispose()
    assert(closing === rt.dispose(), 'repeat runtime dispose lost completion')
    release()
    await pending
    await closed
    await closing
    await reject(() => rt.jit(value => value), /disposed/)
  })

  for (const ownerKind of ['Tensor', 'UOp', 'Model']) await test(`${ownerKind} repeated disposal preserves completion`, async rt => {
    const x = await input(rt)
    let owner = x
    if (ownerKind === 'UOp') owner = x.uopPhysical
    if (ownerKind === 'Model') owner = await rt.Model.fromTensors({inputs:{x}, outputs:{y:x.add(1)}})
    const first = owner.dispose(), repeated = owner.dispose()
    assert(first === repeated, 'repeat dispose lost completion')
    await repeated
    usable(rt)
    if (owner !== x) await x.dispose()
  })

  const asyncOwners = await require('./test_async_lifecycle').runAsyncLifecycleTests(create, {filter})
  return {passed:passed + asyncOwners.passed, failed:failed + asyncOwners.failed}
}
module.exports = {runLifecycleTests}
