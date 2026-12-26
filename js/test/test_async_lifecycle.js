'use strict'

// This suite runs unchanged on native, Node Wasm and both browser backends.
// Do not install the browser's sync-to-async adapter: Promise completion and
// ownership at the public async boundary are the contracts under test.
async function runAsyncLifecycleTests(create, {filter = ''} = {}) {
  let passed = 0, failed = 0
  const assert = (ok, message) => { if (!ok) throw Error(message) }
  const equal = (a, b) => assert(JSON.stringify(a) === JSON.stringify(b), `${JSON.stringify(a)} != ${JSON.stringify(b)}`)
  const close = (a, b) => assert(Math.abs(a - b) < 1e-4, `${a} != ${b}`)
  const reject = async (fn, pattern) => {
    let error
    try { await fn() } catch (e) { error = e }
    assert(error && pattern.test(error.message), `expected ${pattern}, got ${error?.message || 'success'}`)
  }
  const owners = rt => rt.stats().coreStats.tensorRecords
  const usable = async rt => {
    rt.stats(); rt.collect()
    const t = new rt.Tensor(new Float32Array([7]))
    try { equal(Array.from(await t.toArrayAsync()), [7]) }
    finally { await t.dispose() }
  }
  const test = async (name, fn) => {
    name = 'async owners: ' + name
    if (filter && !name.includes(filter)) return
    const rt = await create({logical:'always'})
    try { await fn(rt); passed++; console.log('  [PASS] lifecycle: ' + name) }
    catch (e) { failed++; console.log('  [FAIL] lifecycle: ' + name + ': ' + e.message) }
    finally { await rt.dispose() }
  }
  const modelFixture = async rt => {
    const x = rt.Tensor.empty([1]), y = rt.Tensor.empty([1])
    const w = new rt.Tensor(new Float32Array([2]))
    const pendingModel = rt.Model.fromCallableAsync(({x}) => x.mul(w), {
      inputs:{x}, targets:{y}, params:{w}, loss:(out, {y}) => out.sub(y).square().mean()
    })
    // Retain author wrappers before yielding. Weak references may clear during
    // construction, leaving finalizers that change a later ownership baseline.
    const authorTensors = rt.Tensor._liveTensorSnapshot()
    const model = await pendingModel
    model.setOptimizer('sgd', 0.01)
    const inputs = [new rt.Tensor(new Float32Array([3])), new rt.Tensor(new Float32Array([4]))]
    await inputs[0].realizeAsync(inputs[1])
    // The Model owns its captured graph. Retire author temporaries explicitly
    // so finalizer timing cannot change the failure-test ownership baseline.
    const kept = new Set([...inputs, x, y, w])
    for (const tensor of authorTensors) if (!kept.has(tensor)) await tensor.dispose()
    return {model, inputs, dispose:async () => {
      await model.dispose()
      for (const t of [...inputs, x, y, w]) await t.dispose()
    }}
  }
  const checkOutput = async (result, expected) => {
    const out = result.output
    if (out && typeof out.toArrayAsync === 'function') {
      try { const values = await out.toArrayAsync(); equal(values.length, 1); close(values[0], expected) }
      finally { await out.dispose() }
    } else { equal(out.length, 1); close(out[0], expected) }
  }
  const methods = []
  for (const method of ['forwardAsync', 'callAsync']) for (const tensor of [false, true]) {
    methods.push({
      name:`${method} (${tensor ? 'Tensor' : 'array'} input)`,
      core:tensor ? 'callTensors' : 'callAndCollect',
      invoke:(f, i = 0) => {
        const io = {x:tensor ? f.inputs[i] : new Float32Array([3 + i])}
        return method === 'forwardAsync' ? f.model.forwardAsync(io) : f.model.callAsync('forward', io)
      },
      check:(f, result, i = 0) => checkOutput(result, 6 + 2 * i)
    })
  }
  methods.push({name:'callAsync (no readback)', core:'call',
    invoke:f => f.model.callAsync('forward', {x:new Float32Array([3])}, {readback:false}),
    check:async (f, result) => equal(result, {})})
  methods.push({name:'trainStepAsync', core:'trainStep',
    invoke:(f, i = 0) => f.model.trainStepAsync({x:new Float32Array([3 + i]), y:new Float32Array([0])}),
    check:async (f, result, i = 0) => close(result, i === 0 ? 36 : (1.64 * 4) ** 2)})
  methods.push({name:'saveAsync', core:'saveBundle', invoke:f => f.model.saveAsync(),
    check:async (f, bytes) => {
      assert(bytes instanceof Uint8Array && bytes.length > 0, 'save lost bundle bytes')
      const loaded = f.model._rt.Model.load(bytes)
      try { await checkOutput(await loaded.forwardAsync({x:new Float32Array([3])}), 6) }
      finally { await loaded.dispose() }
    }})
  methods.push({name:'readBufferAsync', core:'bufData', invoke:f => f.model.readBufferAsync('w'),
    check:async (f, result) => equal(Array.from(result), [2])})
  methods.push({name:'writeBufferAsync', core:'writeBuf',
    invoke:(f, i = 0) => f.model.writeBufferAsync('w', new Float32Array([4 + i])),
    check:async (f, result) => assert(result === f.model, 'write lost owner identity')})

  for (const method of methods) {
    await test(`Model.${method.name} pending disposal`, async rt => {
      const f = await modelFixture(rt)
      try {
        const pending = method.invoke(f), first = f.model.dispose(), repeated = f.model.dispose()
        pending.catch(() => {})
        assert(first === repeated, 'repeat dispose lost completion')
        await repeated
        await usable(rt)
        const result = await pending
        await method.check(f, result)
        assert(!f.model._handle && !f.model._owner, 'Model owner survived awaited disposal')
      } finally { await f.dispose() }
    })
    await test(`Model.${method.name} pending reset`, async rt => {
      const f = await modelFixture(rt)
      try {
        const pending = method.invoke(f), reset = f.model.resetTransientAsync()
        const [result] = await Promise.all([pending, reset])
        await usable(rt)
        await method.check(f, result)
        const expected = method.name === 'writeBufferAsync' ? 4 : method.name === 'trainStepAsync' ? 1.64 : 2
        close((await f.model.readBufferAsync('w'))[0], expected)
        await checkOutput(await f.model.forwardAsync({x:new Float32Array([3])}), 3 * expected)
      } finally { await f.dispose() }
    })
    await test(`Model.${method.name} concurrent calls`, async rt => {
      const f = await modelFixture(rt)
      try {
        const results = await Promise.all([method.invoke(f, 0), method.invoke(f, 1)])
        await method.check(f, results[0], 0)
        await method.check(f, results[1], 1)
        if (method.name === 'writeBufferAsync') equal(Array.from(await f.model.readBufferAsync('w')), [5])
        await usable(rt)
      } finally { await f.dispose() }
    })
    await test(`Model.${method.name} failure rollback`, async rt => {
      const f = await modelFixture(rt), api = rt._core.model
      const key = method.core === 'callAndCollect' && !api.callAndCollect ? 'call' : method.core
      const original = api[key], before = owners(rt), owner = f.model._owner
      // The Model backend facade accepts values or Promises. Exercise both
      // failure paths here, without replacing any native C ABI function.
      assert(typeof original === 'function', `missing backend method ${key}`)
      try {
        for (const fail of [
          () => { throw Error('injected model failure') },
          () => Promise.reject(Error('injected model failure'))
        ]) {
          api[key] = fail
          for (let i = 0; i < 3; i++) {
            await reject(() => method.invoke(f), /injected model failure/)
            equal(owners(rt), before)
            assert(f.model._owner === owner && owner.active, 'failure changed Model ownership')
            equal(f.model._activeAsync, 0)
            await usable(rt)
          }
        }
      } finally { api[key] = original }
      try { await method.check(f, await method.invoke(f)) }
      finally { await f.dispose() }
    })
    await test(`Model.${method.name} failed call then queued recovery`, async rt => {
      const f = await modelFixture(rt), api = rt._core.model
      const key = method.core === 'callAndCollect' && !api.callAndCollect ? 'call' : method.core
      const original = api[key], before = owners(rt)
      let calls = 0
      api[key] = function(...args) {
        if (++calls === 1) throw Error('injected first call failure')
        return original.apply(this, args)
      }
      try {
        const rejected = reject(() => method.invoke(f), /injected first call failure/)
        const recovery = method.invoke(f)
        const [,result] = await Promise.all([rejected, recovery])
        await method.check(f, result)
        equal(owners(rt), before)
        await usable(rt)
      } finally { api[key] = original; await f.dispose() }
    })
  }

  for (const method of ['realizeAsync', 'toArrayAsync', 'itemAsync']) for (const view of [false, true]) {
    const fixture = rt => {
      const base = new rt.Tensor(new Float32Array(method === 'itemAsync' ? [3] : [1,2,3,4]))
      const intermediate = view ? base.cast('int32') : base
      const shaped = view && method !== 'itemAsync' ? intermediate.reshape(2,2) : intermediate
      const tensor = shaped !== intermediate ? shaped.transpose() : shaped
      return {tensor, expected:method === 'itemAsync' ? [3] : view ? [1,3,2,4] : [1,2,3,4],
        dispose:async () => { for (const t of new Set([tensor, shaped, intermediate, base])) await t.dispose() }}
    }
    const check = (f, result) => {
      if (method === 'realizeAsync') assert(result === f.tensor, 'realize lost owner identity')
      else if (method === 'itemAsync') equal(result, f.expected[0])
      else equal(Array.from(result), f.expected)
    }
    const label = `Tensor.${method} (${view ? 'cast/view' : 'dense'})`
    await test(`${label} pending disposal`, async rt => {
      const f = fixture(rt)
      try {
        const pending = f.tensor[method](), first = f.tensor.dispose(), repeated = f.tensor.dispose()
        pending.catch(() => {})
        assert(first === repeated, 'repeat dispose lost completion')
        await repeated
        await usable(rt)
        const result = await pending
        check(f, result)
        assert(!f.tensor._tensor && !f.tensor._tensorOwner, 'Tensor owner survived awaited disposal')
      } finally { await f.dispose() }
    })
    await test(`${label} concurrent calls`, async rt => {
      const f = fixture(rt)
      try {
        const results = await Promise.all([f.tensor[method](), f.tensor[method]()])
        for (const result of results) check(f, result)
        // Establish the ownership baseline after initial realization has
        // retired constructor staging storage, then check a second overlap.
        const before = owners(rt)
        for (const result of await Promise.all([f.tensor[method](), f.tensor[method]()])) check(f, result)
        equal(owners(rt), before)
        await usable(rt)
      } finally { await f.dispose() }
    })
    await test(`${label} failure rollback`, async rt => {
      const f = fixture(rt), original = rt.Tensor._coreRealizeBatchAsync, before = owners(rt)
      // The async realization boundary is shared by all three public methods;
      // rejection occurs after readback casts/contiguity wrappers are allocated.
      rt.Tensor._coreRealizeBatchAsync = async () => { throw Error('injected tensor failure') }
      try {
        for (let i = 0; i < 3; i++) {
          await reject(() => f.tensor[method](), /injected tensor failure/)
          equal(owners(rt), before)
          assert(f.tensor._tensorOwner.active, 'failure retired input owner')
          // Check the admission lease synchronously, without hiding a pending
          // completion behind an unrelated awaited operation.
          rt.stats(); rt.collect()
        }
      } finally { rt.Tensor._coreRealizeBatchAsync = original }
      try { check(f, await f.tensor[method]()); await usable(rt) }
      finally { await f.dispose() }
    })
    await test(`${label} disposal drains failed call`, async rt => {
      const f = fixture(rt), original = rt.Tensor._coreRealizeBatchAsync
      rt.Tensor._coreRealizeBatchAsync = async () => { throw Error('injected tensor failure') }
      try {
        const pending = f.tensor[method]()
        const rejected = reject(() => pending, /injected tensor failure/)
        const disposed = f.tensor.dispose()
        assert(disposed === f.tensor.dispose(), 'repeat dispose lost failure drain')
        await disposed
        rt.stats(); rt.collect()
        await rejected
      } finally { rt.Tensor._coreRealizeBatchAsync = original; await f.dispose() }
    })
  }

  for (const method of ['forwardAsync', 'callAsync']) await test(`Model.${method} pending input disposal`, async rt => {
    const f = await modelFixture(rt)
    try {
      const pending = method === 'forwardAsync' ? f.model.forwardAsync({x:f.inputs[0]})
        : f.model.callAsync('forward', {x:f.inputs[0]})
      const disposed = f.inputs[0].dispose()
      await checkOutput(await pending, 6)
      await disposed
      await usable(rt)
    } finally { await f.dispose() }
  })

  await test('Model write/read calls preserve order and copy caller bytes', async rt => {
    const f = await modelFixture(rt)
    try {
      const bytes = new Float32Array([4]), write = f.model.writeBufferAsync('w', bytes)
      bytes[0] = 100
      const read = f.model.readBufferAsync('w'), forward = f.model.forwardAsync({x:new Float32Array([3])})
      const [,value,output] = await Promise.all([write, read, forward])
      equal(Array.from(value), [4]); await checkOutput(output, 12)
    } finally { await f.dispose() }
  })

  await test('Model invalid calls recover without changing owners or weights', async rt => {
    const f = await modelFixture(rt)
    const before = owners(rt), owner = f.model._owner
    try {
      for (const invalid of [
        () => f.model.callAsync('missing', {x:new Float32Array([3])}),
        () => f.model.forwardAsync({x:new Float32Array([3,4])}),
        () => f.model.trainStepAsync({x:new Float32Array([3]), y:new Float32Array([0,0])}),
        () => f.model.readBufferAsync('missing'),
        () => f.model.writeBufferAsync('w', new Float32Array([1,2])),
        () => f.model.saveAsync(null, {})
      ]) {
        await reject(invalid, /./)
        equal(owners(rt), before)
        assert(f.model._owner === owner && owner.active, 'invalid call changed owner')
        equal(Array.from(await f.model.readBufferAsync('w')), [2])
        await checkOutput(await f.model.forwardAsync({x:new Float32Array([3])}), 6)
      }
    } finally { await f.dispose() }
  })

  await test('Tensor.itemAsync nonscalar rejection preserves owner', async rt => {
    const tensor = new rt.Tensor(new Float32Array([1,2]))
    try {
      await tensor.realizeAsync()
      const before = owners(rt)
      await reject(() => tensor.itemAsync(), /requires scalar tensor, got shape \[2\]/)
      equal(owners(rt), before)
      equal(Array.from(await tensor.toArrayAsync()), [1,2])
      await usable(rt)
    } finally { await tensor.dispose() }
  })

  for (const method of ['realizeAsync', 'toTypedArraysAsync']) await test(`Tensor.${method} batch disposal joins every participant`, async rt => {
    const a = new rt.Tensor(new Float32Array([1,2])), b = new rt.Tensor(new Float32Array([3,4]))
    try {
      const pending = method === 'realizeAsync' ? a.realizeAsync(b) : rt.Tensor.toTypedArraysAsync(a,b)
      pending.catch(() => {})
      const disposed = b.dispose()
      assert(disposed === b.dispose(), 'batch participant lost completion')
      await disposed
      await usable(rt)
      const result = await pending
      if (method === 'realizeAsync') assert(result === a, 'batch lost first owner')
      else equal(result.map(v => Array.from(v)), [[1,2],[3,4]])
      equal(Array.from(await a.toArrayAsync()), [1,2])
    } finally { await a.dispose(); await b.dispose() }
  })

  for (const method of ['toArrayAsync', 'realizeAsync', 'itemAsync', 'tolistAsync', 'toTypedArrayAsync', 'copyFromAsync', 'cloneAsync', 'detachAsync']) {
    await test(`Tensor.${method} closing admission and runtime teardown`, async rt => {
      const tensor = new rt.Tensor(new Float32Array([3]))
      const invoke = () => method === 'copyFromAsync' ? tensor.copyFromAsync(new Float32Array([4])) : tensor[method]()
      const pending = invoke(), disposed = tensor.dispose()
      pending.catch(() => {})
      const closing = rt.dispose()
      await reject(invoke, /disposed/)
      const result = await pending
      await disposed; await closing
      assert(rt._core === null, 'Runtime core survived teardown')
      assert(tensor._tensor === null, 'Tensor survived teardown')
      if (method === 'itemAsync') equal(result, 3)
      if (method === 'tolistAsync') equal(result, [3])
      if (method === 'toArrayAsync' || method === 'toTypedArrayAsync') equal(Array.from(result), [3])
    })
  }

  await test('Model.saveAsync file completion owns bytes after Model disposal', async rt => {
    const f = await modelFixture(rt), files = rt._modelFiles
    let enter, finish
    const entered = new Promise(resolve => { enter = resolve })
    const writing = new Promise(resolve => { finish = resolve })
    let saved
    // Supply the same host-I/O seam in browsers: this checks lifetime across
    // the write await without introducing filesystem support into browser builds.
    rt._modelFiles = {promises:{writeFile:async (path, bytes) => {
      equal(path, 'lifecycle.pgb'); saved = bytes; enter(); await writing
    }}}
    try {
      const pending = f.model.saveAsync('lifecycle.pgb')
      await entered
      await f.model.dispose()
      await usable(rt)
      finish()
      const bytes = await pending
      assert(bytes === saved, 'file write lost exported bytes')
      const loaded = rt.Model.load(bytes)
      try { await checkOutput(await loaded.forwardAsync({x:new Float32Array([3])}), 6) }
      finally { await loaded.dispose() }
    } finally { finish(); rt._modelFiles = files; await f.dispose() }
  })

  await test('Model.saveAsync file failure preserves owner counts', async rt => {
    const f = await modelFixture(rt), files = rt._modelFiles, before = owners(rt)
    rt._modelFiles = {promises:{writeFile:async () => { throw Error('injected file failure') }}}
    try {
      await reject(() => f.model.saveAsync('lifecycle.pgb'), /injected file failure/)
      equal(owners(rt), before)
      await checkOutput(await f.model.forwardAsync({x:new Float32Array([3])}), 6)
      await usable(rt)
    } finally { rt._modelFiles = files; await f.dispose() }
  })

  for (const pendingRead of [false, true]) {
    const state = pendingRead ? 'pending read' : 'idle'
    const operations = {
      receiver:(rt, x, live) => x.add(1),
      operand:(rt, x, live) => live.add(x),
      unary:(rt, x) => x.exp2(),
      movement:(rt, x) => x.reshape(1,3),
      identity:(rt, x) => x.cast('float32'),
      clone:(rt, x) => x.clone(),
      batch:(rt, x, live) => rt.Tensor.cat(live, x),
      metadata:(rt, x) => x.shape
    }
    for (const [kind, operation] of Object.entries(operations)) {
      await test(`Tensor disposal admission (${state}, ${kind})`, async rt => {
        const x = new rt.Tensor(new Float32Array([1,2,3]))
        const live = new rt.Tensor(new Float32Array([4,5,6]))
        const pending = pendingRead ? x.toArrayAsync() : null
        if (pending) pending.catch(() => {})
        const closing = x.dispose()
        try {
          // Check synchronously: no await may let the admitted call drain first.
          let error, output
          try { output = operation(rt, x, live) } catch (e) { error = e }
          if (output && output !== x && output !== live && output.dispose) await output.dispose()
          assert(error && /Tensor has been disposed/.test(error.message),
            `expected disposed Tensor error, got ${error?.message || 'success'}`)
          assert(!x._tensor, 'closing Tensor still publishes its handle')
          if (pending) equal(Array.from(await pending), [1,2,3])
          await closing
          await usable(rt)
        } finally {
          if (pending) await pending.catch(() => {})
          await closing; await live.dispose()
        }
      })
    }
  }

  await test('admitted batch read retains materialized inputs', async rt => {
    const x = await new rt.Tensor(new Float32Array([1, 2, 3, 4])).realizeAsync()
    const view = x.reshape(2, 2)
    const pending = rt.Tensor.toTypedArraysAsync(x, view)
    const closed = Promise.all([x.dispose(), view.dispose()])
    try {
      const [a, b] = await pending
      equal(Array.from(a), [1, 2, 3, 4])
      equal(Array.from(b), [1, 2, 3, 4])
    } finally { await closed }
    await usable(rt)
  })

  await test('Tensor disposal admission preserves admitted write and list shape', async rt => {
    const x = new rt.Tensor(new Float32Array([1,2,3,4]))
    const matrix = x.reshape(2,2)
    try {
      // This alias has an independent owner but shares the written storage.
      await x.realizeAsync()
      const alias = x.detach()
      try {
        const write = x.copyFromAsync(new Float32Array([5,6,7,8]))
        const closing = x.dispose()
        assert(!x._tensor, 'pending write leaves public handle open')
        assert(await write === x, 'write lost original wrapper identity')
        await closing
        equal(Array.from(await alias.toArrayAsync()), [5,6,7,8])
      } finally { await alias.dispose() }
      const list = matrix.tolistAsync(), closing = matrix.dispose()
      assert(!matrix._tensor, 'pending list read leaves public handle open')
      equal(await list, [[5,6],[7,8]])
      await closing
      await usable(rt)
    } finally { await x.dispose(); await matrix.dispose() }
  })

  await test('Tensor disposal admission preserves pending item error shape', async rt => {
    const x = new rt.Tensor(new Float32Array([1,2,3]))
    const pending = x.itemAsync(), rejected = reject(() => pending, /requires scalar tensor, got shape \[3\]/)
    const closing = x.dispose()
    try {
      assert(!x._tensor, 'pending item read leaves public handle open')
      await rejected; await closing
      await usable(rt)
    } finally { await pending.catch(() => {}); await closing }
  })
  return {passed, failed}
}

module.exports = {runAsyncLifecycleTests}
