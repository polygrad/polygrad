/**
 * Shared test suite for the polygrad Tensor class.
 * Target-agnostic: runs against WASM or native bindings.
 *
 * Usage: require this module and call runTensorTests(pg, createRuntime).
 */

'use strict'

function assertClose(arr, expected, tol) {
  if (tol === undefined) tol = 1e-4
  if (arr.length !== expected.length) {
    throw new Error(`Length mismatch: ${arr.length} vs ${expected.length}`)
  }
  for (let i = 0; i < arr.length; i++) {
    if (Number.isNaN(expected[i])) {
      if (!Number.isNaN(arr[i])) {
        throw new Error(`Mismatch at [${i}]: ${arr[i]} vs ${expected[i]}`)
      }
      continue
    }
    const diff = Math.abs(arr[i] - expected[i])
    if (!Number.isFinite(diff) || diff > tol) {
      throw new Error(`Mismatch at [${i}]: ${arr[i]} vs ${expected[i]}`)
    }
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg || 'assertion failed')
}

function assertShape(actual, expected) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(`shape mismatch: got [${actual}], expected [${expected}]`)
  }
}

function countGraphOp(root, op) {
  const seen = new Set()
  const stack = [root]
  let count = 0
  while (stack.length) {
    const node = stack.pop()
    if (!node || seen.has(node.key)) continue
    seen.add(node.key)
    if (node.op === op) count++
    for (const src of node.src) stack.push(src)
  }
  return count
}

function countGraphNodes(root) {
  const seen = new Set()
  const stack = [root]
  while (stack.length) {
    const node = stack.pop()
    if (!node || seen.has(node.key)) continue
    seen.add(node.key)
    for (const src of node.src) stack.push(src)
  }
  return seen.size
}

// The Wasm core accepts "cpu" as an alias for its JIT. INTERP and WebGPU
// also use that core, with their own arithmetic and diagnostic contracts.
function executionDevice(runtime) {
  return runtime.core === 'wasm' && runtime.device === 'cpu' ? 'wasm' : runtime.device
}

async function runTensorTests(pg, createRuntime) {
  const backend = executionDevice(pg)
  const Tensor = pg.Tensor
  const caps = pg.caps || {}
  const testFilter = (() => {
    if (pg && pg.testFilter) return String(pg.testFilter)
    if (typeof globalThis !== 'undefined' && globalThis.__POLY_TEST_FILTER) {
      return String(globalThis.__POLY_TEST_FILTER)
    }
    if (typeof process !== 'undefined' && process.env && process.env.POLY_TEST_FILTER) {
      return String(process.env.POLY_TEST_FILTER)
    }
    return ''
  })()
  const supportsF16 = caps.f16 !== false
  const supportsF64 = caps.f64 !== false
  let passed = 0, failed = 0, skipped = 0

  // Exact residency/owner counts must not include earlier tests' finalizers,
  // which can run while an asynchronous disposal yields to the event loop.
  const isolatedRuntime = fn => async () => {
    const runtime = await createRuntime()
    try { await fn(runtime) } finally { await runtime.dispose() }
  }

  for (const throws of [false, true]) {
    await test(`diagnostics warning cleanup survives runtime disposal (${throws ? 'throw' : 'return'})`, isolatedRuntime(async rt => {
      const api = rt._core.model, originalFree = api.tokenizerFree, originalCreate = api.tokenizerFromJSON
      let freed = 0, handle, closing, error
      const marker = new Error('warning handler failed after disposal')
      api.tokenizerFree = h => { freed++; return originalFree(h) }
      api.tokenizerFromJSON = (...args) => { const result = originalCreate(...args); handle = result.handle; return result }
      const config = {...require('../../test/fixtures/tokenizer_byte_bpe.json'), normalizer:{type:'NFC'}}
      try {
        try {
          rt.Tokenizer.fromJSON(JSON.stringify(config), {strict:false, onWarning() {
            closing = rt.dispose()
            if (throws) throw marker
          }})
        } catch (e) { error = e }
        assert(throws ? error === marker : /disposed or closing/.test(String(error)), 'warning cleanup lost its primary cause')
        assert(freed === 1, 'unpublished tokenizer must be freed exactly once')
      } finally {
        api.tokenizerFree = originalFree
        api.tokenizerFromJSON = originalCreate
        if (!freed && handle) originalFree(handle)
        await closing
      }
    }))
  }

  await test('single-device shard preserves tensor identity', isolatedRuntime(async rt => {
    const x = new rt.Tensor([1, 2])
    assert(x.shard([x.device], 0) === x && x.shard_([x.device], 0) === x)
    assert(x.shardLike(x) === x && x.shard_like(x) === x)
    let error
    try { x.shard([x.device, x.device]) } catch (e) { error = e }
    assert(/multi-device/.test(String(error)))
  }))

  await test('diagnostics synthetic verifier failure has an owned snapshot', isolatedRuntime(async rt => {
    // A deliberately invalid kernel graph, independent of any scheduler bug.
    const invalid = rt.uop.range(2, 77, rt.uop.AxisType.WEAK), valid = rt.uop.constant(2)
    const {ffi, ctx} = rt._core
    assert(!ffi.poly_type_verify_kernel_graph(ctx, invalid.raw))
    const snapshot = ffi.poly_ctx_error_copy(ctx)
    const error = require('../src/errors').diagnosticError(snapshot)
    assert(error.code === 'COMPILER_GRAPH_INVALID' && error.diagnostic.range_id === 77)
    assert(error.diagnostic.range_bound === 2 && error.message.includes('kind=WEAK'))
    assert(error.diagnostic.device === '' && error.diagnostic.native_domain === '')
    const before = JSON.stringify(error.diagnostic)
    assert(ffi.poly_type_verify_kernel_graph(ctx, valid.raw))
    const clean = ffi.poly_ctx_error_copy(ctx)
    assert(clean.severity === 0 && clean.message === '' && clean.node_index === -1 && clean.range_kind === -1)
    invalid.dispose(); valid.dispose()
    await rt.dispose()
    assert(JSON.stringify(error.diagnostic) === before)
  }))

  await test('diagnostics own Model configuration and import failures', isolatedRuntime(async rt => {
    let configuration
    try { rt.models.MLP({layers: [0, 2]}) } catch (error) { configuration = error }
    assert(configuration && configuration.diagnostic, 'missing Model diagnostic')
    assert(configuration.diagnostic.phase === 'model.config')
    const snapshot = JSON.stringify(configuration.diagnostic)
    for (const format of ['ONNX', 'GGUF']) {
      let failure
      try { rt.Model['from' + format](new Uint8Array([1, 2, 3])) } catch (error) { failure = error }
      assert(failure && failure.code === 'IMPORT_PARSE', 'missing import cause: ' + failure)
      assert(failure.diagnostic.phase.startsWith('import.'))
    }
    const value = new rt.Tensor([2]).add(3)
    try { assertClose(await value.toArrayAsync(), [5]) } finally { value.dispose() }
    assert(JSON.stringify(configuration.diagnostic) === snapshot, 'diagnostic was overwritten')
  }))

  await test('diagnostics own serialized Model failures', isolatedRuntime(async rt => {
    for (const [format, phase] of [['IR', 'ir'], ['Program', 'program'], ['Bundle', 'bundle']]) {
      let failure
      try {
        if (format === 'Program') await rt.Model.fromProgramAsync(new Uint8Array([1, 2, 3]))
        else rt.Model['from' + format](new Uint8Array([1, 2, 3]))
      } catch (error) { failure = error }
      assert(failure && failure.code === 'MODEL_LOAD_FAILED', 'missing serialized cause: ' + failure)
      assert(failure.diagnostic.phase === 'model.import.' + phase)
      const snapshot = JSON.stringify(failure.diagnostic)
      const value = new rt.Tensor([2]).add(3)
      try { assertClose(await value.toArrayAsync(), [5]) } finally { value.dispose() }
      assert(JSON.stringify(failure.diagnostic) === snapshot)
    }
  }))

  await testIf(backend === 'interp', 'diagnostics preserve JIT replay cause', isolatedRuntime(async rt => {
    // Converting an infinite input to an integer fails in the interpreter.
    const fn = rt.jitAsync(x => x.cast('int32'))
    const x = await new rt.Tensor(new Float32Array([8, 12])).realizeAsync()
    const bad = await new rt.Tensor(new Float32Array([0, Infinity])).realizeAsync()
    try {
      await fn(x)
      await fn(x)
      let failure
      try { await fn(bad) } catch (error) { failure = error }
      assert(failure && failure.code === 'JIT_OPERATION_FAILED', 'lost JIT cause: ' + failure)
      assert(failure.diagnostic.operation === 'poly_jit_run_with_vars')
      const snapshot = JSON.stringify(failure.diagnostic)
      const value = new rt.Tensor([2]).add(3)
      try { assertClose(await value.toArrayAsync(), [5]) } finally { value.dispose() }
      assert(JSON.stringify(failure.diagnostic) === snapshot)
    } finally { await fn.dispose(); x.dispose(); bad.dispose() }
  }))

  await test('diagnostics preserve verifier cause through realization and readback', isolatedRuntime(async rt => {
    const T = rt.Tensor
    async function graph() {
      // Deliberately free RANGE, independent of a particular compiler defect.
      const unbound = rt.uop.range(2, 77).cast('float32')
      const base = await new T([1, 2]).realizeAsync(), value = new T(unbound)
      return {a: base.add(value), owners: [unbound, base, value]}
    }
    async function fail(read) {
      const {a, owners} = await graph()
      let error
      try { if (read) await a.toArrayAsync(); else await a.realizeAsync() }
      catch (e) { error = e }
      assert(error && error.code === 'COMPILER_GRAPH_INVALID', 'lost verifier diagnostic: ' + error)
      const d = error.diagnostic
      assert(d.phase === 'schedule.verify_kernel_graph' && d.node_op === 'RANGE')
      assert(d.dtype === 'weakint' && d.source_count === 1 && d.range_bound === 2)
      assert(d.details.includes('CONST'), 'missing source-node summary')
      const snapshot = JSON.stringify(d)
      assertClose(await new T([2]).add(3).toArrayAsync(), [5], 0)
      assert(JSON.stringify(d) === snapshot, 'subsequent operation overwrote error')
      // Keep the synthetic graph owners alive until the failure.
      assert(owners.length === 3)
      return error
    }
    const first = await fail(false), second = await fail(true)
    assert(first.diagnostic.operation_id !== second.diagnostic.operation_id)
    const left = await graph(), right = await graph()
    const queued = await Promise.allSettled([left.a.realizeAsync(), right.a.realizeAsync()])
    assert(queued.every(r => r.status === 'rejected' && r.reason.code === 'COMPILER_GRAPH_INVALID'))
    assert(queued[0].reason.diagnostic.operation_id !== queued[1].reason.diagnostic.operation_id,
      'queued failure borrowed the following operation record')
    assertClose(await new T([8]).add(1).toArrayAsync(), [9], 0)
    const completed = rt._core.ffi.poly_ctx_error_copy(rt._core.ctx)
    assert(completed.severity === 0, 'successful read left a stale error')
  }))

  async function test(name, fn) {
    if (testFilter && !name.includes(testFilter)) return
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      if (e && e.stack) console.log(e.stack)
      failed++
    }
  }

  await test('training context restores nested state and validates before calling', isolatedRuntime(async rt => {
    const { Tensor: T, Context, TRAINING } = rt
    assert(TRAINING.key === 'TRAINING' && TRAINING.value === false)
    TRAINING.value = 1
    assert(T.training === true)
    T.training = 0
    assert(TRAINING.value === false)
    const x = new T([2], { dtype: 'float32' })
    assert(x.dropout(0.5) === x)
    const result = Context({ TRAINING: 1 }, () => {
      assert(T.training === true && TRAINING.value === true)
      assert(x.dropout(0.5) !== x)
      const error = new Error('test nested restoration')
      try {
        Context({ TRAINING: false }, () => {
          assert(!T.training)
          throw error
        })
      } catch (e) { assert(e === error) }
      assert(T.training)
      return 42
    })
    assert(result === 42 && T.training === false)
    let invoked = false
    const mark = () => { invoked = true }
    for (const bad of [null, {}, { TRAINING: 2 }, { TRAINING: 'false' }, { TRAINING: 1, BEAM: 1 }]) {
      let error
      try { Context(bad, mark) } catch (e) { error = e }
      assert(error instanceof TypeError && !invoked && !T.training)
    }
    for (const value of [2, null, 'false']) {
      let error
      try { TRAINING.value = value } catch (e) { error = e }
      assert(error instanceof TypeError && !T.training)
    }
    const nested = Context({ TRAINING: 1 }, () => {
      let error
      try { rt.dispose() } catch (e) { error = e }
      assert(error && /training context/.test(error.message))
      return { promise: rt.ContextAsync({ TRAINING: 0 }, mark) }
    })
    let overlap
    try { await nested.promise } catch (e) { overlap = e }
    assert(overlap && /overlap/.test(overlap.message) && !invoked && !T.training)
    for (const fn of [async () => mark(), () => Promise.resolve(1), () => Promise.reject(new Error('async'))]) {
      let error
      try { Context({ TRAINING: true }, fn) } catch (e) { error = e }
      assert(error instanceof TypeError && /ContextAsync/.test(error.message) && !invoked && !T.training)
    }
  }))

  await test('training context spans async optimizer steps and rejects overlap', isolatedRuntime(async rt => {
    const { Tensor: T, Context, ContextAsync, TRAINING } = rt
    const w = new T([2], { dtype: 'float32' })
    const opt = new rt.nn.SGD([w], { lr: 0.25 })
    let resume
    const wait = new Promise(resolve => { resume = resolve })
    const step = ContextAsync({ TRAINING: true }, async () => {
      await wait
      assert(TRAINING.value === true)
      opt.zeroGrad()
      const loss = w.square().sum()
      assert(loss.backward() === loss, 'backward must return the loss Tensor')
      await opt.stepAsync()
      return w.itemAsync()
    })
    assert(T.training && !pg.Tensor.training)
    pg.Context({ TRAINING: 1 }, () => assert(pg.Tensor.training && T.training))
    for (const start of [Context, ContextAsync]) {
      let error
      try { await start({ TRAINING: 0 }, () => {}) } catch (e) { error = e }
      assert(error && /overlap/.test(error.message) && T.training)
    }
    resume()
    assert(await step === 1 && !T.training)
    const failure = new Error('test rejection')
    let caught
    try { await ContextAsync({ TRAINING: 1 }, async () => { throw failure }) } catch (e) { caught = e }
    assert(caught === failure && !T.training)
    assert(await ContextAsync({ TRAINING: 1 }, () => T.training) === true && !T.training)
    await opt.dispose()
  }))

  await test('compiler policy setters split buffers and isolate transcendental modes', isolatedRuntime(async rt => {
    const saved = [rt.debug, rt.maxKernelBuffers, rt.transcendental, rt.tune]
    try {
      for (const key of ['debug', 'maxKernelBuffers', 'transcendental', 'tune']) {
        for (const invalid of [NaN, Infinity, 1.5, 2147483648]) {
          let error
          try { rt[key] = invalid } catch (e) { error = e }
          assert(error, `${key} accepted non-int32 policy`)
        }
      }
      rt.debug = 0
      rt.tune = 2
      assert(rt.tune === 2, 'tuning budget lost')
      rt.tune = 'static'
      assert(rt.tune === -1, 'static tuning mode lost')
      for (const invalid of [-2, 'unknown']) {
        let error
        try { rt.tune = invalid } catch (e) { error = e }
        assert(error && rt.tune === -1, 'invalid policy changed the tuning mode')
      }
      rt.tune = 'heuristic'
      assert(rt.tune === 0, 'heuristic mode lost')
      const inputs = []
      for (let i = 0; i < 6; i++) inputs.push(await new rt.Tensor([i, i + 1], {dtype:'float32'}).realizeAsync())
      for (const limit of [0, 4, 0]) {
        rt.maxKernelBuffers = limit
        // MAX_KERNEL_BUFFERS affects fresh schedules, as in pinned Tinygrad.
        rt.clearScheduleCache()
        const before = rt.stats().coreStats.kernelCount
        const y = inputs.slice(1).reduce((a, b) => a.add(b), inputs[0])
        assertClose(await y.toArrayAsync(), [15, 21])
        assert(rt.stats().coreStats.kernelCount - before === (limit ? 3 : 1), 'buffer limit ignored')
      }
      const x = await new rt.Tensor([0.25, 0.5, 1, 2], {dtype:'float32'}).realizeAsync()
      for (const mode of [1, 2, 1]) {
        rt.transcendental = mode
        assert(rt.transcendental === mode, 'transcendental setting lost')
        assertClose(await x.sin().toArrayAsync(), [0.25, 0.5, 1, 2].map(Math.sin), 1e-5)
        if (mode === 2) {
          // Payne-Hanek introduces uint64 temporaries that WebGPU must lower to word pairs.
          const large = [1024, -1e5, 1e14].map(Math.fround)
          const phases = await new rt.Tensor(large, {dtype:'float32'}).realizeAsync()
          assertClose(await phases.sin().toArrayAsync(), large.map(Math.sin), 1e-5)
        }
        assertClose(await x.exp2().toArrayAsync(), [0.25, 0.5, 1, 2].map(v => 2 ** v), 1e-5)
        assertClose(await x.log2().toArrayAsync(), [-2, -1, 0, 1], 1e-5)
        assertClose(await x.sqrt().toArrayAsync(), [0.25, 0.5, 1, 2].map(Math.sqrt), 1e-5)
      }
    } finally { [rt.debug, rt.maxKernelBuffers, rt.transcendental, rt.tune] = saved }
  }))

  await test('split and chunk validate sizes and preserve empty views', isolatedRuntime(async rt => {
    const x = new rt.Tensor([1, 2, 3, 4], {dtype:'float32'})
    const cases = [[8, [[1,2,3,4]]], [3, [[1,2,3],[4]]], [[0,1,3], [[],[1],[2,3,4]]]]
    for (const [sizes, expected] of cases) {
      const parts = x.split(sizes, -1)
      const values = await Promise.all(parts.map(async p => Array.from(await p.toArrayAsync())))
      assert(JSON.stringify(values) === JSON.stringify(expected), 'split values differ')
    }
    for (const sizes of [0, -1, [1,1], [3,3], [], 1.5, Infinity, NaN]) {
      let error
      try { x.split(sizes) } catch (e) { error = e }
      assert(error, `invalid split ${sizes} accepted`)
    }
    for (const dim of [-2, 1]) {
      let error
      try { x.split(2, dim) } catch (e) { error = e }
      assert(error, 'invalid split dimension accepted')
    }
    const empty = rt.Tensor.zeros([0])
    assertShape(empty.split(8)[0].shape, [0])
    assertShape(empty.split(0)[0].shape, [0])
    assert(empty.chunk(3).length === 3 && empty.chunk(3).every(p => p.shape[0] === 0), 'empty chunks differ')
    for (const n of [0, -1]) {
      let error
      try { x.chunk(n) } catch (e) { error = e }
      assert(error, 'nonpositive chunk count accepted')
    }
    await x.realizeAsync()
    const [left, right] = x.split(2)
    await right.assign(new rt.Tensor([9, 10], {dtype:'float32'})).realizeAsync()
    assertClose(await x.toArrayAsync(), [1,2,9,10])
    left.sum().backward()
    assertClose(await x.grad.toArrayAsync(), [1,1,0,0])
  }))

  await test('correctness regressions: explicit backward seeds and accumulation', isolatedRuntime(async rt => {
    const T = rt.Tensor
    for (const logical of ['always', 'never']) {
      const x = new T([2, -3], { dtype: 'float32', logical })
      const seed = new T([3, 4], { dtype: 'float32', logical })
      const y = x.square()
      const [g] = y.gradient(x, { gradient: seed })
      assertClose(await g.toArrayAsync(), [12, -24])
      y.backward(seed)
      assertClose(await x.grad.toArrayAsync(), [12, -24])
      // A second backward must use its own seed while accumulating the first.
      x.square().backward(seed)
      assertClose(await x.grad.toArrayAsync(), [24, -48])
      const scalar = new T([2], { dtype: 'float32', logical }).reshape([])
      scalar.square().backward(new T(3, { dtype: 'float32', logical }))
      assertClose(await scalar.grad.toArrayAsync(), [12])
      const unit = new T([2], { dtype: 'float32', logical }).reshape([])
      unit.square().backward()
      assertClose(await unit.grad.toArrayAsync(), [4])
    }
  }))

  await test('indexed write uses the same pending random draw', isolatedRuntime(async rt => {
    const z = rt.Tensor.ones(3, 2), row = rt.Tensor.rand(2)
    z.setitem({stop: 2}, row)
    const result = await z.toArrayAsync(), values = await row.toArrayAsync()
    assertClose(result, [...values, ...values, 1, 1], 0)
  }))

  await test('indexed writes keep empty storage and reject repeated rows', isolatedRuntime(async rt => {
    const T = rt.Tensor, rows = new T([[1, 2], [3, 4]], {dtype:'float32'})
    const x = await T.empty([2, 3, 2], {dtype:'float32'}).realizeAsync()
    x.detach().reshape(2, 6).setitem([{step:1}, {start:2, stop:4}], rows)
    assertClose(await x.getitem([{step:1}, 1]).toArrayAsync(), [1, 2, 3, 4])
    const row = await new T([[5, 6]], {dtype:'float32'}).realizeAsync()
    const expanded = row.expand(2, 2)
    let error
    try { expanded.assign(rows) } catch (e) { error = e }
    assert(/expanded/.test(error?.message), 'repeated row assignment was not rejected')
    assertClose(await row.toArrayAsync(), [5, 6])
  }))

  await test('equal gradients and their seed are independently writable', isolatedRuntime(async rt => {
    const make = xs => new rt.Tensor(xs, {dtype:'float32'})
    const a = make([1, 2]), b = make([3, 4]), seed = make([4, 8])
    await a.realizeAsync(b, seed)
    const y = a.add(b)
    y.backward(seed)
    await a.grad.realizeAsync(b.grad)
    await a.grad.assign(a.grad.mul(0.5)).realizeAsync()
    assertClose(await b.grad.toArrayAsync(), [4, 8])
    y.backward(seed)
    assertClose(await a.grad.toArrayAsync(), [6, 12])
    assertClose(await b.grad.toArrayAsync(), [8, 16])
    assertClose(await seed.toArrayAsync(), [4, 8])
  }))

  await test('pending views follow their own result after source disposal', isolatedRuntime(async rt => {
    const x = new rt.Tensor(Float32Array.of(1, 2, 3, 4))
    await x.realizeAsync()
    const a = x.mul(2), b = x.mul(2)
    const matrix = b.reshape([2, 2]), flat = b.detach()
    b.dispose()
    await a.realizeAsync(matrix, flat)
    await matrix.assign(matrix.add(10)).realizeAsync()
    assertClose(await flat.toArrayAsync(), [12, 14, 16, 18])
    assertClose(await a.toArrayAsync(), [2, 4, 6, 8])
  }))

  await test('clipping one gradient preserves reshaped gradients', isolatedRuntime(async rt => {
    const make = xs => new rt.Tensor(xs, {dtype:'float32'})
    const a = make([1, 2]), b = make([[3, 4]]), x = make([2, 3])
    await a.realizeAsync(b, x)
    a.add(b.reshape([2])).mul(x.square()).sum().backward()
    await a.grad.realizeAsync(b.grad)
    await a.grad.assign(a.grad.mul(.5)).realizeAsync()
    assertClose(await a.grad.toArrayAsync(), [2, 4.5])
    assertClose(await b.grad.toArrayAsync(), [4, 9])
  }))

  await test('correctness regressions: backward seed ownership and logical retirement', isolatedRuntime(async rt => {
    const other = await createRuntime()
    try {
      const x = new rt.Tensor([2, -3], { dtype: 'float32', logical: 'always' })
      const y = x.square()
      for (const seed of [3, new other.Tensor([3, 4], { dtype: 'float32' })]) {
        let threw = false
        try { y.backward(seed) } catch (_) { threw = true }
        assert(threw, 'invalid seed must reject before mutating gradients')
        assert(x.grad === null, 'rejected seed changed the input gradient')
      }
      const disposed = new rt.Tensor([3, 4], { dtype: 'float32' })
      await disposed.dispose()
      let threw = false
      try { y.backward(disposed) } catch (_) { threw = true }
      assert(threw, 'disposed seed must reject')
      const seed = new rt.Tensor([2, 3], { dtype: 'float32', logical: 'until_realize' }).add(1)
      await seed.realizeAsync()
      assert(seed.logicalState === 'retired', 'fixture must execute and retire its seed graph')
      const [g] = y.gradient(x, { gradient: seed })
      // UNTIL_REALIZE retires the producer to a device-free storage resource;
      // that resource remains a valid portable seed.
      assert(g.uopLogical, 'a retired seed resource must retain the logical gradient')
      assert(countGraphOp(g.uopLogical, 'DEVICE') === 0, 'logical gradient acquired a device')
      assertClose(await g.toArrayAsync(), [12, -24])
    } finally { await other.dispose() }
  }))

  await test('gradient ownership requires all inputs for portability', isolatedRuntime(async rt => {
    for (const disabled of ['loss', 'seed', 'context', 'target', null]) {
      const t = (a, role) => new rt.Tensor(a, {dtype:'float32', logical:disabled !== role})
      const x = t([1, 2], 'target'), seed = t([2, 3], 'seed')
      const loss = rt.withLogical(true, () => x.mul(t([4, 5], 'loss')))
      const [g] = rt.withLogical(disabled !== 'context', () => loss.gradient(x, {gradient:seed}))
      assert(Boolean(g.uopLogical) === (disabled === null), 'gradient logical state with ' + disabled)
      assertClose(await g.toArrayAsync(), [8, 15])
    }
  }))

  await test('gradient ownership through callback collection', isolatedRuntime(async rt => {
    const t = values => new rt.Tensor(values, {dtype:'float32'})
    const w = t([10, 20]), y = t([3, 4])
    const a = await t([1, 2, 3, 4]).realizeAsync(), b = await t([5, 6, 7, 8]).realizeAsync()
    const trigger = t([1, 2]).add(4)
    const x = rt.Tensor.empty([2], {dtype:'float32'}).customKernel(w, {
      fxn(dst, src) {
        const i = rt.uop.range(2, 0)
        return dst.index(i).store(src.index(i)).end(i).sink({arg:new rt.uop.KernelInfo('saved_input')})
      },
      gradFxn(g) {
        if (rt.device === 'webgpu') rt.collect()
        else trigger.realize()
        return [null, g]
      }
    })[0]
    for (const [z, multiplier] of [[a, x], [b, y]]) {
      const slice = {start:0, stop:2}, view = z.getitem(slice), value = view.mul(multiplier)
      view.assign(value)
      await value.dispose()
      z.setitem(slice, view)
    }
    const loss = a.square().sum().add(b.square().sum())
    loss.backward()
    rt.collect()
    assertClose(await loss.toArrayAsync(), [2639])
    assertClose(await w.grad.toArrayAsync(), [20, 160])
    assertClose(await y.grad.toArrayAsync(), [150, 288])
  }))

  await test('gradient ownership after realizing one of two custom calls', isolatedRuntime(async rt => {
    let calls = 0
    const [x, y, a, loss] = rt.withLogical(true, () => {
      const x = new rt.Tensor([2, 3], {dtype:'float32'}), y = new rt.Tensor([4, 5], {dtype:'float32'})
      const copy = {
        fxn(dst, src) {
          const i = rt.uop.range(2, 0)
          return dst.index(i).store(src.index(i)).end(i).sink({arg:new rt.uop.KernelInfo('retired_grad')})
        },
        gradFxn(g) { calls++; return [null, g] }
      }
      const [a, b] = [x, y].map(t => rt.Tensor.empty([2]).customKernel(t, copy)[0])
      return [x, y, a, a.add(b).add(x).sum()]
    })
    await a.realizeAsync()
    const [dx, dy] = rt.withLogical(true, () => loss.gradient(x, y))
    assert(calls === 1 && !dy.uopLogical, 'only the physical callback remains applicable')
    assertClose(await dx.toArrayAsync(), [1, 1])
    assertClose(await dy.toArrayAsync(), [1, 1])
  }))

  await test('gradient ownership capture diagnostic', isolatedRuntime(async rt => {
    const step = rt.jitAsync((z, x) => {
      const slice = {start:0, stop:2}, view = z.getitem(slice)
      view.assign(view.mul(x))
      z.setitem(slice, view)
      return z.sum().gradient(x)[0]
    })
    const run = async () => step(
      await new rt.Tensor([1, 2, 3, 4], {dtype:'float32'}).realizeAsync(),
      await new rt.Tensor([10, 20], {dtype:'float32'}).realizeAsync())
    try {
      assertClose(await (await run()).toArrayAsync(), [1, 2])
      let err
      try { await run() } catch (e) { err = e }
      assert(err?.code === 'GRADIENT_MUTATION' && err.phase === 'gradient' &&
        /pre-write storage/.test(err.message), String(err))
    } finally { await step.dispose() }
  }))

  await test('correctness regressions: custom gradient receives the explicit seed once', isolatedRuntime(async rt => {
    const T = rt.Tensor
    let calls = 0
    const x = new T([2, -3], { dtype: 'float32', logical: 'always' })
    const out = T.empty([2], { dtype: 'float32', logical: 'always' })
    function copyKernel(dst, src) {
      const i = rt.uop.range(2, 0)
      return dst.index(i).store(src.index(i)).end(i).sink({ arg: new rt.uop.KernelInfo('seeded_copy') })
    }
    const y = out.customKernel(x, { fxn: copyKernel, gradFxn: grad => {
      calls++
      return [null, grad.mul(2)]
    } })[0]
    const [g] = y.gradient(x, { gradient: new T([3, 4], { dtype: 'float32', logical: 'always' }) })
    assert(calls === 1, 'logical differentiation must reuse the callback expression')
    assert(g.uopLogical, 'retained input and seed should retain the logical gradient')
    assertClose(await g.toArrayAsync(), [6, 8])
  }))

  await testIf(supportsF16, 'correctness regressions: half WHERE keeps rounding under fusion', isolatedRuntime(async rt => {
    for (const reverse of [false, true]) {
      const cond = new rt.Tensor([true, false], { dtype: 'bool' })
      const half = new rt.Tensor(0, { dtype: 'float16' })
      const selected = () => reverse ? cond.where(0.3, half) : cond.where(half, 0.3)
      const expected = reverse ? [0.300048828125, 0] : [0, 0.300048828125]
      assertClose(await selected().cast('float32').toArrayAsync(), expected, 0)
      assertClose(await (await selected().realizeAsync()).cast('float32').toArrayAsync(), expected, 0)
      assertClose(await selected().cast('float32').gt(0.30001).toArrayAsync(), expected.map(v => +(v > 0.30001)), 0)
    }
  }))

  await test('correctness regressions: floating operand grouping', isolatedRuntime(async rt => {
    const input = value => new rt.Tensor(new Float32Array(4).fill(value)).realizeAsync()
    const a = await input(2 ** 80), b = await input(2 ** 80), c = await input(2 ** -100)
    const neg = await input(-(2 ** 80)), one = await input(1)
    assertClose(await a.mul(b.mul(c)).toArrayAsync(), Array(4).fill(2 ** 60), 0)
    assertClose(await a.add(neg.add(one)).toArrayAsync(), Array(4).fill(0), 0)
    assertClose(await a.add(neg).add(one).toArrayAsync(), Array(4).fill(1), 0)
    for (const result of [a.add(1).add(neg), neg.add(a.add(1))])
      assertClose(await result.toArrayAsync(), Array(4).fill(0), 0)
    for (const result of [a.mul(2 ** 50).mul(c), c.mul(a.mul(2 ** 50))])
      assert((await result.toArrayAsync()).every(v => v === Infinity))
  }))

  await testIf(pg.device !== 'webgpu', 'correctness regressions: floating identities retain nonfinite inputs', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([0, 1, -2, Infinity, -Infinity, NaN]))
    assertClose(await x.div(x).toArrayAsync(), [NaN, 1, 1, NaN, NaN, NaN])
    const zero = await x.mul(0).toArrayAsync()
    assertClose(zero, [0, 0, -0, NaN, NaN, NaN])
    assert(Object.is(zero[2], -0), 'negative finite input times zero must keep its sign')
    assertClose(await x.sub(x).toArrayAsync(), [0, 0, 0, NaN, NaN, NaN])
  }))

  await test('correctness regressions: unit dropout retains the input gradient', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const x = new T([2, -3], { dtype: 'float32' })
    const oldTraining = T.training
    T.training = true
    try {
      const y = x.dropout(1)
      y.sum().backward()
      assertClose(await y.toArrayAsync(), [0, 0])
      assert(x.grad !== null, 'unit dropout must retain input gradient connectivity')
      assertClose(await x.grad.toArrayAsync(), [0, 0])
    } finally { T.training = oldTraining }
  }))

  await test('correctness regressions: unfold a zero-size dimension', isolatedRuntime(async rt => {
    const x = rt.Tensor.empty([2, 0, 3], { dtype: 'float32' })
    for (const axis of [1, -2]) {
      const y = x.unfold(axis, 0, 5)
      assertShape(y.shape, [2, 1, 3, 0])
      assertClose(await y.toArrayAsync(), [])
    }
    assertShape(rt.Tensor.empty([0]).unfold(0, 0, 1).shape, [1, 0])
  }))

  await test('public device buffer limits are snapshots of the active device', async () => {
    if (pg.device !== 'webgpu') {
      assert(pg.caps.limits === null, 'non-WebGPU limits must be explicitly unknown')
      return
    }
    const x = new Tensor([1])
    try { await x.realizeAsync() } finally { await x.dispose() }
    const actual = pg._core.Module.__polygradWebGpuState.device.limits
    const limits = pg.caps.limits
    for (const name of ['maxBufferSize', 'maxStorageBufferBindingSize']) {
      assert(limits && limits[name] === actual[name], `incorrect active-device ${name}`)
      limits[name] = 0
      assert(pg.caps.limits[name] === actual[name], 'capability snapshots must not mutate the device')
    }
  })

  await test('subnormal product of scales keeps both multiplications', isolatedRuntime(async rt => {
    const cases = [['float32', 100, -74, -75], ['float32', 100, -80, -80],
                   ['float32', -100, 80, 80]]
    if (supportsF16) cases.push(['float16', 14, -12, -12], ['float16', -10, 10, 10])
    for (const [dtype, e, a, b] of cases) {
      const x = new rt.Tensor([2 ** e, -(2 ** e), 0], { dtype })
      await x.realizeAsync()
      const factor = v => v > Number.MAX_SAFE_INTEGER ? new rt.Tensor(v, { dtype }) : v
      const y = x.mul(factor(0.75 * 2 ** a)).mul(factor(2 ** b))
      const [dx] = y.gradient(x, { gradient: x })
      const expected = 0.75 * 2 ** (e + a + b)
      assertClose(await y.toArrayAsync(), [expected, -expected, 0], 0)
      assertClose(await dx.toArrayAsync(), [expected, -expected, 0], 0)
    }
  }))

  await test('nonfinite classification survives backend self-comparison lowering', isolatedRuntime(async runtime => {
    for (const dtype of supportsF16 ? ['float32', 'float16'] : ['float32']) {
      const owned = [], own = x => (owned.push(x), x)
      try {
        const x = own(new runtime.Tensor([NaN, Infinity, -Infinity, -1, -0, 0, 1], {dtype}))
        await x.realizeAsync()
        const finite = own(x.isfinite()), nan = own(x.isnan()), selfEqual = own(x.eq(x))
        const masked = own(finite.where(x, 0))
        assertClose(await finite.toArray(), [0, 0, 0, 1, 1, 1, 1], 0)
        assertClose(await nan.toArray(), [1, 0, 0, 0, 0, 0, 0], 0)
        assertClose(await selfEqual.toArray(), [0, 1, 1, 1, 1, 1, 1], 0)
        assertClose(await masked.toArray(), [0, 0, 0, -1, 0, 0, 1], 0)
      } finally { owned.reverse().forEach(x => x.dispose()) }
    }
  }))

  await test('upstream signed intermediate reassociation', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const t = T.arange(3, {dtype: 'int32'}), c = new T([false, true], {dtype: 'bool'})
    const [a, b, x, y] = [[1, 0], [1, 1], [2, 0], [2**30, 1]].map(v => new T(v, {dtype: 'int32'}))
    const masked = c.where(0, b.mul(2**30))
    const cases = [
      [t.mul(2**29).sub(2**30).add(t.mul(2**29)).lt(2**29), [1, 1, 0]],
      [t.sub(2**30).add(t.mul(2**30-1)).lt(2**29), [1, 1, 0]],
      [a.mul(2**30).sub(2**30).add(b.mul(2**30)).lt(2**29), [0, 1]],
      [x.mul(-1).mul(y).lt(-1), [1, 0]],
      [masked.sub(2**30).add(masked).lt(2**29), [0, 1]],
    ]
    for (const [out, expected] of cases) assertClose(await out.toArray(), expected, 0)
  }))

  await test('upstream integer and boolean edges stop gradients', isolatedRuntime(async rt => {
    const x = new rt.Tensor([-1.3, .4, 2.6], {dtype: 'float32'})
    const mixed = x.add(x.mul(2).cast('int32').cast('float32'))
      .add(x.mul(2).cast('bool').cast('float32'))
    const [grad] = mixed.sum().gradient(x)
    assertClose(await grad.toArray(), [1, 1, 1], 0)
  }))

  await test('upstream concatenation promotes before choosing arithmetic', isolatedRuntime(async rt => {
    for (const n of [1, 2]) {
      const a = new rt.Tensor([true], {dtype: 'bool'})
      const b = new rt.Tensor([2, 3].slice(0, n), {dtype: 'float32'})
      for (const [out, expected] of [[a.cat(b), [1, ...[2, 3].slice(0, n)]],
        [b.cat(a), [...[2, 3].slice(0, n), 1]]]) {
        assert(out.dtype === 'float32', 'mixed cat dtype')
        assertClose(await out.toArray(), expected, 0)
      }
    }
  }))

  await test('nonfinite literal integer casts reject', isolatedRuntime(async rt => {
    for (const value of [NaN, Infinity, -Infinity]) {
      let rejected = false
      try { await new rt.Tensor(value).cast('int32').item() } catch (_) { rejected = true }
      assert(rejected, 'nonfinite literal cast must fail')
    }
  }))

  await test('UOp.range defaults to an ordered loop', isolatedRuntime(async rt => {
    const {range, AxisType} = rt.uop
    assert(range(4, 3).key === range(4, 3, AxisType.LOOP).key)
    assert(range(4, 3).key !== range(4, 3, AxisType.WEAK).key)
  }))

  await test('customKernel options retain compiler passes', isolatedRuntime(async rt => {
    for (const opts of [null, [], [{op: 2, axis: 0, arg: 2}]]) {
      const out = rt.Tensor.empty([4], {dtype: 'float32'})
      const x = new rt.Tensor([1, 2, 3, 4], {dtype: 'float32'})
      const result = out.customKernel(x, (d, a) => {
        const r = rt.uop.range(4, 0, rt.uop.AxisType.WEAK)
        return d.index(r).store(a.index(r).add(1)).end(r).sink(
          new rt.uop.KernelInfo({opts_to_apply: opts}))
      })[0]
      assertClose(await result.toArray(), [2, 3, 4, 5], 0)
    }
  }))

  await test('customKernel scalar arguments keep buffer slots', isolatedRuntime(async rt => {
    for (const order of [[0, 1, 2], [1, 0, 2], [0, 2, 1]]) for (const value of [2, 6]) {
      const n = new rt.Tensor(rt.uop.variable('custom_limit', 1, 8, 'int32').bind(value))
      const out = rt.Tensor.zeros([8], {dtype: 'int32'}).contiguous()
      const input = new rt.Tensor(Array(8).fill(7), {dtype: 'int32'})
      const inputs = order.map(i => [out, n, input][i])
      const result = inputs[0].customKernel(...inputs.slice(1), (...params) => {
        const [d, limit, x] = [0, 1, 2].map(i => params[order.indexOf(i)])
        const r = rt.uop.range(limit, 0, rt.uop.AxisType.LOOP)
        return d.index(r).store(x.index(r).add(1)).end(r).sink(
          new rt.uop.KernelInfo({opts_to_apply: []}))
      })[order.indexOf(0)]
      assertClose(await result.toArray(), [...Array(value).fill(8), ...Array(8-value).fill(0)], 0)
    }
  }))

  await test('customKernel preserves store before empty loop', isolatedRuntime(async rt => {
    const out = rt.Tensor.ones([1], {dtype: 'float32'}).contiguous()
    const other = rt.Tensor.empty([1], {dtype: 'float32'})
    const result = out.customKernel(other, (p, q) => {
      const r = rt.uop.range(0, 0, rt.uop.AxisType.LOOP)
      return q.after(p.index(0).store(rt.uop.constant(8, 'float32')), r).index(0)
        .store(rt.uop.constant(64, 'float32')).end(r).sink(
        new rt.uop.KernelInfo({opts_to_apply: []}))
    })[0]
    assertClose(await result.toArray(), [8], 0)
  }))

  await test('broadcast reduction matvec admission', isolatedRuntime(async rt => {
    for (const n of [16, 32, 64]) {
      const values = Float32Array.from({length: n}, (_, i) => (i - n / 2) / n)
      const a = await new rt.Tensor(values).realize(), b = await new rt.Tensor(values).realize()
      const reduction = b.square().sum(), output = a.mul(reduction)
      try {
        const scale = Array.from(values).reduce((sum, x) => sum + x * x, 0)
        assertClose(await output.toArray(), Array.from(values, x => x * scale), 2e-5)
      } finally { await output.dispose(); await reduction.dispose(); await a.dispose(); await b.dispose() }
    }
  }))

  await test('compiler regressions: wrapping integers and reduction indices', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const x = new T([128, 200, 5], {dtype: 'uint8'}).cast('int8')
    assertClose(await x.lt(0).toArray(), [1, 1, 0], 0)
    assertClose(await x.eq(-56).toArray(), [0, 1, 0], 0)
    const y = new T([2147483647, -5], {dtype: 'int32'})
    assertClose(await y.floorDiv(65536).floorDiv(65536).toArray(), [0, -1], 0)
    const z = new T([2], {dtype: 'uint8'}).pow(1, true)
    assertClose(await z.add(255).cast('uint32').toArray(), [0], 0)
    for (const dtype of ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32']) {
      const bits = Number(dtype.replace(/u?int/, '')), modulus = 1n << BigInt(bits)
      const bases = [0, 1, 2, 3, 7, 11, 127], exponents = [0, 31, 7, 19, 11, 13, 9]
      const expected = bases.map((b, i) => {
        const value = BigInt(b) ** BigInt(exponents[i]) % modulus
        return Number(dtype[0] === 'i' && value >= modulus / 2n ? value - modulus : value)
      })
      assertClose(await new T(bases, {dtype}).pow(new T(exponents, {dtype})).toArray(), expected, 0)
    }
    const r = T.arange(300)
    for (const constant of [false, true]) {
      assertClose(await r.cast('uint8').eq(3).where(constant ? 1 : r, 0).sum().toArray(), [constant ? 2 : 262], 0)
      const f = T.arange(5).cast('float32')
      assertClose(await f.eq(2.5).where(constant ? 1 : f, 0).sum().toArray(), [0], 0)
    }
    const f = T.arange(8).cast('float32')
    assertClose(await f.add(1e8).lt(100000008).where(1, 0).sum().toArray(), [5], 0)
  }))

  await testIf(pg.device !== 'webgpu', 'compiler regressions: wide shifts and INT_MIN remainder', isolatedRuntime(async rt => {
    const a = new rt.Tensor([-1, 5], {dtype: 'int8'}).cast('int64')
    for (const n of [31, 32, 63]) assertClose(Array.from(await a.rshift(n).toArray(), Number), [-1, 0], 0)
    const b = new rt.Tensor([-2147483648, 5], {dtype: 'int32'}).cast('int64')
    const d = new rt.Tensor([-1, -2], {dtype: 'int8'})
    for (const divisor of [d, d.minimum(-1), d.clip(-5, -1)])
      assertClose(Array.from(await b.mod(divisor.cast('int64')).toArray(), Number), [0, -1], 0)
  }))

  await test('float casts to 64-bit integers retain both words', isolatedRuntime(async rt => {
    const values = [5.75, 2**31, 2**32-256, 2**33+4096, 2**40, 2**62]
    for (const dtype of ['int64', 'uint64']) {
      const xs = dtype === 'int64' ? [...values, ...values.map(x => -x), -(2**63)] : [...values, 2**63]
      const actual = await new rt.Tensor(Float32Array.from(xs)).cast(dtype).toArray()
      xs.forEach((v, i) => assert(BigInt(actual[i]) === BigInt(Math.trunc(v)), dtype + ' cast of ' + v))
    }
  }))

  await test('FP8 rounds fused and stored values, including subnormals', isolatedRuntime(async rt => {
    for (const [dtype, step, rounded] of [['fp8e4m3', 2**-9, 1.125], ['fp8e5m2', 2**-16, 1],
                                          ['fp8e4m3fnuz', 2**-10, 1.125], ['fp8e5m2fnuz', 2**-17, 1]]) {
      const expected = [0, step, 2 * step, -step, rounded]
      for (const store of [false, true]) {
        const x = new rt.Tensor([step / 2, step, 1.5 * step, -step, 1.1]).cast(dtype)
        if (store) await x.realize()
        assertClose(await x.cast('float32').toArray(), expected, 0)
      }
      const inf = (await new rt.Tensor([Infinity]).cast(dtype).cast('float32').toArray())[0]
      assert(dtype === 'fp8e5m2' ? inf === Infinity : Number.isNaN(inf), dtype + ' infinity')
    }
  }))

  await test('compiler regressions: FP8 NaN comparison', isolatedRuntime(async rt => {
    for (const dtype of ['fp8e4m3', 'fp8e5m2', 'fp8e4m3fnuz', 'fp8e5m2fnuz']) {
      for (const materialize of [false, true]) {
        const x = new rt.Tensor([NaN]).cast(dtype)
        if (materialize) await x.realize()
        assertClose(await x.cast('float32').lt(1e6).toArray(), [0], 0)
        assertClose(await x.cast('float32').ne(1e6).toArray(), [1], 0)
        assert(Number.isNaN((await x.cast('float32').toArray())[0]), 'NaN payload was lost')
      }
    }
  }))

  await test('compiler regressions: floating inequality includes NaN operands', isolatedRuntime(async rt => {
    for (const dtype of ['float32', 'float16']) {
      const a = new rt.Tensor([NaN, 1, 1, NaN, Infinity, -Infinity, 0, -0], {dtype})
      const b = new rt.Tensor([1, NaN, 1, NaN, Infinity, Infinity, -0, 1], {dtype})
      assertClose(await a.ne(b).toArray(), [1, 1, 0, 1, 0, 1, 0, 1], 0)
    }
  }))

  await test('compiler regressions: customKernel snapshot before overwrite', isolatedRuntime(async rt => {
    const a = await new rt.Tensor([5, 0], {dtype: 'int32'}).contiguous().realize()
    const result = a.customKernel(p => {
      const old = p.index(0).load(), r = rt.uop.range(2, 0, rt.uop.AxisType.LOOP)
      const write = p.after(old, r).index(0).store(9).end(r)
      return p.after(write).index(1).store(old).sink(new rt.uop.KernelInfo({opts_to_apply: []}))
    })[0]
    assertClose(await result.toArray(), [9, 5], 0)
  }))

  await test('compiler regressions: customKernel reduction as index', isolatedRuntime(async rt => {
    const out = rt.Tensor.zeros([1], {dtype: 'int32'}).contiguous()
    const a = new rt.Tensor([1, 2], {dtype: 'int32'}), b = new rt.Tensor([10, 20, 30, 40], {dtype: 'int32'})
    const result = out.customKernel(a, b, (dst, x, data) => {
      const k = rt.uop.range(2, 0, rt.uop.AxisType.WEAK)
      return dst.index(0).store(data.index(x.index(k).load().sum(k)).load()).sink(
        new rt.uop.KernelInfo({opts_to_apply: []}))
    })[0]
    assertClose(await result.toArray(), [40], 0)
  }))

  await test('compiler regressions: unused reduction keeps effect loop', isolatedRuntime(async rt => {
    const out = rt.Tensor.zeros([1], {dtype: 'int32'}).contiguous()
    const result = out.customKernel(dst => {
      const i = rt.uop.range(3, 0, rt.uop.AxisType.WEAK), cell = dst.after(i).index(0)
      const value = rt.uop.constant(2).after(cell.store(cell.add(1)))
      return dst.after(value.sum(i)).sink(new rt.uop.KernelInfo({opts_to_apply: []}))
    })[0]
    assertClose(await result.toArray(), [3], 0)
  }))

  await test('compiler regressions: explicit SINK writes survive value folds', isolatedRuntime(async rt => {
    for (const fold of ['zero', 'remainder']) {
      const a = new rt.Tensor(fold === 'zero' ? [3, 0] : [0, 0], {dtype: 'int32'}).contiguous()
      const b = new rt.Tensor([1], {dtype: 'int32'}).contiguous()
      const result = a.customKernel(b, (p, q) => {
        let effects, value
        if (fold === 'zero') {
          effects = [p.index(1).store(7)]
          value = p.index(0).add(1).after(effects[0]).mul(0)
        } else {
          effects = [p.index(0).store(p.index(0).load().add(1)), p.index(1).store(8)]
          const x = rt.uop.constant(1, 'int32').after(effects[0])
          const y = rt.uop.constant(2, 'int32').after(effects[1])
          value = x.mul(x).mul(y).cast('bool').where(x, y).mod(1)
        }
        // Keep writes reachable even when their value-only paths fold away.
        return q.index(0).store(value).sink(...effects, new rt.uop.KernelInfo({opts_to_apply: []}))
      })
      await result[0].realize(result[1])
      assertClose(await result[0].toArray(), fold === 'zero' ? [3, 7] : [1, 8], 0)
      assertClose(await result[1].toArray(), [0], 0)
    }
  }))

  await test('upstream backports: indexed self-assignment hazards', isolatedRuntime(async rt => {
    const x = await new rt.Tensor([0, 1, 2], {dtype: 'int32'}).realize()
    x.setitem({step: -1}, x)
    assertClose(await x.toArray(), [2, 1, 0], 0)
    const y = await new rt.Tensor([[0, 1], [2, 3], [4, 5]], {dtype: 'int32'}).realize()
    y.assign(y.add(y.getitem(0)))
    assertClose(await y.toArray(), [0, 2, 2, 4, 4, 6], 0)
    const z = await new rt.Tensor([[0, 1], [2, 3]], {dtype: 'int32'}).realize()
    z.assign(z.roll(1, 0))
    assertClose(await z.toArray(), [2, 3, 0, 1], 0)
  }))

  await test('upstream backports: partial-store gradients', isolatedRuntime(async rt => {
    const x = new rt.Tensor([1, 2, 3, 4], {dtype: 'float32'})
    const y = x.clone(), value = new rt.Tensor([7, 8], {dtype: 'float32'})
    y.getitem({start: 0, stop: 2}).assign(value)
    const [gx, gv] = y.sum().gradient(x, value)
    assertClose(await gx.toArray(), [0, 0, 1, 1], 0)
    assertClose(await gv.toArray(), [1, 1], 0)
  }))

  await test('upstream backports: unsigned constants and intermediate wrap', isolatedRuntime(async rt => {
    const x = await new rt.Tensor([0xffffffff, 0, 0x80000000], {dtype: 'uint32'}).realize()
    assertClose(await x.sub(0x80000001).toArray(), [0x7ffffffe, 0x7fffffff, 0xffffffff], 0)
    for (const [dtype, mask] of [['uint8', 255], ['uint16', 65535]]) {
      const values = Array.from({length: 17}, (_, i) => [mask, 0, 1, 3, mask >>> 1, mask - 1][i % 6])
      const a = await new rt.Tensor(values, {dtype}).realize()
      for (const [out, fn] of [[a.add(1).rshift(4), v => ((v + 1) & mask) >>> 4],
        [a.sub(4).rshift(4), v => ((v - 4) & mask) >>> 4],
        [a.mul(a).rshift(4), v => ((v * v) & mask) >>> 4],
        [a.neg().rshift(4), v => ((-v) & mask) >>> 4],
        [a.lshift(4).rshift(4), v => ((v << 4) & mask) >>> 4],
        [a.add(1).lt(1), v => ((v + 1) & mask) < 1 ? 1 : 0]])
        assertClose(await out.toArray(), values.map(fn), 0)
    }
  }))

  await test('upstream backports: singleton strided writes', isolatedRuntime(async rt => {
    for (const realized of [false, true]) {
      const a = rt.Tensor.zeros(3, 3).contiguous(), b = rt.Tensor.zeros(4).contiguous()
      if (realized) { await a.realize(); await b.realize() }
      a.setitem([{start: 0, stop: 2, step: 2}, {start: 0, stop: 3, step: 3}], 1)
      b.setitem({start: 2, stop: 0, step: -4}, 1)
      assertClose(await a.toArray(), [1, 0, 0, 0, 0, 0, 0, 0, 0], 0)
      assertClose(await b.toArray(), [0, 0, 1, 0], 0)
    }
  }))

  await test('upstream backports: lazy reads keep their write version', isolatedRuntime(async rt => {
    for (const logical of ['always', 'until_realize', 'never']) {
      const t = await new rt.Tensor([0, 0, 0, 0, 0, 0], {dtype: 'float32', logical}).realize()
      const s0 = t.sum()
      t.getitem({stop: 3}).assign(1)
      const s1 = t.sum()
      t.getitem({start: 3}).assign(2)
      const s2 = t.sum()
      assertClose(await s0.toArray(), [0], 0)
      assertClose(await s1.toArray(), [3], 0)
      assertClose(await s2.toArray(), [9], 0)
    }
    const a = (await new rt.Tensor([1, 1], {dtype: 'float32'}).realize()).add(0)
    const b = (await new rt.Tensor([2, 2], {dtype: 'float32'}).realize()).add(0)
    b.getitem({stop: 1}).assign(b.getitem({stop: 1}).add(a.getitem({stop: 1}).mul(0)).add(1))
    a.getitem({stop: 1}).assign(a.getitem({stop: 1}).sub(b.getitem({stop: 1})))
    assertClose(await a.toArray(), [-2, 1], 0)
    assertClose(await b.toArray(), [3, 2], 0)
  }))

  await test('boolean storage reads every nonzero byte as true', async () => {
    const bytes = Array.from({length: 256}, (_, i) => i)
    const source = await new Tensor(bytes, {dtype: 'uint8'}).realize()
    const mask = source.bitcast('bool')
    assertClose(await mask.cast('int32').toArray(), bytes.map(x => Number(x !== 0)), 0)
    assertClose(await mask.logicalNot().bitcast('uint8').toArray(), bytes.map(x => Number(x === 0)), 0)
    assertClose(await source.toArray(), bytes, 0)
  })

  await test('upstream backports: infinities and padded constants', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const x = new Tensor([-Infinity, -Infinity, 0])
    const outputs = [x.getitem({stop: 2}).logsumexp(), x.logcumsumexp(0),
      new Tensor([-Infinity, Infinity, 1, -Infinity]).logaddexp(new Tensor([-Infinity, Infinity, -Infinity, 1]))]
    const expected = [[-Infinity], [-Infinity, -Infinity, 0], [-Infinity, Infinity, 1, 1]]
    for (let j = 0; j < outputs.length; j++) {
      const values = Array.from(await outputs[j].toArray())
      assert(values.length === expected[j].length && values.every((v, i) => v === expected[j][i]), 'infinite log result')
    }
    const padded = new Tensor(5).reshape([1, 1]).expand([1, 2]).pad([[0, 2], [0, 0]])
    assertClose(await padded.add(new Tensor([[1], [2], [3]])).toArray(), [6, 6, 2, 2, 3, 3])
    assertClose(await new Tensor(1).expand([1]).cat(new Tensor(2).expand([2]), new Tensor(3).expand([3])).toArray(), [1, 2, 2, 3, 3, 3])
    assertClose(await new Tensor([1, 2, 3, 4], {dtype: 'int32'}).var().toArray(), [5 / 3])
  }))

  await test('upstream backports: FP8 zero signs and smallest normals', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    for (const [dtype, m, bias] of [['fp8e4m3', 3, 7], ['fp8e5m2', 2, 15], ['fp8e4m3fnuz', 3, 8], ['fp8e5m2fnuz', 2, 16]]) {
      const zero = new Tensor([0, -0], {dtype: 'float32'}).cast(dtype).bitcast('uint8')
      assertClose(await zero.toArray(), [0, dtype.includes('fnuz') ? 0 : 128], 0)
      const bits = Array.from({length: 1 << m}, (_, i) => (1 << m) + i)
      const expected = bits.map((_, i) => (1 + i / (1 << m)) * 2 ** (1 - bias))
      assertClose(await new Tensor(bits, {dtype: 'uint8'}).bitcast(dtype).cast('float32').toArray(), expected, 0)
      const x = new Tensor([[-1, 0, 1], [0, 2, 4]], {dtype: 'float32'}).cast(dtype).contiguous()
      assertClose(await x.max(1).cast('float32').toArray(), [1, 4], 0)
      assertClose(await x.min(1).cast('float32').toArray(), [-1, 0], 0)
      const range = Tensor.arange(0, 10, .1, {dtype}).cast('float32')
      const expectedRange = Tensor.arange(0, 10, .1).cast(dtype).cast('float32')
      assertClose(await range.toArray(), await expectedRange.toArray(), 0)
    }
  }))

  await test('upstream backports: dilated same padding and SELU constants', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const conv = new runtime.nn.Conv2d(1, 1, [3, 5], {padding: 'same', dilation: [2, 3], bias: false})
    assert(conv.padding.join(',') === '6,6,2,2', 'dilation and kernel axes must reverse together')
    const x = Tensor.arange(28 * 31).cast('float32').reshape([1, 1, 28, 31])
    const actual = conv.call(x)
    assert(actual.shape.join(',') === '1,1,28,31', 'same padding changed spatial shape')
    assertClose(await actual.toArray(), await x.conv2d(conv.weight, null, {padding: [6, 6, 2, 2], dilation: [2, 3]}).toArray(), 0)
    const selu = await new Tensor([-1, 1], {dtype: 'float32'}).selu().toArray()
    assertClose(selu, [1.0507009873554805 * 1.6732632423543772 * Math.expm1(-1), 1.0507009873554805], 2e-7)
  }))

  await test('max pool gradient shares padded sums and splits ties', isolatedRuntime(async runtime => {
    const x = new runtime.Tensor([[-2, -3, -5], [-2, -1, -1]], {dtype: 'float32'})
    const pooled = x.sum(0).reshape([1, 1, 1, 3]).maxPool2d([1, 2], {stride: 1, padding: [1, 1, 0, 0]})
    const [grad] = pooled.sum().gradient(x)
    assertClose(await pooled.toArray(), [-4, -4, -4, -6], 0)
    assertClose(await grad.toArray(), [1.5, 1.5, 1, 1.5, 1.5, 1], 0)
  }))

  await test('upstream backports: finite FP8 pool and sort padding', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    for (const dtype of ['fp8e4m3', 'fp8e4m3fnuz', 'fp8e5m2fnuz']) {
      const x = new Tensor([-3, -1, -2], {dtype})
      for (const descending of [false, true]) {
        const [values] = x.sort(-1, descending)
        assertClose(await values.cast('float32').toArray(), descending ? [-1, -2, -3] : [-3, -2, -1], 0)
      }
      const pooled = x.reshape([1, 1, 1, 3]).maxPool2d([1, 2], {stride: 1, padding: [1, 1, 0, 0]})
      assertClose(await pooled.cast('float32').toArray(), [-3, -1, -1, -2], 0)
    }
  }))

  await test('upstream backports: activation values and gradients', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    for (const [op, input, expected] of [
      ['elu', [100, 300], [1, 1]], ['celu', [100, 300], [1, 1]],
      ['selu', [100, 300], [1.0507, 1.0507]], ['erf', [0], [2 / Math.sqrt(Math.PI)]],
      ['asin', [0], [1]], ['asinh', [0], [1]], ['relu6', [0, 6, 7], [0, 0, 0]]
    ]) {
      const x = new Tensor(input, {dtype: 'float32'})
      await x[op]().sum().backward()
      assertClose(await x.grad.toArray(), expected, 2e-5)
    }
    const x = new Tensor([-1e10, 0, 1e10], {dtype: 'float32'})
    assertClose(await x.asinh().toArray(), [-Math.asinh(1e10), 0, Math.asinh(1e10)])
    assertClose(await x.relu6().toArray(), [0, 0, 6])
    assertClose(await x.hardsigmoid().toArray(), [0, .5, 1])
  }))

  await test('upstream backports: view assignments and shape operations', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const x = await new Tensor([1, 2, 3, 4], {dtype: 'float32'}).realize()
    x.reshape([2, 2]).assign(new Tensor([[5, 6], [7, 8]], {dtype: 'float32'}))
    assertClose(await x.toArray(), [5, 6, 7, 8])
    for (const realized of [false, true]) {
      const y = Tensor.zeros(6, 6).contiguous()
      if (realized) await y.realize()
      y.setitem([{step: 1}, {step: 2}], 1)
      assertClose(await y.toArray(), Array.from({length: 36}, (_, i) => i % 2 === 0 ? 1 : 0))
    }
    const data = Tensor.arange(36).cast('float32').reshape([3, 3, 4])
    assertClose(await Tensor.einsum('iij->ij', data).toArray(), [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35])
    assertClose(await new Tensor([[[1, 2, 3]]]).interpolate([1], {mode: 'linear', alignCorners: true}).toArray(), [1])
  }))

  for (const device of pg.core === 'native' ? ['CPU', 'INTERP'] : ['INTERP']) {
    await test(`${device} floating rounding at cast ALU and storage`, isolatedRuntime(async runtime => {
      const Tensor = runtime.Tensor
      const x = await new Tensor([1.005859375, 1.00390625, 1.01171875, -1.005859375], {device}).realize()
      const expected = [1.0078125, 1, 1.015625, -1.0078125]
      assertClose(await x.cast('bfloat16').cast('float32').toArray(), expected, 0)
      const stored = await x.cast('bfloat16').contiguous().realize()
      assertClose(await stored.cast('float32').toArray(), expected, 0)
      const a = await new Tensor([1, 1], {device, dtype: 'bfloat16'}).realize()
      const b = await new Tensor([.005859375, .01171875], {device, dtype: 'bfloat16'}).realize()
      assertClose(await a.add(b).cast('float32').toArray(), [1.0078125, 1.015625], 0)
    }))
  }

  if (supportsF64) await test('INTERP floating rounding FP64 to FP32', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const wide = await new Tensor(new Float64Array([16777217]), {device: 'INTERP', dtype: 'float64'}).realize()
    assertClose(await wide.cast('float32').cast('float64').toArray(), [16777216], 0)
  }))

  await test('half division by a large scalar keeps the quotient and gradient', isolatedRuntime(async rt => {
    const step = x => {
      const q = x.div(100000)
      return [q, q.sum().gradient(x)[0]]
    }
    const run = rt.jitAsync(step)
    try {
      for (const fn of [step, run, run, run]) {
        const [q, dx] = await fn(await new rt.Tensor([0, 60000], {dtype:'float16'}).realizeAsync())
        await q.realizeAsync(dx)
        assertClose(await q.toArrayAsync(), [0, 0.60009765625], 0)
        assertClose(await dx.toArrayAsync(), [168 * 2 ** -24, 168 * 2 ** -24], 0)
      }
    } finally { await run.dispose() }
  }))

  await test('half division before and after capture', isolatedRuntime(async rt => {
    const eps = 17 * 2 ** -24 // nearest half to 1e-6
    const half = a => new rt.Tensor(a, {dtype:'float16'}).reshape([2, a.length / 2]).realizeAsync()
    for (const kind of ['max', 'squareSum', 'pointwise', 'row']) {
      const step = (x, y) => {
        const d = kind === 'max' ? x.max(-1, true).add(1e-6) : kind === 'squareSum' ? x.square().sum(-1, true).add(1e-6) : y
        const q = x.div(d)
        return [q, ...q.mul(eps * 4096).sum().gradient(...(d === y ? [x, y] : [x]))]
      }
      const run = rt.jitAsync(step)
      try {
        for (const [i, fn] of [step, run, run, run].entries()) {
          const u = [0, 0, 0, 0, 1, -1, -1, 0]
          if (i % 2) u.reverse()
          const [q, dx, dy] = await fn(await half(u.map(n => n * eps)), await half(kind === 'row' ? [eps, eps] : u.map(() => eps)))
          // Read stored halves. toArrayAsync otherwise casts to float before realization.
          await q.realizeAsync(dx, ...(dy ? [dy] : []))
          assertClose(await q.toArrayAsync(), u.map(n => kind === 'max' ? n / 2 : n), 0)
          const gx = [4096, 4096, 4096, 4096, 3072, 2048, 2048, 2048]
          if (i % 2) gx.reverse()
          assertClose(await dx.toArrayAsync(), kind === 'max' ? gx : u.map(() => 4096), 0)
          if (kind === 'row') assertClose(await dy.toArrayAsync(), i % 2 ? [4096, 0] : [0, 4096], 0)
          if (kind === 'pointwise') assertClose(await dy.toArrayAsync(), u.map(n => -n * 4096), 0)
        }
      } finally { await run.dispose() }
    }
  }))

  if (supportsF16) await test('upstream backports: half rounding and max gradient', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const rounded = Array.from(await new Tensor([70000, 1.0001, -70000]).cast('float16').cast('float32').toArray())
    assert(rounded[0] === Infinity && rounded[1] === 1 && rounded[2] === -Infinity, `half roundtrip: ${rounded}`)
    const stored = await new Tensor([1.0001]).cast('float16').contiguous().cast('float32').toArray()
    assert(stored[0] === 1, 'stored half must round on every backend')
    const cmp = new Tensor([-1, 1], {dtype: 'float16'}).gt(0)
    assertClose(await cmp.where(Tensor.ones(2, {dtype: 'float16'}), Tensor.zeros(2, {dtype: 'float16'})).cast('float32').toArray(), [0, 1], 0)
    const x = Tensor.ones(70000, {dtype: 'float16'}).contiguous()
    await x.max().backward()
    const values = await x.grad.cast('float32').toArray()
    // Round the reciprocal of the full float32 count to half.
    const expected = 240 * 2 ** -24
    assert(values.length === 70000 && values.every(v => v === expected), `half tie gradient: ${values[0]}, expected ${expected}`)
  }))

  async function testIf(cond, name, fn) {
    if (!cond) {
      console.log(`  [SKIP] ${name}`)
      skipped++
      return
    }
    await test(name, fn)
  }

  console.log(`Core: ${pg.core}, device: ${pg.device}\n`)

  await test('generated pointer/scalar ABI is complete on this backend', async () => {
    const generated = require('../src/core/generated')({})
    for (const name of Object.keys(generated)) {
      assert(typeof pg._core.ffi[name] === 'function', `missing shared ABI: ${name}`)
    }
    Tensor.manualSeed(7)
    const a = Tensor.rand(4)
    Tensor.manual_seed(7)
    const b = Tensor.rand(4)
    try { assertClose(await a.toArray(), await b.toArray(), 0) }
    finally { a.dispose(); b.dispose(); Tensor.manualSeed(0) }
  })

  await test('random_bits reads an explicit counter without advancing it', async () => {
    const key = new Tensor(new Uint32Array([2, 4]))
    const counter = new Tensor(new Uint32Array([0xffffffff, 8]))
    const bits = Tensor.random_bits(key, counter, 5)
    try {
      assert(bits.dtype === 'uint32')
      assertClose(await bits.toArray(), [3773166357, 1213101594, 4135231663, 2095416054, 2523366721], 0)
      assertClose(await counter.toArray(), [0xffffffff, 8], 0)
    } finally { key.dispose(); counter.dispose(); bits.dispose() }
  })

  await test('graph logsumexp returns a graph handle on every backend', () => {
    const x = new Tensor([[1, 2, 3], [2, 4, 7]])
    try {
      const ffi = pg._core.ffi
      const root = ffi.poly_uop_logsumexp(x._ctx, ffi.poly_tensor_uop_physical(x._tensor), 1, 0)
      assert(ffi.poly_uop_ndim(x._ctx, root) === 1)
    } finally { x.dispose() }
  })

  await test('integer ABI rejects lossy scalars and dimensions', () => {
    const x = new Tensor([1], { dtype: 'int64' })
    const ffi = pg._core.ffi
    const rejected = fn => {
      let threw = false
      try {
        const result = fn()
        if (result) ffi.poly_tensor_release(result)
      } catch (_) { threw = true }
      assert(threw, 'invalid integer accepted by ABI')
    }
    try {
      for (const value of [1.5, NaN, Infinity, 2 ** 53, -(2 ** 53), '1', 1n << 63n, -(1n << 63n) - 1n]) {
        rejected(() => ffi.poly_tensor_const_like_int(x._ctx, x._tensor, value))
      }
      for (const value of [1.5, NaN, Infinity, 2 ** 53, '1']) {
        rejected(() => ffi.poly_tensor_reshape(x._ctx, x._tensor, [value], 1))
      }
    } finally { x.dispose() }
  })

  await test('integer ABI preserves BigInt values and dimension arrays', async () => {
    const x = new Tensor([0], { dtype: 'int64' })
    const ffi = pg._core.ffi
    try {
      for (const value of [-(1n << 63n), (1n << 63n) - 1n, 9007199254740993n]) {
        const raw = ffi.poly_tensor_const_like_int(x._ctx, x._tensor, value)
        const result = x._makeResultFromCore(raw)
        try { assert((await result.toArray())[0] === value, 'int64 precision lost') }
        finally { result.dispose() }
      }
      // Both scratch (<=8) and allocated (>8) marshalling paths.
      for (const rank of [1, 9]) {
        const dims = Array(rank).fill(1n)
        const raw = ffi.poly_tensor_reshape(x._ctx, x._tensor, dims, rank)
        assert(raw, 'BigInt dimensions rejected')
        ffi.poly_tensor_release(raw)
      }
    } finally { x.dispose() }
  })

  await test('reduction ABI accepts full rank and rejects invalid axes arrays', async () => {
    const x = Tensor.ones(Array(64).fill(1))
    const ffi = pg._core.ffi
    const axes = Array.from({length: 64}, (_, i) => i)
    try {
      for (const name of ['prod', 'logsumexp', 'all', 'any', 'sum_dtype_by_id']) {
        const call = (values, count) => ffi[`poly_tensor_${name}`](
          x._ctx, x._tensor, values, count, false,
          ...(name === 'sum_dtype_by_id' ? [pg._core.dtypeIds.float32] : []))
        // All inputs are singleton ones.
        const raw = call(axes, axes.length)
        assert(raw, `${name}: full-rank axes rejected`)
        const result = x._makeResultFromCore(raw)
        try { assertClose(await result.toArray(), [1], 1e-6) }
        finally { result.dispose() }
        for (const [values, count] of [[[0.5], 1], [[NaN], 1], [[0], 0], [[], 1],
          [[0], 1.5], [[0], 4294967297], [Array(65).fill(0), 65]]) {
          let threw = false
          try {
            const invalid = call(values, count)
            if (invalid) ffi.poly_tensor_release(invalid)
          } catch (_) { threw = true }
          assert(threw, `${name}: invalid axes accepted`)
        }
      }
    } finally { x.dispose() }
  })

  await test('paired and multi-array ABI validates every array and preserves full rank', async () => {
    const ffi = pg._core.ffi
    const x = Tensor.ones(Array(64).fill(1))
    try {
      const raw = ffi.poly_tensor_pad_mode(x._ctx, x._tensor, Array(128).fill(0), 64, 1)
      assert(raw, 'full-rank padding rejected')
      ffi.poly_tensor_release(raw)
      for (const call of [
        () => ffi.poly_tensor_shrink(x._ctx, x._tensor, [0, 1, 0, 1], 1),
        () => ffi.poly_tensor_pad_value_float(x._ctx, x._tensor, [0, 0], 0, 0),
        () => ffi.poly_tensor_pool(x._ctx, x._tensor, [1], 1, [1, 1], [1]),
        () => ffi.poly_tensor_pool(x._ctx, x._tensor, [1], 1, [1], [1, 1]),
        ...[NaN, Infinity, -1, 1.5, 4294967297].map(count =>
          () => ffi.poly_tensor_shrink(x._ctx, x._tensor, [0, 1], count)),
      ]) {
        let threw = false
        try { const result = call(); if (result) ffi.poly_tensor_release(result) }
        catch (_) { threw = true }
        assert(threw, 'mismatched array length accepted')
      }
    } finally { x.dispose() }
  })

  await test('owned pair ABI preserves independent results and rejects invalid scalars', async () => {
    const x = new Tensor([3, 1, 2]), ffi = pg._core.ffi
    try {
      const first = ffi.poly_tensor_sort(x._ctx, x._tensor, 0, 0)
      const second = ffi.poly_tensor_topk(x._ctx, x._tensor, 2n, 0, 1, 1)
      // Releasing one member must not release its sibling or a later result.
      ffi.poly_tensor_release(first[0])
      ffi.poly_tensor_release(second[1])
      const indices = x._makeResultFromCore(first[1]), values = x._makeResultFromCore(second[0])
      try {
        assertClose(await indices.toArray(), [1, 2, 0])
        assertClose(await values.toArray(), [3, 2])
      } finally { indices.dispose(); values.dispose() }
      for (const k of [1.5, NaN, 2 ** 53, 1n << 63n]) {
        let threw = false
        try { const pair = ffi.poly_tensor_topk(x._ctx, x._tensor, k, 0, 1, 1); pair.forEach(p => ffi.poly_tensor_release(p)) }
        catch (_) { threw = true }
        assert(threw, 'invalid top-k integer accepted')
      }
    } finally { x.dispose() }
  })

  await test('paired padding ABI preserves int64 fill values', async () => {
    const x = new Tensor([0], {dtype: 'int64'}), ffi = pg._core.ffi
    try {
      const value = 9007199254740993n
      const raw = ffi.poly_tensor_pad_value_int(x._ctx, x._tensor, [1, 0], 1, value)
      const y = x._makeResultFromCore(raw)
      try { assert((await y.toArray())[0] === value, 'padding fill value rounded') }
      finally { y.dispose() }
    } finally { x.dispose() }
  })

  await test('contiguous storage views preserve offsets on readback and reuse', async () => {
    const x = new Tensor([1, 2, 3, 4])
    let view, out
    try {
      await x.realizeAsync()
      view = x.shrink([[1, 3]])
      assertClose(await view.toArrayAsync(), [2, 3])
      out = view.add(10)
      assertClose(await out.toArrayAsync(), [12, 13])
      assertClose(await x.toArrayAsync(), [1, 2, 3, 4])
    } finally { if (out) out.dispose(); if (view) view.dispose(); x.dispose() }
  })

  await test('overlapping storage views preserve reads and in-place writes', async () => {
    const raw = Float32Array.from({length: 1024}, (_, i) => i % 17)
    const x = new Tensor(raw, {dtype: 'float32'})
    const owned = [x]
    const keep = t => { owned.push(t); return t }
    try {
      await x.realize()
      // The aligned sub-buffer has a different handle but shares x's storage.
      const view = keep(keep(x.shrink([[512, 518]])).contiguous())
      await view.realizeAsync()
      const scalar = keep(view.shrink([[0, 1]]))
      const out = keep(x.add(scalar))
      assertClose(await out.toArrayAsync(), Array.from(raw, v => v + raw[512]), 0)
      const left = keep(keep(x.shrink([[0, 512]])).contiguous())
      const right = keep(keep(x.shrink([[512, 1024]])).contiguous())
      await left.realizeAsync(); await right.realizeAsync()
      assertClose(await keep(left.add(right)).toArrayAsync(),
        Array.from(raw.slice(0, 512), (v, i) => v + raw[i + 512]), 0)
      x.assign(keep(x.add(scalar)))
      assertClose(await x.toArrayAsync(), Array.from(raw, v => v + raw[512]), 0)
    } finally { for (const t of owned.reverse()) await t.dispose() }
  })

  await test('overlapping storage views preserve JIT replay', async () => {
    const x = new Tensor(new Float32Array(1024), {dtype: 'float32'})
    await x.realizeAsync()
    const slice = x.shrink([[512, 518]])
    const view = slice.contiguous()
    await view.realizeAsync()
    await slice.dispose()
    const scalar = view.shrink([[0, 1]])
    const step = pg.jit(value => value.add(scalar).realize())
    const outputs = new Set()
    try {
      for (let i = 0; i < 4; i++) {
        const values = Float32Array.from({length: 1024}, (_, j) => j % 17 + i)
        await x.copyFromAsync(values)
        const out = await (step.async || step)(x)
        outputs.add(out)
        assertClose(await out.toArrayAsync(), Array.from(values, v => v + values[512]), 0)
      }
    } finally {
      await step.dispose()
      for (const out of outputs) await out.dispose()
      await scalar.dispose(); await view.dispose()
      await x.dispose()
    }
  })

  await test('shared variance preserves correction and integer accumulation', async () => {
    for (const dtype of ['float32', 'int32']) {
      const x = new Tensor([[1, 2, 3], [2, 4, 7]], { dtype })
      const v = x.var(1, false, 0)
      const excessive = x.var(1, false, 3)
      try {
        assertClose(await v.toArray(), [2 / 3, 38 / 9], 1e-5)
        assert((await excessive.toArray()).every(v => v === Infinity))
      } finally { x.dispose(); v.dispose(); excessive.dispose() }
    }
  })

  await testIf(pg.device === 'cuda', 'CUDA compiled QR releases graph scratch', isolatedRuntime(async rt => {
    for (let iteration = 0; iteration < 3; iteration++) {
      const outputs = new Set()
      const x = rt.Tensor.ones([64, 8])
      const stage = rt.compile(a => {
        const out = a.qr('r')
        outputs.add(out)
        return out
      }, [x])
      try {
        const out = stage.run([x])
        outputs.add(out)
        assert((await out.toArray()).every(Number.isFinite), 'QR output must be finite')
      } finally {
        stage.dispose()
        for (const out of outputs) out.dispose()
        x.dispose()
      }
      rt.clearScheduleCache()
      rt.collect()
      assert(rt.stats().coreStats.bufferOwnedCurrentBytes === 0,
        `dead graph retained scratch: ${JSON.stringify(rt.stats().coreStats)}`)
    }
  }))

  for (const dtype of ['float32', 'float64']) {
    await testIf(dtype !== 'float64' || supportsF64, `${dtype} tanh accuracy and gradients`, async () => {
      const values = [-1000, -20, -1, -.25, -.249999, -1e-7, -1e-30, -0,
        0, 1e-30, 1e-7, .249999, .25, 1, 20, 1000]
        .map(v => dtype === 'float32' ? Math.fround(v) : v)
      const x = new Tensor(values, { dtype })
      const y = x.tanh()
      const loss = y.sum()
      const special = new Tensor([-Infinity, Infinity, NaN], { dtype })
      const specialResult = special.tanh()
      try {
        await loss.backward()
        const actual = await y.toArray()
        const tolerance = dtype === 'float32' ? 3e-7 : 3e-15
        for (let i = 0; i < values.length; i++) {
          const expected = Math.tanh(values[i])
          assert(Math.abs(actual[i] - expected) <= tolerance * Math.abs(expected),
            `tanh(${values[i]}) = ${actual[i]}, expected ${expected}`)
        }
        assert(Object.is(actual[7], -0) && Object.is(actual[8], 0), 'tanh preserves signed zero')
        const gradient = await x.grad.toArray()
        assert(gradient.every(Number.isFinite), 'unselected branches must not poison gradients')
        assertClose(gradient, values.map(v => 1 - Math.tanh(v) ** 2), tolerance * 4)
        const limits = await specialResult.toArray()
        assert(limits[0] === -1 && limits[1] === 1 && Number.isNaN(limits[2]),
          `tanh limits: ${limits.map(String).join(', ')}`)
      } finally {
        if (x.grad) x.grad.dispose()
        for (const tensor of [loss, y, x, specialResult, special]) tensor.dispose()
      }
    })
  }

  await testIf(supportsF64, 'float64 sine full range reduction', async () => {
    const values = [0, -0, 29.999999, 30, 30.000001, 31.2, 1000.1, -1780566.693,
      1e15, -1e25, 1e30, -1e100, Number.MAX_VALUE, Infinity, -Infinity, NaN]
    for (let e = 0; e < 1024; e += 31) values.push(2 ** e, -1.23456789 * 2 ** e)
    for (let q = 1; q <= 32; q++) values.push(q * Math.PI / 2)
    const x = new Tensor(values, {dtype: 'float64'})
    const y = x.sin()
    try {
      const actual = await y.toArray()
      assertClose(actual, values.map(Math.sin), 2e-15)
      for (let i = 0; i < values.length; i++) {
        const expected = Math.sin(values[i])
        if (Number.isFinite(expected) && expected !== 0) {
          assert(Math.abs((actual[i] - expected) / expected) < 2e-14,
            `float64 sine relative error at ${values[i]}: ${actual[i]} vs ${expected}`)
        }
      }
    }
    finally { y.dispose(); x.dispose() }
    // Cosine remains the pinned sin(pi/2-x) composition. At these phases its
    // subtraction rounding is below 2e-10, unlike the old reduction's 1e-4.
    const phases = [31.2, -1000.1, -1780566.693, 1946594.878]
    const a = new Tensor(phases, {dtype: 'float64'}), b = a.cos()
    try { assertClose(await b.toArray(), phases.map(Math.cos), 2e-10) }
    finally { b.dispose(); a.dispose() }
  })

  // Saturation is the Wasm JIT's conversion contract, not the INTERP/WebGPU
  // backends that can also execute inside the Wasm-hosted core.
  await testIf(backend === 'wasm', 'Wasm JIT saturating scalar float casts', async () => {
    for (const dtype of ['float32', 'float64']) {
      for (const [target, value, expected] of [
        ['int32', 1e30, 2147483647], ['int32', -1e30, -2147483648],
        ['uint32', -1e30, 0], ['uint32', 1e30, 4294967295],
        ['int32', NaN, 0], ['int32', Infinity, 2147483647],
        ['int64', 1e30, 9223372036854775807n], ['int64', -1e30, -9223372036854775808n],
        ['uint64', -1e30, 0n], ['uint64', 1e30, 18446744073709551615n],
        ['uint8', -1.25, 255], ['int32', -1.75, -1],
      ]) {
        const x = new Tensor([value], {dtype}), y = x.cast(target)
        try { assert((await y.toTypedArray())[0] === expected, `${dtype}->${target}: ${value}`) }
        finally { y.dispose(); x.dispose() }
      }
    }
    const values = [8e9, 1e20, 1e30, -1e30].map(Math.fround)
    const x = new Tensor(values, {dtype: 'float32'}), y = x.sin()
    try { assertClose(await y.toArray(), values.map(Math.sin), 2e-6) }
    finally { y.dispose(); x.dispose() }
  })

  await test('device identity rejects unknown targets without AUTO fallback', async () => {
    const source = new Tensor([1, 2, 3])
    const scalar = new Tensor(1)
    const sourceDevice = source.uop.device
    try {
      for (const device of ['bogus', 'CUDA:1', 'HIP:1']) {
        const requests = [
          ['array', () => new Tensor([1, 2], {device})],
          ['scalar', () => new Tensor(1, {device})],
          ['empty', () => Tensor.empty([2], {device})],
          ['clone', () => source.clone(device)],
          ['to', () => source.to(device)],
          ['scalar to', () => scalar.to(device)],
        ]
        for (const [name, request] of requests) {
          let rejected = false
          let result
          try { result = request() } catch (e) { rejected = /unsupported device/i.test(e.message) }
          if (result && result !== source && result !== scalar) result.dispose()
          assert(rejected, `${name} accepted unsupported device ${device}`)
        }
      }
      assertShape(source.shape, [3])
      assert(source.uop.device === sourceDevice, 'failed request changed source placement')
    } finally {
      scalar.dispose()
      source.dispose()
    }
  })

  await test('device identity preserves DISK path case without executing it', async () => {
    const source = new Tensor([1, 2, 3], {dtype:'float32'})
    const first = source.to('DISK:temp/CaseSensitive.bin')
    const second = first.to('DISK:temp/Different.bin')
    assert(first.device === 'DISK:temp/CaseSensitive.bin', `lost path: ${first.device}`)
    assert(second.device === 'DISK:temp/Different.bin', `lost path: ${second.device}`)
    assert(first !== second, 'distinct paths collapsed to one backend identity')
    assert(first.to(first.device) === first, 'same exact device should return self')
    first.dispose()
    second.dispose()
    source.dispose()
  })

  // -- Creation --

  await test('construction const preserves UOp dtype and bound value', async () => {
    const value = new Tensor(1.5, {dtype: 'float32'})
    const out = Tensor.const(value.uop, 'int8')
    assert(out.dtype === 'int8', 'const did not cast its UOp')
    assert((await out.item()) === 1, 'const returned the wrong cast value')
    const variable = pg.uop.variable('construction_bound', 1, 10)
    const bound = variable.bind(5)
    const scalar = Tensor.const(bound, 'int32')
    assert((await scalar.item()) === 5, 'const lost its bound value')
    scalar.dispose(); bound.dispose(); variable.dispose()
    out.dispose()
    value.dispose()
  })

  await test('construction empty preserves named disk storage without host I/O', async () => {
    const out = Tensor.empty([4], {dtype: 'float32', device: 'disk:CaseSensitive.bin'})
    assert(out.device === 'DISK:CaseSensitive.bin', 'empty lost the disk path')
    assert(!out.uop.is_realized, 'empty allocated storage during construction')
    let rejected = false
    try {
      pg._core.ffi.poly_tensor_empty_uop_name_by_id(pg._core.ctx, 0, [], 1, 'disk:bad')
    } catch (e) { rejected = /shape length/.test(e.message) }
    assert(rejected, 'FFI accepted a shape length mismatch')
    out.dispose()
  })

  await test('construction empty preserves symbolic dimensions', async () => {
    const n = pg.uop.variable('empty_batch', 1, 32), bound = n.bind(17)
    const matrix = Tensor.empty([bound,2]), vector = Tensor.empty(bound)
    try {
      assert(JSON.stringify(matrix.shape) === '[32,2]', 'empty lost bounded capacity')
      assert(JSON.stringify(vector.shape) === '[32]', 'trailing UOp was parsed as options')
      assert(matrix.uop.op === pg._core.ops.SHRINK, 'empty must retain its symbolic view')
      const weight = new Tensor([2.0,3.0], {dtype:'float32'})
      let mixed
      try {
        // Symbolic and host-backed factories must resolve the same Runtime device.
        mixed = matrix.mul(weight)
        assertShape(mixed.shape, [32,2])
      } finally { if (mixed) mixed.dispose(); weight.dispose() }
      for (const bad of [NaN, Infinity, 1.5, -1]) {
        let rejected = false
        try { Tensor.empty([bad]) } catch { rejected = true }
        assert(rejected, 'invalid dimension was coerced into storage')
      }
    } finally { matrix.dispose(); vector.dispose(); bound.dispose(); n.dispose() }
  })

  await test('construction rejects a failed UOp cast instead of creating zero', async () => {
    const source = pg.uop.constant(1.5, 'float32')
    source.cast = () => null
    let rejected = false, output
    try { output = new Tensor(source, {dtype: 'int8'}) }
    catch (e) { rejected = /cast failed/.test(e.message) }
    finally { if (output) output.dispose(); source.dispose() }
    assert(rejected, 'failed cast became a zero Tensor')
  })

  async function checkReductionBindings(rt) {
    for (const [a, b] of [[4, 4], [5, 4], [6, 5]]) {
      const inputs = Array.from({length: a + b}, (_, i) =>
        new rt.Tensor(new Float32Array(i < a ? 3 : 4).fill(1)))
      await inputs[0].realizeAsync(...inputs.slice(1))
      const sum = xs => xs.reduce((x, y) => x.add(y)).sum()
      const before = rt.stats().coreStats.kernelCount
      const out = sum(inputs.slice(0, a)).add(sum(inputs.slice(a)))
      assertClose(await out.toArrayAsync(), [3 * a + 4 * b], 0)
      const limit = rt.device === 'webgpu'
        ? rt._core.Module.__polygradWebGpuState.device.limits.maxStorageBuffersPerShaderStage : Infinity
      const expected = a + b + 1 <= limit ? 1 : 2
      assert(rt.stats().coreStats.kernelCount - before === expected, 'unexpected reduction split at ' + limit)
      for (const t of [...inputs, out]) t.dispose()
    }
  }
  await test('combined reductions respect storage bindings', isolatedRuntime(checkReductionBindings))

  await test('large irregular FP32 fractional mean and gradient', isolatedRuntime(async rt => {
    await rt.ContextAsync({ TRAINING: 1 }, async () => {
      const x = new rt.Tensor(new Float32Array(1000003).fill(.1))
      const w = new rt.Tensor(Float32Array.of(1)).is_param_()
      await x.realizeAsync(w)
      const loss = x.mul(w).mean()
      loss.backward()
      const grad = w.grad
      await loss.realizeAsync(grad)
      assertClose([await loss.itemAsync(), await grad.itemAsync()], [.1, .1], 2e-7)
      for (const t of [x, w, loss, grad]) t.dispose()
    })
  }))

  await test('uneven WebGPU grids guard JIT tails and overlapping writes', isolatedRuntime(async rt => {
    const n = 65537
    const a = Float32Array.from({length: n}, (_, i) => i % 53 - 23)
    const x = new rt.Tensor(a)
    const step = rt.jitAsync(async t => t.add(1).realizeAsync())
    const outputs = new Set()
    try {
      for (let k = 0; k < 4; k++) {
        const input = Float32Array.from(a, v => v + k)
        await x.copyFromAsync(input)
        const out = await step(x)
        outputs.add(out)
        assertClose(await out.toArrayAsync(), Float32Array.from(input, v => v + 1), 0)
      }
    } finally {
      await step.dispose()
      for (const t of outputs) await t.dispose()
      await x.dispose()
    }

    const m = 100003
    const raw = Float32Array.from({length: m + 2}, (_, i) => i % 41)
    const w = await new rt.Tensor(raw).realizeAsync()
    const src = w.shrink([[0, m]]), dst = w.shrink([[1, m + 1]])
    const value = src.add(7)
    try {
      await dst.assign(value).realizeAsync()
      assertClose(await w.toArrayAsync(),
        Float32Array.from(raw, (v, i) => i && i <= m ? raw[i - 1] + 7 : v), 0)
    } finally { for (const t of [value, src, dst, w]) await t.dispose() }
  }))

  await test('large irregular FP32 sum masks the padded tail after exp', isolatedRuntime(async rt => {
    const n = 4099
    const a = new rt.Tensor(new Float32Array(n)).reshape(n, 1)
    const b = new rt.Tensor(new Float32Array(n))
    const out = a.sub(b).exp().sum()
    assertClose(await out.toArrayAsync(), [Math.fround(n * n)], 2)
    for (const t of [a, b, out]) t.dispose()
  }))

  await test('large irregular FP32 sum keeps cancelling partials finite', isolatedRuntime(async rt => {
    const n = 16777259, start = Math.ceil(n / 256)
    const x = new Float32Array(start + 2)
    // The negative terms overflow if accumulated before scaling.
    x[0] = 3e38
    x[start] = x[start + 1] = -2e38
    const a = new rt.Tensor(x)
    const out = a.pad([[0, n - x.length]]).sum()
    assertClose(await out.toArrayAsync(), [Math.fround(x[0] + x[start] + x[start + 1])], 0)
    a.dispose()
    out.dispose()
  }))

  await testIf(pg.device === 'webgpu', 'large irregular FP32 loss and gradient', isolatedRuntime(async rt => {
    await rt.ContextAsync({ TRAINING: 1 }, async () => {
      const a = new rt.Tensor(new Float32Array(4099).fill(1)).reshape(4099, 1)
      const b = new rt.Tensor(new Float32Array(8191).fill(1)).reshape(1, 8191)
      const w = new rt.Tensor([0.5], { dtype: 'float32' }).is_param_()
      await a.realizeAsync(b, w)
      const loss = a.mul(b).mul(w).square().mean()
      loss.backward()
      const grad = w.grad
      await loss.realizeAsync(grad)
      assertClose([await loss.itemAsync(), await grad.itemAsync()], [0.25, 1], 2e-6)
      for (const t of [a, b, w, loss, grad]) t.dispose()
    })
  }))

  await test('execution scalar reductions and virtual oneHot', async () => {
    for (const axis of [0, -1]) {
      const x = new Tensor(2.0, { dtype: 'float32' })
      assertClose(await x.sum(axis).toArray(), [2])
      assertClose(await x.softmax(axis).toArray(), [1])
      assertClose(await x.logSoftmax(axis).toArray(), [0])
    }
    const x = new Tensor([1, 2, 4]).oneHot(6)
    const before = x.uop.key
    await x.realizeAsync()
    assert(x.uop.key === before, 'virtual realization changed its graph')
    assertClose(await x.toArray(), [0,1,0,0,0,0, 0,0,1,0,0,0, 0,0,0,0,1,0])
  })

  await test('emulated dtype looped max and min preserve accumulator storage', async () => {
    const before = pg.noopt
    try {
      pg.noopt = 1
      for (const dtype of ['float16', 'bfloat16', 'fp8e4m3', 'fp8e5m2', 'fp8e4m3fnuz', 'fp8e5m2fnuz']) {
        // tinygrad #18278: retain a looped accumulator, including on small inputs.
        if (dtype === 'float16' && !supportsF16) {
          // WebGPU's public half API requires shader-f16 even though core
          // lowering can emulate it (covered by the forced-emulation C test).
          const input = new Tensor([1])
          let error
          try { input.cast(dtype) } catch (e) { error = e }
          finally { input.dispose() }
          assert(error && /float16 is not supported/.test(error.message), 'unsupported half must reject')
          continue
        }
        const x = new Tensor([0,1,2,3,4,5,6,7]).cast(dtype).reshape(2,4).contiguous()
        await x.realizeAsync()
        const maximum = x.max(1).cast('float32')
        try {
          assertClose(await maximum.toArray(), [3,7], 0)
          const minimum = x.min(1).cast('float32')
          try { assertClose(await minimum.toArray(), [0,4], 0) }
          finally { minimum.dispose() }
        } finally { maximum.dispose(); x.dispose() }
      }
    } finally { pg.noopt = before }
  })

  await test('execution NOOPT policy restores and computes product', async () => {
    const before = pg.noopt
    try {
      for (const mode of [0, 1, 0]) {
        pg.noopt = mode
        assert(pg.noopt === mode, 'NOOPT core value disagrees')
        assertClose(await new Tensor([1, 2, 3], { dtype: 'float32' }).prod().toArray(), [6])
      }
    } finally { pg.noopt = before }
  })

  await testIf(['cpu', 'wasm', 'webgpu'].includes(pg.device), 'execution compile failure restores assignment and aliases', isolatedRuntime(async rt => {
    const x = new rt.Tensor([1, 2, 3, 4], {dtype: 'float32'})
    const y = new rt.Tensor([5, 6, 7, 8], {dtype: 'float32'})
    await x.realizeAsync()
    await y.realizeAsync()
    const alias = y.reshape(2, 2)
    y.assign(x.mul(7.125).add(3.25))
    const roots = [y.uop.key, alias.uop.key]
    const module = rt._core.Module
    const device = module && module.__polygradWebGpuState && module.__polygradWebGpuState.device
    let restore, failures = 0
    if (device) {
      const original = device.createComputePipeline
      device.createComputePipeline = function () {
        failures++
        throw new Error('intentional test pipeline failure')
      }
      restore = () => { device.createComputePipeline = original }
    } else if (module) {
      const original = WebAssembly.Module
      WebAssembly.Module = function () {
        failures++
        throw new Error('intentional test Wasm compilation failure')
      }
      restore = () => { WebAssembly.Module = original }
    } else {
      const oldCC = process.env.CC, oldCache = process.env.POLY_CACHE
      process.env.CC = '/bin/false'
      process.env.POLY_CACHE = '0'
      restore = () => {
        if (oldCC === undefined) delete process.env.CC; else process.env.CC = oldCC
        if (oldCache === undefined) delete process.env.POLY_CACHE; else process.env.POLY_CACHE = oldCache
      }
    }
    let failed = false
    try { await y.realizeAsync() } catch (_) { failed = true }
    finally { restore() }
    assert(failed, 'injected compiler failure was not observed')
    if (module) assert(failures > 0, 'compiler injection was bypassed')
    assert(y.uop.key === roots[0] && alias.uop.key === roots[1], 'failure changed roots')
    assertClose(await y.toArrayAsync(), [10.375, 17.5, 24.625, 31.75])
    assertClose(await alias.toArrayAsync(), [10.375, 17.5, 24.625, 31.75])
    assertClose(await x.toArrayAsync(), [1, 2, 3, 4])
  }))

  await testIf(pg.device === 'webgpu', 'execution submit failure rejects damaged aliases', isolatedRuntime(async rt => {
    const x = new rt.Tensor([1, 2, 3, 4], {dtype: 'float32'})
    const y = new rt.Tensor([5, 6, 7, 8], {dtype: 'float32'})
    await x.realizeAsync()
    await y.realizeAsync()
    const alias = y.reshape(2, 2)
    y.assign(x.mul(8.125))
    const queue = rt._core.Module.__polygradWebGpuState.device.queue
    const original = queue.submit
    let submissions = 0, failed = false
    queue.submit = function (commands) {
      original.call(this, commands)
      submissions++
      throw new Error('intentional failure after submission')
    }
    try { await y.realizeAsync() } catch (_) { failed = true }
    finally { queue.submit = original }
    assert(failed && submissions === 1, 'submission failure was not exercised')
    for (const t of [y, alias]) {
      let rejected = false
      try { await t.toArrayAsync() } catch (_) { rejected = true }
      assert(rejected, 'failed write remained readable through an alias')
    }
    assertClose(await x.toArrayAsync(), [1, 2, 3, 4])
  }))

  await test('execution BEAM_COMPARE policy reaches core', async () => {
    const old = pg.beamCompare
    try {
      for (const mode of [1, 0, 1]) {
        pg.beamCompare = mode
        assert(pg.beamCompare === mode && pg._core.ffi.poly_get_beam_compare() === mode,
          'BEAM_COMPARE did not reach C')
      }
      let rejected = false
      try { pg.beamCompare = 0.5 } catch (e) { rejected = /int32/.test(e.message) }
      assert(rejected && pg.beamCompare === 1, 'invalid policy mutated C state')
    } finally { pg.beamCompare = old }
  })

  await test('execution IGNORE_BEAM_CACHE policy reaches core', async () => {
    const old = pg.ignoreBeamCache
    try {
      for (const mode of [1, 0, 1]) {
        pg.ignoreBeamCache = mode
        assert(pg.ignoreBeamCache === mode, 'IGNORE_BEAM_CACHE core value disagrees')
        assert(pg._core.ffi.poly_get_ignore_beam_cache() === mode, 'policy did not reach C')
      }
      let rejected = false
      try { pg.ignoreBeamCache = 0.5 } catch (e) { rejected = /int32/.test(e.message) }
      assert(rejected && pg.ignoreBeamCache === 1, 'invalid policy mutated C state')
    } finally { pg.ignoreBeamCache = old }
  })

  await testIf(pg.device === 'webgpu', 'execution WebGPU pipeline validation rejects without caching', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]));
    await x.realizeAsync();
    const state = rt._core.Module.__polygradWebGpuState;
    const device = state.device;
    const y = x.mul(7.375).add(2.625);
    const root = y.uop.key;
    const count = state.pipelines.size;
    const create = device.createComputePipeline;
    let rejected = false, failure, attempts = 0;
    device.createComputePipeline = function(desc) {
      attempts++;
      // A real validation error returns an invalid object, not a JS exception.
      return create.call(this, {...desc, compute: {...desc.compute, entryPoint: 'missing_entry'}});
    };
    try { await y.realizeAsync(); } catch (error) { rejected = true; failure = error; }
    finally { device.createComputePipeline = create; }
    assert(attempts > 0, 'pipeline validation injection was bypassed');
    assert(rejected, 'invalid WebGPU pipeline was accepted');
    assert(failure.code === 'WEBGPU_VALIDATION_FAILED', 'lost pipeline validation cause: ' + failure);
    assert(failure.diagnostic.phase === 'compile.webgpu');
    assert(failure.diagnostic.message.includes('missing_entry'), 'lost WebGPU entrypoint detail');
    const snapshot = JSON.stringify(failure.diagnostic);
    assert(state.pipelines.size === count, 'invalid pipeline entered the cache');
    assert(y.uop.key === root, 'validation failure changed the pending root');
    assertClose(await y.toArrayAsync(), [10, 17.375, 24.75, 32.125]);
    assert(JSON.stringify(failure.diagnostic) === snapshot, 'subsequent dispatch overwrote failure');
    x.dispose(); y.dispose();
  }));

  await testIf(pg.device === 'webgpu', 'execution WebGPU batches dependent kernels and rejects invalid dispatch', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]));
    await x.realizeAsync();
    const state = rt._core.Module.__polygradWebGpuState, device = state.device;
    const create = device.createCommandEncoder, submit = device.queue.submit;
    let passes = 0, dispatches = 0, submits = 0, inject = false;
    device.createCommandEncoder = function(...args) {
      const encoder = create.apply(this, args), begin = encoder.beginComputePass;
      encoder.beginComputePass = function(...args) {
        passes++;
        const pass = begin.apply(this, args), dispatch = pass.dispatchWorkgroups;
        pass.dispatchWorkgroups = function(...args) {
          dispatches++;
          return dispatch.apply(this, inject && dispatches === 2 ? [0x7fffffff, 1, 1] : args);
        };
        return pass;
      };
      return encoder;
    };
    device.queue.submit = function(...args) { submits++; return submit.apply(this, args); };
    let a, y, b, z;
    try {
      a = x.mul(3.125).contiguous(); y = a.add(1.625);
      await y.realizeAsync();
      assert(dispatches === 2, 'probe did not execute both dependent kernels');
      assert(passes === 1 && submits === 1, `expected one pass/submission, got ${passes}/${submits}`);
      assertClose(await y.toArrayAsync(), [4.75, 7.875, 11, 14.125]);
      passes = dispatches = submits = 0; inject = true;
      b = x.mul(3.125).contiguous(); z = b.add(1.625);
      let failure;
      try { await z.realizeAsync(); } catch (error) { failure = error; }
      assert(dispatches === 2 && failure, 'invalid dispatch returned success');
      assert(failure.code === 'WEBGPU_VALIDATION_FAILED', 'dispatch lost validation cause');
      assert(failure.diagnostic.phase === 'execute.webgpu');
      assert(/workgroup|dispatch/i.test(failure.message), 'dispatch detail missing');
      inject = false;
      // These outputs have no in-place mutation: realization can restore the
      // producer roots and recompute. A retry must not return unwritten bytes.
      assertClose(await z.toArrayAsync(), [4.75, 7.875, 11, 14.125]);
      assertClose(await x.toArrayAsync(), [1, 2, 3, 4]);
    } finally {
      device.createCommandEncoder = create; device.queue.submit = submit;
      for (const tensor of [x, a, y, b, z]) if (tensor) tensor.dispose();
    }
  }));

  await testIf(pg.device === 'webgpu', 'execution WebGPU integer division fits baseline limit 8', async () => {
    const origRequestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu)
    let requestedLimit = null
    navigator.gpu.requestAdapter = async (...args) => {
      const adapter = await origRequestAdapter(...args)
      if (!adapter) return adapter
      const origRequestDevice = adapter.requestDevice.bind(adapter)
      return new Proxy(adapter, {
        get(target, prop) {
          if (prop === 'requestDevice') {
            return (desc = {}) => {
              const limits = { ...(desc.requiredLimits || {}), maxStorageBuffersPerShaderStage: 8 }
              requestedLimit = limits.maxStorageBuffersPerShaderStage
              return origRequestDevice({ ...desc, requiredLimits: limits })
            }
          }
          const val = target[prop]
          return typeof val === 'function' ? val.bind(target) : val
        }
      })
    }
    let rt = null
    try {
      const asyncUrl = '/dist/polygrad.async.mjs'
      const asyncPg = await import(asyncUrl)
      rt = await asyncPg.createAsync({ core: 'wasm', device: 'webgpu' })
      const probe = new rt.Tensor(new Int32Array([1, 2, 3, 4]))
      await probe.realizeAsync()
      probe.dispose()
    } finally {
      navigator.gpu.requestAdapter = origRequestAdapter
    }
    try {
      const dev = rt._core.Module.__polygradWebGpuState.device
      assert(requestedLimit === 8 && dev.limits.maxStorageBuffersPerShaderStage === 8,
        'expected WebGPU device capped at maxStorageBuffersPerShaderStage=8, got ' + dev.limits.maxStorageBuffersPerShaderStage)
      await checkReductionBindings(rt)
      const mk = vals => new rt.Tensor(new Int32Array(vals))
      const a0 = mk([10, 20, 30, 40]), a1 = mk([1, 2, 3, 4]), a2 = mk([2, 2, 2, 2])
      const a3 = mk([3, 3, 3, 3]), a4 = mk([4, 4, 4, 4]), a5 = mk([5, 5, 5, 5])
      const a6 = mk([5, 4, 3, 2]), z6 = mk([5, 0, 3, 2])
      await a0.realizeAsync(a1, a2, a3, a4, a5, a6, z6)
      // 7-input division: [25/5, 36/4, 47/3, 58/2] = [5, 9, 15, 29]
      const q1 = a0.add(a1).add(a2).add(a3).add(a4).add(a5).div(a6, 'trunc')
      assertClose(await q1.toArrayAsync(), [5, 9, 15, 29], 0)
      // Nested division + modulo across 7 inputs: [21/5, 21/4, 21/3, 21/2] = [4, 5, 7, 10]
      const q2 = a0.div(a1, 'trunc').add(a2.fmod(a3)).add(a4).add(a5).div(a6, 'trunc')
      assertClose(await q2.toArrayAsync(), [4, 5, 7, 10], 0)
      // Division buried at leaf + 5 more buffers: 10 + 2+3+4+5 + [5,4,3,2] = [29, 28, 27, 26]
      const q3 = a0.div(a1, 'trunc').add(a2).add(a3).add(a4).add(a5).add(a6)
      assertClose(await q3.toArrayAsync(), [29, 28, 27, 26], 0)
      // Safe constant divisor (2): [30/2, 40/2, 50/2, 60/2] = [15, 20, 25, 30]
      const q4 = a0.add(a1).add(a2).add(a3).add(a4).add(a5).add(a6).div(2, 'trunc')
      assertClose(await q4.toArrayAsync(), [15, 20, 25, 30], 0)
      // Float division across 7 inputs still executes cleanly at limit 8
      const f = vals => new rt.Tensor(new Float32Array(vals))
      const f0 = f([10, 20, 30, 40]), f1 = f([1, 2, 3, 4]), f2 = f([2, 2, 2, 2])
      const f3 = f([3, 3, 3, 3]), f4 = f([4, 4, 4, 4]), f5 = f([5, 5, 5, 5]), f6 = f([5, 4, 5, 2])
      await f0.realizeAsync(f1, f2, f3, f4, f5, f6)
      const q5 = f0.add(f1).add(f2).add(f3).add(f4).add(f5).div(f6)
      assertClose(await q5.toArrayAsync(), [5, 9, 9.4, 29], 1e-5)
      const zero = a0.add(a1).add(a2).add(a3).add(a4).add(a5).div(z6, 'trunc')
      assertClose(await zero.toArrayAsync(), [5, 0, 15, 29], 0)
      for (const t of [a0, a1, a2, a3, a4, a5, a6, z6, q1, q2, q3, q4, f0, f1, f2, f3, f4, f5, f6, q5, zero])
        t.dispose()
    } finally {
      if (rt) await rt.dispose()
    }
  })

  await testIf(pg.device === 'webgpu', 'execution WebGPU rejects invalid first bind group', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]));
    await x.realizeAsync();
    const device = rt._core.Module.__polygradWebGpuState.device;
    const create = device.createBindGroup;
    let attempts = 0, rejected = false, uncaptured = 0;
    const onError = event => { event.preventDefault(); uncaptured++; };
    device.addEventListener('uncapturederror', onError);
    device.createBindGroup = function(desc) {
      attempts++;
      return create.call(this, {...desc, entries: []});
    };
    const y = x.mul(6.125);
    try { await y.realizeAsync(); } catch (_) { rejected = true; }
    finally { device.createBindGroup = create; }
    await new Promise(resolve => setTimeout(resolve, 20));
    device.removeEventListener('uncapturederror', onError);
    assert(attempts > 0 && rejected, 'invalid first bind group returned success');
    assert(uncaptured === 0, 'first bind-group validation escaped the batch scope');
    assertClose(await y.toArrayAsync(), [6.125, 12.25, 18.375, 24.5]);
    assertClose(await x.toArrayAsync(), [1, 2, 3, 4]);
    x.dispose(); y.dispose();
  }));

  await testIf(pg.device === 'webgpu', 'execution WebGPU rejects workgroup limits before pipeline creation', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array(64).fill(1)).reshape(1, 64);
    const w = new rt.Tensor(new Float32Array(4096).fill(1)).reshape(64, 64);
    await x.realizeAsync(); await w.realizeAsync();
    const state = rt._core.Module.__polygradWebGpuState, device = state.device;
    assert(device.limits.maxComputeInvocationsPerWorkgroup === state.adapter.limits.maxComputeInvocationsPerWorkgroup,
      'adapter workgroup limit was not requested');
    const limits = device.limits, create = device.createComputePipeline;
    let attempts = 0, rejected = false;
    // Model a device with a smaller budget without changing compiler heuristics.
    Object.defineProperty(device, 'limits', {configurable: true, value: new Proxy(limits, {
      get(target, key) { return key === 'maxComputeInvocationsPerWorkgroup' ? 1 : Reflect.get(target, key, target); }
    })});
    device.createComputePipeline = function(...args) { attempts++; return create.apply(this, args); };
    const y = x.matmul(w);
    try { await y.realizeAsync(); } catch (_) { rejected = true; }
    finally { delete device.limits; device.createComputePipeline = create; }
    assert(rejected && attempts === 0, 'over-limit kernel reached pipeline creation');
    assertClose(await y.toArrayAsync(), new Array(64).fill(64));
    x.dispose(); w.dispose(); y.dispose();
  }));

  await testIf(pg.device === 'webgpu', 'execution WebGPU discards batch when a later pipeline fails', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]));
    await x.realizeAsync();
    const state = rt._core.Module.__polygradWebGpuState, device = state.device;
    const create = device.createComputePipeline, submit = device.queue.submit;
    let attempts = 0, submits = 0, rejected = false;
    device.createComputePipeline = function(desc) {
      attempts++;
      return create.call(this, attempts === 2 ? {...desc, compute: {...desc.compute, entryPoint: 'missing_entry'}} : desc);
    };
    device.queue.submit = function(...args) { submits++; return submit.apply(this, args); };
    const a = x.mul(4.125).contiguous(), y = a.sub(1.625);
    try { await y.realizeAsync(); } catch (_) { rejected = true; }
    finally { device.createComputePipeline = create; device.queue.submit = submit; }
    assert(attempts === 2 && rejected, 'later pipeline validation failure was not reported');
    assert(submits === 0, 'failed batch submitted its pending prefix');
    assertClose(await x.toArrayAsync(), [1, 2, 3, 4]);
    x.dispose(); a.dispose(); y.dispose();
  }));

  await test('execution BEAM policy reaches core and computes values', async () => {
    const before = pg.beam
    const beforeCache = pg.ignoreBeamCache
    const module = pg._core.Module
    const state = module && module.__polygradWebGpuState
    const device = state && state.device
    const createQuerySet = device && device.createQuerySet
    let timestamps = 0
    if (device && device.features.has('timestamp-query')) {
      device.createQuerySet = function (descriptor) {
        if (descriptor.type === 'timestamp') timestamps++
        return createQuerySet.call(this, descriptor)
      }
    }
    const x = new Tensor(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]))
    try {
      pg.ignoreBeamCache = 1
      for (const width of [1, 2, 0]) {
        pg.beam = width
        assert(pg.beam === width, 'BEAM core value disagrees')
        assertClose(await x.mul(2).add(width).toArray(),
          [2, 4, 6, 8, 10, 12, 14, 16].map(v => v + width))
      }
      let rejected = false
      try { pg.beam = 0.5 } catch (e) { rejected = /int32/.test(e.message) }
      assert(rejected, 'fractional BEAM width accepted')
      if (device && device.features.has('timestamp-query')) {
        assert(timestamps > 0, 'BEAM returned values without timing a WebGPU candidate')
      }
    } finally {
      if (device) device.createQuerySet = createQuerySet
      pg.beam = before
      pg.ignoreBeamCache = beforeCache
      x.dispose()
    }
  })

  await test('bounded tuning preserves inputs and requires timestamps on WebGPU', isolatedRuntime(async rt => {
    const saved = [rt.beam, rt.tune, rt.ignoreBeamCache]
    // The first realized input opens the device on a cold Wasm module.
    const values = Float32Array.from({length: 8192}, (_, i) => (i % 4) - 1)
    const x = await new rt.Tensor(values).realizeAsync()
    const device = rt.device === 'webgpu' && rt._core.Module.__polygradWebGpuState.device
    const createQuerySet = device && device.createQuerySet
    const features = device && device.features
    const timed = device && features.has('timestamp-query')
    let queries = 0
    try {
      rt.beam = 0
      rt.tune = 2
      rt.ignoreBeamCache = 1
      if (device) device.createQuerySet = function (descriptor) {
        if (descriptor.type === 'timestamp') queries++
        return createQuerySet.call(this, descriptor)
      }
      const check = async n => {
        const rows = values.length / n
        const y = x.reshape(rows, n).square().sum(1)
        assertClose(await y.toArrayAsync(), Array(rows).fill(1.5 * n))
        assertClose(await x.toArrayAsync(), Array.from(values))
        y.dispose()
      }
      await check(1024)
      if (device) {
        assert(queries === 0, 'timed a small WebGPU dispatch')
        const data = new Float32Array(2 * 1024 * 1024).fill(0.5)
        const big = await new rt.Tensor(data).realizeAsync()
        const sum = async n => {
          const rows = data.length / n
          const y = big.reshape(rows, n).square().sum(1)
          assertClose(await y.toArrayAsync(), Array(rows).fill(n / 4))
          y.dispose()
        }
        try {
          await sum(4096)
          assert(queries === 0, 'timed a short WebGPU row at the dispatch threshold')
          await sum(8192)
          assert((queries > 0) === timed, 'tuning ignored timestamp support')
          if (timed) {
            Object.defineProperty(device, 'features', {configurable: true, value: new Set(
              Array.from(features).filter(name => name !== 'timestamp-query'))})
            queries = 0
            try { await sum(16384) } finally { delete device.features }
            assert(queries === 0, 'tuning attempted to time a kernel without timestamps')
          }
        } finally { big.dispose() }
        // Padded lanes must not introduce a reciprocal of zero. Static
        // prediction also works when the adapter lacks timestamp queries.
        rt.tune = 'static'
        queries = 0
        const rows = 512, n = 4099
        const tail = await new rt.Tensor(new Float32Array(rows * n).fill(0.5)).realizeAsync()
        const y = tail.reshape(rows, n).reciprocal().sum(1)
        try {
          assertClose(await y.toArrayAsync(), Array(rows).fill(n * 2))
          assert(queries === 0, 'static tuning measured WebGPU timings')
        } finally { y.dispose(); tail.dispose() }
      }
    } finally {
      if (device) device.createQuerySet = createQuerySet
      x.dispose()
      ;[rt.beam, rt.tune, rt.ignoreBeamCache] = saved
    }
  }))

  await test('pinned transpose defaults and bounds', async () => {
    const x = Tensor.arange(24).reshape(2, 3, 4)
    for (const y of [x.T, x.transpose()]) {
      assertShape(y.shape, [3, 2, 4])
      assertClose(await y.toArray(), await x.permute(1, 0, 2).toArray())
    }
    assertShape(x.transpose(2).shape, [4, 3, 2])
    assertShape(x.transpose(-2, -1).shape, [2, 4, 3])
    const v = new Tensor([1, 2]), s = new Tensor(1)
    assertShape(v.transpose(0, 0).shape, [2])
    for (const fn of [() => v.T, () => s.transpose(), () => s.transpose(0, 0),
                      () => x.transpose(3), () => x.transpose(-4), () => x.transpose(1.5)]) {
      let error
      try { fn() } catch (e) { error = e }
      assert(error instanceof RangeError, 'invalid transpose axis should raise RangeError')
    }
  })

  await test('pinned dtype for constLike and einsum', async () => {
    const x = new Tensor([1.25, 2.25])
    const c = x.constLike(3, 'int32')
    assert(c.dtype === 'int32')
    assertClose(await c.toArray(), [3, 3])
    assertClose(await x.const_like(3n, 'int32').toArray(), [3, 3])
    assertClose(await x.constLike(0.25, 'float32').toArray(), [0.25, 0.25])
    const sum = Tensor.einsum('i->', x, {dtype:'int32'})
    assert(sum.dtype === 'int32')
    assertClose(await sum.toArray(), [3])
    if (supportsF64) {
      const v = new Tensor([4097], {dtype:'float32'})
      const y = Tensor.einsum('i,i->', [v, v], {dtype:'float64'})
      assert(y.dtype === 'float64')
      assertClose(await y.toArray(), [16785408], 0)
    }
  })

  await test('execution einsum scalar ellipsis trace and accumulation', async () => {
    const scalar = new Tensor(2, { dtype: 'float32' })
    assertClose(await Tensor.einsum('->', scalar).toArray(), [2])
    const a = Tensor.arange(12).cast('float32').reshape(2, 2, 3)
    const b = Tensor.ones([2, 3, 2])
    assertClose(await Tensor.einsum('...ij,...jk->...ik', a, b).toArray(), [3,3,12,12,21,21,30,30])
    const x = Tensor.arange(18).cast('float32').reshape(2, 3, 3)
    assertClose(await Tensor.einsum('...ii->...', x).toArray(), [12,39])
    const small = new Tensor(new Int8Array([100,100,100])).reshape(1,3)
    const sum = Tensor.einsum('ij->i', small)
    assert(sum.dtype === 'int32', `einsum accumulation dtype ${sum.dtype}`)
    assertClose(await sum.toArray(), [300])
  })

  console.log('-- Creation --')

  await test('default dtype policy reaches C and restores', async () => {
    const before = [pg.defaultFloat, pg.defaultInt]
    try {
      pg.defaultFloat = 'float16'; pg.defaultInt = 'int16'
      assert(new Tensor([1.25]).dtype === 'float16', 'floating list ignored default')
      assert(new Tensor([1]).dtype === 'int16', 'integer list ignored default')
      assert(new Tensor(new Float32Array([1.25])).dtype === 'float32')
      assert(Tensor.arange(3).dtype === 'int16')
      for (const x of [Tensor.ones(2), Tensor.empty(2), Tensor.rand(2), Tensor.randn(2),
        Tensor.eye(2), Tensor.linspace(0, 1, 3)]) assert(x.dtype === 'float16', `factory dtype ${x.dtype}`)
      const x = new Tensor([1], { dtype: 'int32' }).exp()
      assert(x.dtype === 'float16', `C transcendental dtype ${x.dtype}`)
      if (pg.canRun({dtype:'float16'})) assertClose(await x.toArray(), [Math.E], 0.01)
      const data = new Tensor([3, 1, 2], {dtype:'float32'})
      assertClose(await data.argmax().toArray(), [0])
      assertClose(await data.sort()[1].toArray(), [1, 2, 0])
      let error
      try { pg.defaultFloat = 'not_a_dtype' } catch (e) { error = e }
      assert(error && pg.defaultFloat === 'float16', 'failed dtype update changed policy')
    } finally { pg.defaultFloat = before[0]; pg.defaultInt = before[1] }
  })

  await test('dtype admission rejects floating shifts and overflowing arange', async () => {
    for (const fn of [() => new Tensor([1.5]).lshift(1), () => new Tensor([1.5]).rshift(1),
      () => Tensor.arange(129, {dtype:'int8'})]) {
      let error
      try { fn() } catch (e) { error = e }
      assert(error, 'invalid operation accepted')
    }
    assert(Tensor.arange(2**31, 2**31+3).dtype === 'int64')
  })

  await test('dtype admission random output casting and unknown options', async () => {
    let error
    try { Tensor.rand(2, {generator:'x'}) } catch (e) { error = e }
    assert(error instanceof TypeError, 'rand silently ignored an unknown option')
    for (const dtype of ['bool', 'int8', 'int32']) {
      Tensor.manual_seed(42)
      const expected = await Tensor.randn(3).cast(dtype).toArray()
      Tensor.manual_seed(42)
      const out = Tensor.randn(3, {dtype})
      assert(out.dtype === dtype)
      assertClose(await out.toArray(), expected)
    }
  })

  await test('indexing owner bound prefix reduction and flip', async () => {
    const n = pg.uop.variable('indexing_extent', 2, 8)
    const zero = pg.uop.constant(0)
    for (const size of [2, 4, 7]) {
      const source = new Tensor([1, 2, 3, 4, 5, 6, 7, 8], {dtype: 'float32'})
      const bound = n.bind(size)
      // JS Tensor.shrink admits static bounds; exercise symbolic indexing
      // through the existing C/UOp interface, without coercing UOps to numbers.
      const root = source.uopPhysical
      const raw = pg._core.ffi.poly_uop_shrink_symbolic(root.ctx, root.raw, [zero.raw], [bound.raw], 1)
      assert(raw, 'symbolic prefix construction failed')
      const view = pg.uop.wrap(raw)
      const prefix = new Tensor(view)
      const total = prefix.sum()
      const variance = prefix.var(null, false, 0)
      const flipped = prefix.flip(0)
      const first = flipped.shrink([[0, 1]]).sum()
      assertClose(await total.toArray(), [size * (size + 1) / 2], 0)
      assertClose(await variance.toArray(), [(size * size - 1) / 12], 1e-6)
      assertClose(await first.toArray(), [size], 0)
      for (const value of [first, flipped, variance, total, prefix, view, root, bound, source]) await value.dispose()
    }
    await zero.dispose(); await n.dispose()
  })

  await test('wide float integer constants preserve Python int values', async () => {
    for (const value of [2**63, -(2**64), 2**100, Number.MAX_VALUE]) {
      const actual = pg.uop.constant(value, 'weakint')
      const expected = pg.uop.constant(BigInt(value))
      try {
        assert(actual && expected, 'constant construction failed')
        assert(actual.toString() === expected.toString(), 'wide integer value changed')
      } finally {
        if (actual) await actual.dispose()
        if (expected) await expected.dispose()
      }
    }
  })

  await test('typed PARAM bounds preserve scalar values and ownership', async () => {
    const cases = [[.25, .75, 'float32'], [-Infinity, Infinity, 'float32'],
      [2n**63n, 2n**64n-1n, 'uint64'], [2n**130n, 2n**131n, 'weakint'],
      [0n, 10n**600n-1n, 'weakint']]
    for (const [lo, hi, dtype] of cases) {
      const value = pg.uop.variable('typed_bound', lo, hi, dtype, 1, true)
      assert(value, 'variable construction failed')
      const text = value.toString()
      for (const endpoint of [lo, hi]) {
        const expected = String(endpoint).replace('Infinity', 'inf')
        assert(text.includes(expected), `${expected} not preserved: ${text}`)
      }
      value.dispose()
    }
    const a = pg.uop.variable('key', 0, 1, 'float32', 1, true)
    const b = pg.uop.variable('key', 0n, 1n, 'float32', 1, true)
    assert(pg.uop.key(a) === pg.uop.key(b), 'equal numeric bounds must CSE')
    a.dispose(); b.dispose()
    assert(pg.uop.variable('bad', NaN, 1, 'float32', 1, true) === null)
  })

  await test('wide scalar bindings preserve BigInt and execute supported values', async () => {
    const variable = pg.uop.variable('wide_binding', -(1n << 63n), (1n << 63n)-1n, 'int64')
    for (const value of [-(1n << 63n), -(1n << 40n)-1n, (1n << 32n)+7n,
      (1n << 53n)+1n, (1n << 63n)-1n]) {
      const bound = variable.bind(value)
      assert(bound && bound.op === pg._core.ops.PARAM)
      const sources = bound.src
      assert(sources.length === 1 && sources[0].op === pg._core.ops.STACK)
      assert(bound.toString().includes(`val=${value}`), `lost binding value ${value}: ${bound}`)
      if (pg.device !== 'webgpu') {
        const input = new Tensor(bound)
        const output = input.contiguous()
        const data = await output.toArray()
        assert(data.length === 1 && BigInt(data[0]) === value, `binding execution changed ${value}`)
        output.dispose(); input.dispose()
      }
      for (const item of sources) item.dispose()
      bound.dispose()
    }
    for (const value of [-(1n << 63n)-1n, 1n << 63n, 1n << 100n, 9007199254740992, 1.25]) {
      let error
      try { variable.bind(value) } catch (e) { error = e }
      assert(error instanceof RangeError || error instanceof TypeError)
    }
    variable.dispose()
    // WGSL's runtime uniforms remain 32-bit. Exercise actual execution there
    // too; wide int64 execution has separate native/Wasm C coverage.
    const small = pg.uop.variable('binding_exec', -8, 8, 'int32')
    for (const value of [-3n, 7n]) {
      const bound = small.bind(value)
      const input = new Tensor(bound)
      const output = input.contiguous()
      assertClose(await output.toArray(), [Number(value)])
      output.dispose(); input.dispose(); bound.dispose()
    }
    small.dispose()
  })

  await test('dtype API queries match pinned metadata', async () => {
    const bytes = {bool:1, int8:1, uint8:1, int16:2, uint16:2, int32:4, uint32:4,
      int64:8, uint64:8, float16:2, bfloat16:2, float32:4, float64:8,
      fp8e4m3:1, fp8e5m2:1, fp8e4m3fnuz:1, fp8e5m2fnuz:1, weakint:null, weakfloat:null}
    for (const [dtype, size] of Object.entries(bytes)) {
      const tensor = new Tensor(0, {dtype})
      assert(tensor.isFloatingPoint() === /^(float|bfloat|fp8|weakfloat)/.test(dtype))
      assert(pg.uop.dtype(tensor.uopPhysical) === dtype)
      if (size === null) {
        let error
        try { tensor.elementSize() } catch (e) { error=e }
        assert(error && /elementSize requires a concrete dtype/.test(error.message))
      } else assert(tensor.elementSize() === size)
    }
  })

  await test('device metadata preserves deviceless and placed roots', async () => {
    const t = new Tensor(pg.uop.constant(2, 'float32'))
    assert(t.uop.device === null && t.device === null, 'constant has no storage device')
    const x = Tensor.empty([4])
    assert(typeof x.uop.device === 'string', 'BUFFER carries its exact device')
    assert(x.add(1).uop.device === x.uop.device, 'ALU inherits the physical source device')
    const moved = x.to('interp')
    assert(moved.uop.device === 'INTERP' && moved.device === 'INTERP')
  })

  await test('Runtime ownership: reject foreign operands, seeds and model bindings', async () => {
    const other = await createRuntime()
    const x = new Tensor([2, 3], {dtype:'float32'})
    const y = new other.Tensor([5, 7], {dtype:'float32'})
    try {
      for (const call of [
        () => Tensor.einsum('i,i->', x, y),
        () => Tensor.einsum('i,i->', y, y),
        () => Tensor.random_bits(x, y, 3),
        () => Tensor.random_bits(y, y, 3),
        () => x.square().gradient(x, {gradient:y}),
        () => x.square().sum().gradient(y),
        () => pg.Model.fromTensors({params:{x:y}, outputs:{y:y.mul(2)}})
      ]) {
        let failure
        try { await call() } catch (e) { failure = e }
        assert(failure && /Runtime|context|PolyCtx/.test(failure.message), 'foreign handle accepted')
      }
      assertClose(await Tensor.einsum('i,i->', x, new Tensor([5, 7], {dtype:'float32'})).toArrayAsync(), [31])
    } finally { await other.dispose() }
  })

  if (caps.core === 'wasm' && caps.device === 'webgpu') {
    await test('jit holds borrowed Tensor owners across async capture completion', isolatedRuntime(async rt => {
      const ffi = rt._core.ffi, end = ffi.poly_jit_end_capture_async
      const f = rt.jitAsync(x => x.add(2))
      let capture, calls = 0
      ffi.poly_jit_end_capture_async = async (jit, handles) => {
        if (++calls === 1) {
          assert(!rt._jitCapture && !handles.length, 'warmup borrowed capture handles')
          return end(jit, handles)
        }
        capture = rt._jitCapture
        await Promise.resolve()
        assert(capture && capture._captureOwners?.length === handles.length, 'owners missing during capture')
        assert(handles.every((h, i) => h === capture._captureOwners[i]._tensor), 'borrowed handles changed')
        return end(jit, handles)
      }
      try {
        for (const v of [3, 5, 7]) {
          const y = await f(new rt.Tensor([v], {dtype:'float32'}))
          assertClose(await y.toArrayAsync(), [v+2])
        }
        assert(calls === 2, 'expected warmup and capture exactly once')
        assert(capture && capture._captureOwners === null, 'owners leaked after capture')
      } finally {
        ffi.poly_jit_end_capture_async = end
        await f.dispose()
      }
    }))
  }

  await test('jit correctness validates paths and returns current aliases', async () => {
    const f = pg.jitAsync(a => [a.x, a.x.sub(a.y), a.x.reshape([1, 1])])
    try {
      for (const v of [10, 20, 30]) {
        const x = new Tensor([v], {dtype:'float32'}), y = new Tensor([1], {dtype:'float32'})
        const result = await f(v === 30 ? {y, x} : {x, y})
        assert(result[0] === x, 'returned a captured input instead of the current tensor')
        assertClose(await result[1].toArrayAsync(), [v-1])
        assertClose(await result[2].toArrayAsync(), [v])
      }
      let failure
      try { await f({y:Tensor.ones(1), z:Tensor.zeros(1)}) } catch (e) { failure = e }
      assert(failure && /mismatch/.test(failure.message), 'changed key set was replayed')
    } finally { await f.dispose() }
  })

  for (const prepare of [false, true]) await test(`jit rebinds contiguous subranges prepared=${prepare}`, async () => {
    // WebGPU materializes a four-byte offset, but can bind a 256-byte
    // offset directly. Only storage aliases preserve previous results.
    for (const offset of [1, 64]) {
      const f = pg.jitAsync(x => [x.contiguous(), x.mul(2)])
      const views = []
      try {
        for (let i = 1; i <= 4; i++) {
          const values = new Float32Array(offset + 3)
          values.set([i, i+1], offset)
          const x = new Tensor(values, {dtype:'float32'})
          await x.realize()
          let input = x.shrink([[offset, offset+2]])
          if (prepare) {
            input = input.contiguous()
            await input.realize()
          }
          const [view, doubled] = await f(input)
          assertClose(await doubled.toArrayAsync(), [2*i, 2*i+2])
          assertClose(await view.toArrayAsync(), [i, i+1])
          views.push(view)
        }
        const copied = !prepare && offset === 1 && views[0].device.toLowerCase() === 'webgpu'
        for (const [i, view] of views.entries()) {
          const first = copied && i > 0 ? 4 : i+1
          assertClose(await view.toArrayAsync(), [first, first+1])
        }
      } finally { await f.dispose() }
    }
  })

  await test('jit releases alias results independently of their inputs', async () => {
    const f = pg.jitAsync(x => [
      x._makeResultFromCore(x._rt._core.ffi.poly_tensor_retain(x._tensor)),
      x.reshape([1, 2]), x.add(1)
    ])
    try {
      for (const n of [10, 20, 30, 40]) {
        const x = new Tensor([n, n+1], {dtype:'float32'})
        const [owner, view, computed] = await f(x)
        const key = x._rt._core.ffi.poly_uop_key
        assert(owner !== x && key(owner._tensor) === key(x._tensor), 'extension result lost ownership')
        assertClose(await view.toArrayAsync(), [n, n+1])
        assertClose(await computed.toArrayAsync(), [n+1, n+2])
        await view.dispose()
        if (n === 20) {
          const [again, otherView, current] = await f(x)
          assert(current === computed, 'computed JIT outputs should still be reused')
          await otherView.dispose()
          await again.dispose()
          assertClose(await owner.toArrayAsync(), [20, 21])
        }
        await owner.dispose()
        assertClose(await x.toArrayAsync(), [n, n+1])
      }
    } finally { await f.dispose() }
  })

  await test('Runtime ownership: reject foreign realization before FFI', async () => {
    const other = await createRuntime()
    const x = new Tensor([1, 2], { dtype: 'float32' })
    const y = new other.Tensor([3, 4], { dtype: 'float32' })
    try {
      let failure
      try { await x.realizeAsync(y) } catch (e) { failure = e }
      assert(failure && /another Runtime/.test(failure.message), 'foreign Tensor reached realization')
      assertClose(await x.toArrayAsync(), [1, 2])
      assertClose(await y.toArrayAsync(), [3, 4])
    } finally {
      await x.dispose()
      await y.dispose()
      await other.dispose()
    }
  })

  await testIf(pg.device !== 'webgpu', 'Runtime ownership: realized typed storage views', async () => {
    // WebGPU sub-buffer offsets remain an explicitly unsupported capability.
    const source = new Tensor(Array.from({ length: 100 }, (_, i) => i), { dtype: 'uint8' })
    await source.realizeAsync()
    const views = [26, 65].map(n => source.shrink([[n, n + 4]]).bitcast('uint16'))
    try {
      await views[0].realizeAsync(views[1])
      assertClose(await views[0].toArrayAsync(), [6938, 7452], 0)
      assertClose(await views[1].toArrayAsync(), [16961, 17475], 0)
    } finally {
      for (const view of views) await view.dispose()
      await source.dispose()
    }
  })

  await test('device metadata admits deviceless assign and indexing', async () => {
    const value = new Tensor(pg.uop.constant(1.25, 'float32'), { device: 'interp' })
    const target = Tensor.empty([4])
    assert(value.device === null)
    target.assign(value)
    assertClose(await target.toArrayAsync(), [1.25, 1.25, 1.25, 1.25])
    const index = new Tensor([1, 0], { dtype: 'int32' })
    const source = Tensor.arange(2, { device: 'interp' })
    assert(source.device === null)
    assertClose(await source.add(index).toArrayAsync(), [1, 1])
    assertClose(await source.gather(0, index).toArrayAsync(), [1, 0])
    assertClose(await source.getitem(index).toArrayAsync(), [1, 0])
    assertClose(await Tensor.zeros([2]).scatter(0, index, source.cast('float32')).toArrayAsync(), [1, 0])
  })

  await test('UOp accessors preserve live wrapper identity', async () => {
    const source = pg.uop.constant(2, 'float32')
    const t = new Tensor(source)
    const root = t.uop
    assert(root === source, 'constructor must preserve its supplied live UOp')
    assert(t.uop === root, 'unchanged root must reuse its live wrapper')
    await t.realizeAsync()
    assert(t.uop === root && t.uopPhysical === root)
  })

  await test('UOp accessors refresh disposed and replaced roots', async () => {
    const t = Tensor.empty([4], { logical: 'always' })
    const root = t.uop
    await root.dispose()
    const replacement = t.uop
    assert(replacement !== root && replacement.raw)
    t.copyFrom(new Float32Array([1, 1, 1, 1]))
    const result = t.add(1).contiguous()
    result.preserveLogical()
    const before = result.uop
    const logical = result.uopLogical
    await result.realizeAsync()
    const after = result.uop
    assert(after !== before && after.key !== before.key)
    assert(result.uop === after && result.uopLogical === logical)
    assert(before.raw, 'caller still owns the old graph')
  })

  function assertLiteral(root, dtype) {
    assert(pg.uop.dtype(root) === dtype)
    if (!['bool', 'weakint', 'weakfloat'].includes(dtype)) {
      assert(root.op === pg._core.ops.CAST && root.src.length === 1)
      root = root.src[0]
      assert(pg.uop.dtype(root) === (dtype.includes('float') ? 'weakfloat' : 'weakint'))
    }
    assert(root.op === pg._core.ops.CONST && root.src.length === 0)
  }

  await test('dtype API bound UOp constants retain their owner and type', async () => {
    for (const [value, dtype, expected = Number(value)] of [
      [true, 'bool'], [1, 'int32'], [1.75, 'float32'], [257, 'int8', 1], [-3.9, 'uint8', 253],
      [Infinity, 'int32', 2147483647], [NaN, 'int32', 0]
    ]) {
      const uop = pg.uop.constant(value, dtype)
      assert(uop.ctx === pg._core.ctx)
      assertLiteral(uop, dtype)
      const tensor = new Tensor(uop)
      assert(tensor.dtype === dtype)
      assertClose(await tensor.toArrayAsync(), [expected], 0)
    }
  })

  await test('constructor parity null is scalar zero', async () => {
    for (const dtype of [undefined, 'float32', 'int32', 'bool']) {
      const tensor = new Tensor(null, { dtype })
      assertShape(tensor.shape, [])
      assertLiteral(tensor.uopPhysical, dtype || 'weakfloat')
      if (!dtype) assert(tensor.dtype === 'weakfloat')
      assertClose(await tensor.toArrayAsync(), [0])
    }
  })

  for (const dtype of ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64']) {
    await test(`constructor parity integer storage ${dtype}`, async () => {
      const bits = Number(dtype.match(/\d+/)[0])
      const values = [-(1n << 100n) - 3n, -3.5, -1, 0, 129, 256, (1n << 100n) + 5n]
      const narrow = dtype.startsWith('uint') ? BigInt.asUintN : BigInt.asIntN
      const expected = values.map(v => narrow(bits, typeof v === 'bigint' ? v : BigInt(Math.trunc(v))))
      const tensor = new Tensor(values, { dtype })
      assertShape(tensor.shape, [7])
      const root = tensor.uopPhysical
      assert(root.op === pg._core.ops.COPY && root.src.length === 1)
      assert(root.src[0].op === pg._core.ops.BUFFER && root.src[0].src.length === 1)
      assert(tensor.dtype === dtype)
      const got = Array.from(await tensor.toArrayAsync())
      assert(got.length === expected.length)
      assert(got.every((v,i) => BigInt(v) === expected[i]), `wrong ${dtype} storage values`)
    })
  }

  await test('constructor parity rejects weak storage and ragged shapes before import', async () => {
    for (const dtype of ['weakint', 'weakfloat']) {
      for (const values of [[1], new Float32Array([1])]) {
        let error
        try { new Tensor(values, { dtype }) } catch (e) { error = e }
        assert(error && /cannot create storage for weak dtype/.test(error.message))
      }
    }
    for (const data of [[[1], []], [[], [[]]], [[1, 2], [3], [4, 5, 6]]]) {
      let error
      try { new Tensor(data, { dtype: 'int32' }) } catch (e) { error = e }
      assert(error && /inhomogeneous shape/.test(error.message))
    }
  })

  await test('constructor parity integer lists reject nonfinite values', async () => {
    for (const dtype of ['int32', 'uint32', 'int64', 'uint64']) {
      for (const value of [NaN, Infinity, -Infinity]) {
        let error
        try { new Tensor([value], { dtype }) } catch (e) { error = e }
        assert(error instanceof RangeError, `${dtype} admitted ${value}`)
      }
    }
  })

  await test('logical policy scope and tensor override', async () => {
    const current = new Tensor([0]).add(1)
    assert(current.logicalPolicy === 'until_realize')
    await current.realizeAsync()
    assert(current.logicalState === 'retired')

    const scoped = pg.withLogical('never', () => new Tensor([1, 2]))
    assert(scoped.logicalPolicy === 'never')
    assert(scoped.logicalState === 'never_constructed')
    assert(scoped.uopLogical === null)

    const retained = pg.withLogical('always', () => new Tensor([3, 4]).add(1))
    await retained.realizeAsync()
    assert(retained.logicalPolicy === 'always')
    assert(retained.logicalState === 'available')

    const dropped = new Tensor([5, 6], { logical: false })
    assert(dropped.logicalPolicy === 'never')
    assert(dropped.uopLogical === null)
    assert(dropped.setLogicalPolicy('always') === false)
    const descendant = dropped.add(1)
    assert(descendant.logicalPolicy === 'never')
    assert(descendant.logicalState === 'never_constructed')
    assertClose(await descendant.toArray(), [6, 7])
    const cloned = dropped.clone()
    assert(cloned.logicalPolicy === 'never')
    assert(cloned.logicalState === 'never_constructed')
    assert(cloned.uopLogical === null)
    assertClose(await cloned.toArray(), [5, 6])
    const gradSource = new Tensor([2], { dtype: 'float32', logical: false })
    gradSource.mul(gradSource).sum().backward()
    assert(gradSource.grad.logicalPolicy === 'never')
    assert(gradSource.grad.logicalState === 'never_constructed')
    assert(gradSource.grad.uopLogical === null)
    assertClose(await gradSource.grad.toArray(), [4])
  })

  for (const logical of ['never', 'always', 'until_realize']) {
    for (const realized of [false, true]) {
      await test(`copyFrom host input ${logical} realized=${realized}`, async () => {
        const x = new Tensor(new Float32Array([1, 2, 3]), { logical })
        const retained = x.uopLogical
        if (realized) await x.realizeAsync()
        const before = x.uopPhysical.key
        if (pg.device === 'webgpu' && !realized) {
          let error
          try { x.copyFrom([4, 5, 6]) } catch (e) { error = e }
          assert(error && String(error.message).includes('copyFromAsync'))
          assert(x.uopPhysical.key === before)
          await x.copyFromAsync([4, 5, 6])
        } else {
          x.copyFrom([4, 5, 6])
        }
        const current = x.uopPhysical
        assert(current.op === pg._core.ops.BUFFER && current.src.length === 1 &&
          current.src[0].op === pg._core.ops.CONST)
        if (realized) assert(current.key === before)
        if (logical === 'never') assert(x.uopLogical === null)
        else if (logical === 'always') assert(x.uopLogical.key === retained.key)
        else assert(x.logicalState === 'retired')
        x.copyFrom([7, 8, 9])
        assert(x.uopPhysical.key === current.key)
        assertClose(await x.toArrayAsync(), [7, 8, 9])
      })
    }
  }

  await test('copyFrom validates before materialization and orders pending assign', async () => {
    const x = new Tensor(new Float32Array([1, 2, 3]), { logical: 'always' })
    const before = x.uopPhysical.key
    for (const bad of [new Float32Array([9]), new Int32Array([9, 9, 9])]) {
      let error
      try { x.copyFrom(bad) } catch (e) { error = e }
      assert(error && /size mismatch|dtype mismatch/.test(error.message))
      assert(x.uopPhysical.key === before)
    }
    assertClose(await x.toArrayAsync(), [1, 2, 3])
    x.assign(new Tensor([10, 20, 30], { dtype: 'float32' }))
    if (pg.device === 'webgpu') await x.copyFromAsync([4, 5, 6])
    else x.copyFrom([4, 5, 6])
    assertClose(await x.toArrayAsync(), [4, 5, 6])
  })

  await test('copyFromAsync snapshots caller bytes before materialization', async () => {
    const x = new Tensor(new Float32Array([1, 2, 3]))
    const values = new Float32Array([4, 5, 6])
    const pending = x.copyFromAsync(values)
    values.fill(99)
    assert(await pending === x)
    assertClose(await x.toArrayAsync(), [4, 5, 6])
    const current = x.uopPhysical.key
    let error
    try { await x.copyFromAsync([0]) } catch (e) { error = e }
    assert(error && String(error.message).includes('size mismatch'))
    assert(x.uopPhysical.key === current)
    assertClose(await x.toArrayAsync(), [4, 5, 6])
  })

  await test('from vector', async () => {
    const t = new Tensor([1, 2, 3])
    assertShape(t.shape, [3])
    assert(t.dtype === 'int32', `expected int32, got ${t.dtype}`)
    assertClose(await t.toArray(), [1, 2, 3])
  })

  await test('arithmetic temporaries retire before return', isolatedRuntime(async pg => {
    const a = new pg.Tensor(new Float32Array([1, 2, 3]))
    await a.realizeAsync()
    const baseline = pg.stats().coreStats.tensorRecords
    try {
      for (let i = 0; i < 20; i++) {
        const b = a.mul(2), c = b.add(1), d = c.relu(), e = d.sum()
        try { assertClose(await e.toArrayAsync(), [15]) }
        finally {
          await e.dispose(); await d.dispose(); await c.dispose(); await b.dispose()
        }
        assert(pg.stats().coreStats.tensorRecords === baseline,
          `arithmetic retained hidden owners: ${baseline} -> ${pg.stats().coreStats.tensorRecords}`)
      }
    } finally { await a.dispose() }
  }))

  await test('scalar operands and comparisons preserve caller owners', isolatedRuntime(async pg => {
    const x = new pg.Tensor(new Float32Array([1, 2, 3]))
    const rhs = new pg.Tensor(new Float32Array([2]))
    await x.realizeAsync(); await rhs.realizeAsync()
    const baseline = pg.stats().coreStats.tensorRecords
    try {
      for (const [name, operation, values] of [
        ['div', () => x.div(2), [.5, 1, 1.5]],
        ['mod', () => x.mod(2), [1, 0, 1]],
        ['fmod', () => x.fmod(2), [1, 0, 1]],
        ['eq', () => x.eq(2), [0, 1, 0]],
        ['le', () => x.le(2), [1, 1, 0]],
        ['ge', () => x.ge(2), [0, 1, 1]],
        ['minimum', () => x.minimum(rhs), [1, 2, 2]],
        ['clamp', () => x.clamp(1.5, 2.5), [1.5, 2, 2.5]],
        ['clamp lower', () => x.clamp(2), [2, 2, 3]],
        ['celu', () => x.celu(), [1, 2, 3]],
        ['selu', () => x.selu(1, 2), [2, 4, 6]],
        ['isclose', () => x.isclose(2), [0, 1, 0]],
        ['copysign', () => x.copysign(-1), [-1, -2, -3]],
        ['lerp', () => x.lerp(rhs, .5), [1.5, 2, 2.5]],
        ['logaddexp', () => x.logaddexp(2), [1, 2, 3].map(v => Math.log(Math.exp(v) + Math.exp(2)))],
        ['logits loss', () => x.binaryCrossEntropyLogits(1, {reduction: 'none'}), [1, 2, 3].map(v => Math.log1p(Math.exp(-v)))],
      ]) {
        const result = operation()
        try { assertClose(await result.toArrayAsync(), values) }
        finally { await result.dispose() }
        assert(pg.stats().coreStats.tensorRecords === baseline, `${name} retained temporary owners`)
      }
      let error
      try { x.where(1, {}) } catch (e) { error = e }
      assert(error instanceof TypeError, 'invalid second operand must fail')
      assert(pg.stats().coreStats.tensorRecords === baseline, 'failed conversion retained first scalar')
      for (const operation of [() => x.conv2d(1, 0), () => x.convTranspose2d(1, 0)]) {
        error = null
        try { operation() } catch (e) { error = e }
        assert(error, 'scalar convolution weights must fail')
        assert(pg.stats().coreStats.tensorRecords === baseline, 'failed convolution retained operands')
      }
      assertClose(await rhs.toArrayAsync(), [2])
      const y = x.relu()
      const loss = y.sum()
      try {
        await loss.backward()
        assertClose(await x.grad.toArrayAsync(), [1, 1, 1])
      } finally { await loss.dispose(); await y.dispose() }
    } finally { await rhs.dispose(); await x.dispose() }
  }))

  for (const mode of ['single', 'batch', 'singleAsync', 'batchAsync']) {
    await testIf(pg.device !== 'webgpu' || mode.endsWith('Async'),
      `readback temporaries retire before return ${mode}`, isolatedRuntime(async pg => {
      const halfSource = new pg.Tensor(new Float32Array([3, 4]))
      // Native/Wasm cover the host-conversion cast. WebGPU devices need not
      // support shader-f16; still exercise owned contiguous/readback buffers.
      const inputs = [new pg.Tensor(new Float32Array([1, 2])),
        halfSource.cast(pg.device === 'webgpu' ? 'int32' : 'float16')]
      const read = async () => mode === 'single' ? inputs.map(t => t.toArray())
        : mode === 'batch' ? pg.Tensor.toTypedArrays(inputs)
        : mode === 'singleAsync' ? [await inputs[0].toArrayAsync(), await inputs[1].toArrayAsync()]
        : pg.Tensor.toTypedArraysAsync(inputs)
      // Finish constructor/realization-owned C temporaries before measuring
      // only the additional wrappers produced by readback.
      await halfSource.realizeAsync()
      for (const t of inputs) await t.realizeAsync()
      pg.collect()
      const baseline = pg.stats().coreStats.tensorRecords
      const checkOwners = () => assert(pg.stats().coreStats.tensorRecords === baseline,
        `readback retained temporary owners: ${baseline} -> ${pg.stats().coreStats.tensorRecords}`)
      const proto = pg.Tensor.prototype
      const method = mode.endsWith('Async') ? '_readBufferBytesAsync' : '_readBufferBytes'
      const original = proto[method]
      let outputs
      try {
        for (let i = 0; i < 3; i++) {
          outputs = await read()
          assertClose(outputs[0], [1, 2]); assertClose(outputs[1], [3, 4])
          checkOwners()
        }
        proto[method] = () => { throw new Error('injected readback failure') }
        let error
        try { await read() } catch (e) { error = e }
        assert(error && /injected readback failure/.test(error.message))
        checkOwners()
        proto[method] = original
        // A later preparation failure must also retire earlier batch owners.
        if (mode.startsWith('batch')) {
          const prepare = inputs[1]._prepareReadback
          inputs[1]._prepareReadback = () => { throw new Error('injected preparation failure') }
          try {
            error = null
            try { await read() } catch (e) { error = e }
            assert(error && /injected preparation failure/.test(error.message))
            checkOwners()
          } finally { inputs[1]._prepareReadback = prepare }
        }
      } finally {
        proto[method] = original
        for (const t of inputs) await t.dispose()
        await halfSource.dispose()
      }
      pg.collect()
      assertClose(outputs[0], [1, 2]); assertClose(outputs[1], [3, 4])
    }))
  }

  await testIf(pg.device !== 'webgpu', 'sync readback borrows realized tensors and copies their bytes', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]))
    const y = x.add(1).realize()
    const view = y.reshape(2, 2)
    const proto = rt.Tensor.prototype, read = proto._readBufferBytes
    const readers = []
    proto._readBufferBytes = function () {
      readers.push(this)
      return read.call(this)
    }
    let first, batch
    try {
      first = y.toArray()
      batch = rt.Tensor.toTypedArrays(y, view)
      assert(readers.length === 3 && readers[0] === y && readers[1] === y && readers[2] === view,
        'sync readback created an unnecessary Tensor wrapper')
      first[0] = 99
      batch[0][1] = 77
      assertClose(y.toArray(), [2, 3, 4, 5])
    } finally {
      proto._readBufferBytes = read
      view.dispose(); y.dispose(); x.dispose()
    }
    assertClose(batch[0], [2, 77, 4, 5])
    assertClose(batch[1], [2, 3, 4, 5])
  }))

  await test('readback copy has no retained host shadow', isolatedRuntime(async pg => {
    const value = pg.Tensor.arange(4).cast('float32').add(1).contiguous()
    await value.realize()
    const before = pg.stats().coreStats.bufferOwnedSourceBytes
    for (let i = 0; i < 3; i++) {
      const output = await value.toArrayAsync()
      assertClose(output, [1, 2, 3, 4])
      output[0] = 99
      assert(pg.stats().coreStats.bufferOwnedSourceBytes === before,
        'readback attached a persistent host mirror')
    }
    const output = await value.toArrayAsync()
    await value.dispose()
    pg.collect()
    await pg.dispose()
    assertClose(output, [1, 2, 3, 4])
  }))

  for (const clear of ['clearScheduleCache', 'clearCaches']) {
    await test(`schedule cache clear preserves live Model and JIT (${clear})`, isolatedRuntime(async rt => {
      const gpu = rt.device === 'webgpu' && rt._core.Module.__polygradWebGpuState
      const countRefs = () => gpu ? [...gpu.pipelines.values()].reduce((n, r) => n + r.refs, 0) : 0
      const basePipelines = gpu ? gpu.pipelines.size : 0
      const baseRefs = countRefs()
      const x = rt.Tensor.empty([3], {dtype: 'float32'})
      const model = await rt.Model.fromTensors({inputs: {x}, outputs: {prediction: x.add(2.375)}})
      const data = new Float32Array([1, 2, 3])
      const f = rt.jit(a => a.add(1.625).realize())
      try {
        assertClose((await model.forward({x: data})).prediction, [3.375, 4.375, 5.375])
        await x.copyFromAsync(data)
        for (let i = 0; i < 3; i++) assertClose(await (await f(x)).toArrayAsync(), [2.625, 3.625, 4.625])
        const schedules = f.scheduleCount
        for (let i = 0; i < 3; i++) {
          const compiled = gpu && gpu.pipelineKeyToId.size
          const compiledRefs = countRefs()
          if (gpu) {
            assert(compiled > basePipelines && gpu.pipelines.size === compiled, 'missing WebGPU pipelines')
            assert(compiledRefs > baseRefs, 'missing WebGPU pipeline refs')
          }
          rt[clear]()
          if (gpu) {
            const expected = clear === 'clearCaches' ? basePipelines : compiled
            const expectedRefs = clear === 'clearCaches' ? baseRefs : compiledRefs
            assert(gpu.pipelines.size === expected && gpu.pipelineKeyToId.size === expected,
              `${clear} left ${gpu.pipelines.size} WebGPU pipelines and ${gpu.pipelineKeyToId.size} keys, expected ${expected}`)
            assert(countRefs() === expectedRefs,
              `${clear} left ${countRefs()} WebGPU pipeline refs, expected ${expectedRefs}`)
          }
          rt.collect()
          if (clear === 'clearCaches') {
            const stats = rt.stats().coreStats
            assert(stats.runtimeCacheEntries === 0 && stats.toProgramCacheEntries === 0, 'compiled cache retained')
          }
          assertClose(await (await f(x)).toArrayAsync(), [2.625, 3.625, 4.625])
          assert(f.scheduleCount === schedules, 'cache clear must not recapture live JIT')
          assertClose((await model.forward({x: data})).prediction, [3.375, 4.375, 5.375])
        }
      } finally { f.dispose(); await model.dispose() }
      await rt.dispose()
      if (gpu) {
        assert(gpu.pipelines.size === basePipelines && gpu.pipelineKeyToId.size === basePipelines &&
          countRefs() === baseRefs, 'disposed runtime leaked WebGPU pipelines')
      }
      let rejected = false
      try { rt[clear]() } catch (e) { rejected = /disposed/.test(e.message) }
      assert(rejected, 'disposed runtime accepted cache clear')
    }))

    await test(`schedule cache clear rejects active async readback (${clear})`, isolatedRuntime(async rt => {
      const x = await rt.Tensor.arange(4, {dtype: 'float32'}).realize()
      const pending = x.toArrayAsync()
      let error
      try { rt[clear]() } catch (e) { error = e }
      assertClose(await pending, [0, 1, 2, 3])
      if (rt.caps.core === 'wasm' && rt.caps.device === 'webgpu') {
        assert(error && /active async work/.test(error.message), 'suspended WebGPU accepted cache clear')
      } else {
        assert(!error, 'synchronous backend rejected idle cache clear')
      }
      rt[clear]()
      rt.collect()
      assertClose(await x.toArrayAsync(), [0, 1, 2, 3])
    }))
  }

  await test('Tensor dispose retires its exact core owner', isolatedRuntime(async pg => {
    const Tensor = pg.Tensor
    const before = pg.stats().coreStats.tensorRecords
    const t = Tensor.empty([8], { dtype: 'float32' })
    assert(pg.stats().coreStats.tensorRecords === before + 1,
      'Tensor construction should add one core owner')
    await t.dispose()
    assert(pg.stats().coreStats.tensorRecords === before,
      `Tensor dispose should retire its exact core owner: before=${before}, after=${pg.stats().coreStats.tensorRecords}`)
    await t.dispose()
  }))

  await test('raw UOp owns residency after Tensor dispose', isolatedRuntime(async pg => {
    const Tensor = pg.Tensor
    const before = pg.stats().coreStats
    const t = Tensor.empty([1024], { dtype: 'float32' })
    t.copyFrom(new Float32Array(1024))
    const uop = t.uop
    await t.dispose()
    let stats = pg.stats().coreStats
    assert(stats.tensorRecords === before.tensorRecords,
      'raw UOp ownership should not retain the Tensor record')
    assert(stats.memUsed === before.memUsed + 4096,
      `raw physical UOp should retain its storage: before=${before.memUsed}, after=${stats.memUsed}`)
    await uop.dispose()
    pg.collect()
    stats = pg.stats().coreStats
    assert(stats.memUsed === before.memUsed,
      'raw UOp dispose should retire its storage')
  }))

  await test('downstream core graph owns disposed input residency', isolatedRuntime(async pg => {
    const Tensor = pg.Tensor
    const before = pg.stats().coreStats
    const input = Tensor.empty([1024], { dtype: 'float32' })
    input.copyFrom(new Float32Array(1024))
    const one = new Tensor(1, { dtype: 'float32' })
    const out = input.add(one)
    await input.dispose()
    await one.dispose()
    let stats = pg.stats().coreStats
    assert(stats.memUsed === before.memUsed + 4096,
      'downstream physical UOp graph should retain input storage')
    await out.realize()
    stats = pg.stats().coreStats
    assert(stats.memUsed === before.memUsed + 4096,
      'realized output should replace obsolete input storage')
    await out.dispose()
    pg.collect()
    stats = pg.stats().coreStats
    assert(stats.memUsed === before.memUsed,
      'last downstream owner should retire output storage')
  }))

  await test('array and TypedArray dtype inference matches tinygrad', async () => {
    assert(new Tensor([[1, 2], [3, 4]]).dtype === 'int32', 'nested integers should infer int32')
    assert(new Tensor([true, false]).dtype === 'bool', 'booleans should infer bool')
    assert(new Tensor([1, 2.5]).dtype === 'float32', 'mixed numeric values should infer float32')
    assert(new Tensor([]).dtype === 'float32', 'empty arrays should infer float32')
    assert(new Tensor(new Int16Array([1, 2])).dtype === 'int16', 'Int16Array should preserve int16')
    assert(new Tensor(new Uint32Array([1, 2])).dtype === 'uint32', 'Uint32Array should preserve uint32')
  })

  await test('bfloat16 host values stage through float32', async () => {
    const t = new Tensor([1.0, 2.0, 3.0, 4.0], { dtype: 'bfloat16' })
    const y = await t.add(t).realize()
    assert(y.dtype === 'bfloat16', `expected bfloat16, got ${y.dtype}`)
    assertClose(await y.toArray(), [2.0, 4.0, 6.0, 8.0])
  })

  await test('explicit bfloat16 overrides Float64Array source dtype', async () => {
    const t = new Tensor(new Float64Array([1.0, 2.0]), { dtype: 'bfloat16' })
    assert(t.dtype === 'bfloat16', `expected bfloat16, got ${t.dtype}`)
    assertShape(t.shape, [2])
    assertClose(await t.toArray(), [1.0, 2.0])
  })

  await test('fp8 host values match current tinygrad', async () => {
    const values = [-Infinity, -1.5, -0, 0, 0.1, 1, 1.5, 448, Infinity, NaN]
    const cases = {
      fp8e4m3: [NaN, -1.5, -0, 0, 0.1015625, 1, 1.5, 448, NaN, NaN],
      fp8e5m2: [-Infinity, -1.5, -0, 0, 0.09375, 1, 1.5, 448, Infinity, NaN],
      fp8e4m3fnuz: [NaN, -1.5, 0, 0, 0.1015625, 1, 1.5, 240, NaN, NaN],
      fp8e5m2fnuz: [NaN, -1.5, 0, 0, 0.09375, 1, 1.5, 448, NaN, NaN]
    }
    for (const [dtype, expected] of Object.entries(cases)) {
      const tensor = new Tensor(values, { dtype })
      assert(tensor.dtype === dtype, `${dtype}: got ${tensor.dtype}`)
      assert(countGraphOp(tensor.uop, pg._core.ops.COPY) === 1, `${dtype}: missing creation COPY`)
      const actual = await tensor.cast('float32').toArray()
      assert(actual.length === expected.length, `${dtype}: length mismatch`)
      for (let i = 0; i < actual.length; i++) {
        if (Number.isNaN(expected[i])) assert(Number.isNaN(actual[i]), `${dtype}[${i}] expected NaN`)
        else assert(Object.is(actual[i], expected[i]), `${dtype}[${i}] ${actual[i]} != ${expected[i]}`)
      }
    }
  })

  await testIf(supportsF16, 'numeric float16 host values preserve pinned bits and direct topology', async () => {
    const values = [1.5, -2.25, 0.5, NaN, Infinity, -Infinity, 65504]
    const inputs = [
      ['array', values, [7]],
      ['nested', [[1.5, -2.25], [0.5, 65504]], [2, 2]],
      ['float64array', new Float64Array(values), [7]],
      ['uint16array-numeric', new Uint16Array([1, 2, 3]), [3]]
    ]
    for (const [name, input, shape] of inputs) {
      const direct = new Tensor(input, { dtype: 'float16' })
      const control = new Tensor(input, { dtype: 'float32' }).cast('float16')
      assertShape(direct.shape, shape)
      assert(countGraphOp(direct.uop, pg._core.ops.CAST) === 0, `${name} direct graph gained CAST`)
      assert(countGraphOp(control.uop, pg._core.ops.CAST) === 1, `${name} control graph lost CAST`)
      const actual = await direct.toArray()
      const expected = await control.toArray()
      assert(actual.length === expected.length, `${name} length mismatch`)
      for (let i = 0; i < actual.length; i++) {
        if (Number.isNaN(expected[i])) assert(Number.isNaN(actual[i]), `${name}[${i}] expected NaN`)
        else assert(Object.is(actual[i], expected[i]) || actual[i] === expected[i],
          `${name}[${i}] ${actual[i]} != ${expected[i]}`)
      }
    }
    const directSubnormal = new Tensor([2 ** -24], { dtype: 'float16' })
    const controlSubnormal = new Tensor([2 ** -24], { dtype: 'float32' }).cast('float16')
    assert((await directSubnormal.item()) === 2 ** -24, 'float16 lost minimum subnormal in storage')
    assert((await controlSubnormal.item()) === 2 ** -24, 'float16 lost minimum subnormal under fusion')
    const scalar = new Tensor(1.5, { dtype: 'float16' })
    assertShape(scalar.shape, [])
    assert((await scalar.item()) === 1.5, 'scalar float16 construction mismatch')
  })

  await test('from scalar', async () => {
    const cases = [
      [new Tensor(true), 'bool', true],
      [new Tensor(42), 'weakint', 42],
      [new Tensor(42.0, { dtype: 'float32' }), 'float32', 42],
      [new Tensor(7, { device: 'cuda' }), 'weakint', 7],
      [new Tensor(1.5, { device: 'cuda' }), 'weakfloat', 1.5]
    ]
    for (const [tensor, dtype, value] of cases) {
      assertShape(tensor.shape, [])
      assert(tensor.dtype === dtype, `expected ${dtype}, got ${tensor.dtype}`)
      assertLiteral(tensor.uop, dtype)
      assert(tensor.uop.key === tensor.uopLogical.key, 'expected shared scalar roots')
      if (tensor.device === 'CPU') {
        const actual = await tensor.item()
        assert(Math.abs(Number(actual) - Number(value)) < 1e-4, `Expected ${value}, got ${actual}`)
      }
    }
  })

  await test('from 2D', async () => {
    const t = new Tensor([[1, 2], [3, 4]])
    assertShape(t.shape, [2, 2])
    assertClose(await t.toArray(), [1, 2, 3, 4])
  })

  await test('empty creates unrealized buffer placeholder', async () => {
    const t = Tensor.empty([2, 3])
    assertShape(t.shape, [2, 3])
    assert(t.uop.hasBufferIdentity(), 'empty should be backed by a BUFFER UOp')
    assert(t.uopPhysical, 'empty should have a physical root at construction')
    assert(
      t.uopLogical.buffer.src[0].op === pg._core.ops.UNIQUE,
      'logical BUFFER should retain the portable resource identity'
    )
    assert(t.uopLogical.buffer.src.length === 1, 'logical BUFFER should stay device-free')
    assert(
      t.uopPhysical.buffer.src[0].op === pg._core.ops.CONST,
      'physical BUFFER should encode the same resource slot in ParamArg'
    )
  })

  await test('movement is realized through recursive base', async () => {
    const source = await new Tensor([1, 2, 3, 4]).realize()
    const reshaped = source.reshape(2, 2)
    const view = reshaped.flatten().shrink([[1, 3]])

    assert(view.uop.op === pg._core.ops.SHRINK, 'expected a SHRINK view')
    assert(view.uop.base.key === source.uop.base.key, 'movement base should be recursive')
    assert(reshaped.uop.realized === null, 'RESHAPE is not directly realized')
    assert(reshaped.uop.isRealized, 'RESHAPE should be realized through its base')
    assert(view.uop.realized === null, 'movement UOp is not directly realized')
    assert(view.uop.isRealized, 'allocated recursive base should realize the movement view')
    assert(view.uop.is_realized, 'snake-case realization alias should match')
  })

  await test('flatten resolves negative dimensions like tinygrad', async () => {
    const flattened = Tensor.arange(32).reshape(1, 2, 16).flatten(-2)
    assertShape(flattened.shape, [1, 32])
    assert(flattened.uop.op === pg._core.ops.RESHAPE, 'flatten should be one RESHAPE')
    assertClose(await flattened.toArray(), Array.from({ length: 32 }, (_, i) => i))
  })

  await test('clone of a pending transfer keeps an independent snapshot', async () => {
    const source = new Tensor(Float32Array.of(1, 2, 3, 4))
    const snapshot = await source.clone().realizeAsync()
    await source.assign(source.mul(2)).realizeAsync()
    assertClose(await snapshot.toArrayAsync(), [1, 2, 3, 4], 0)
    assertClose(await source.toArrayAsync(), [2, 4, 6, 8], 0)
  })

  await test('first assignment to equal expressions reserves independent destinations', async () => {
    const x = await new Tensor(Float32Array.of(1, 2)).realizeAsync()
    const a = x.mul(2), b = x.mul(2)
    a.assign(a.add(1))
    b.assign(b.add(1))
    await a.realizeAsync(b)
    await a.assign(a.add(10)).realizeAsync()
    assertClose(await a.toArrayAsync(), [13, 15], 0)
    assertClose(await b.toArrayAsync(), [3, 5], 0)
  })

  await test('clone is lazy separate and preserves state', async () => {
    const source = Tensor.empty([4], { dtype: 'float32' }).is_param_(false)
    source.copyFrom(new Float32Array([1, 2, 3, 4]))
    await source.sum().backward()

    const cloned = source.clone(pg.device)
    assert(cloned.uopLogical && cloned.uopLogical.src.length === 2, 'clone should be AFTER')
    assert(cloned.uopLogical.src[1].src.length === 2, 'clone effect should be STORE')
    assert(cloned.uopLogical.src[0].buffer.key !== source.uop.buffer.key, 'clone needs a separate buffer')
    assert(cloned.isParam === false, 'clone should preserve isParam')
    assert(cloned.grad && cloned.grad.uopLogical.src.length === 2, 'clone should recursively clone grad')
    assert(
      cloned.grad.uopPhysical.src[0].buffer.key !== source.grad.uopPhysical.src[0].buffer.key,
      'cloned grad needs a separate buffer'
    )
    assertClose(await cloned.toArray(), [1, 2, 3, 4])
    assertClose(await cloned.grad.toArray(), [1, 1, 1, 1])
  })

  await test('clone preserves scalar shape across devices', async () => {
    const source = Tensor.full([], 3, { device: 'cpu' })
    const cloned = source.clone('interp')
    assertShape(cloned.shape, [])
    assert(cloned.device === 'INTERP', `expected INTERP, got ${cloned.device}`)
    assertClose(await cloned.toArray(), [3])
  })

  await test('static constructors preserve scalar shape', async () => {
    const tensors = [Tensor.zeros([]), Tensor.ones([]), Tensor.full([], 3)]
    for (const tensor of tensors) assertShape(tensor.shape, [])
    assertClose(await tensors[0].toArray(), [0])
    assertClose(await tensors[1].toArray(), [1])
    assertClose(await tensors[2].toArray(), [3])
  })

  await test('detach is a lazy graph boundary', async () => {
    const source = new Tensor([[1, 2], [3, 4]], { dtype: 'float32' })
    const detached = source.detach()

    assertShape(detached.shape, source.shape)
    assert(detached.dtype === source.dtype, 'detach should preserve dtype')
    assert(detached.device === source.device, 'detach should preserve device')
    assert(detached.isParam === true, 'ordinary Tensor operations should default to isParam=true')
    assert(detached.uopLogical.op === pg._core.ops.DETACH, 'detach should create a DETACH UOp')
    assert(detached.uopLogical.src.length === 1, 'detach should retain a unary graph node')
    assert(
      detached.uopLogical.src[0].key === source.uopLogical.key,
      'logical detach should retain the logical source UOp'
    )
    if (detached.uopPhysical) {
      assert(detached.uopPhysical.op === pg._core.ops.DETACH, 'physical detach should retain DETACH')
      assert(
        detached.uopPhysical.src[0].key === source.uop.key,
        'physical detach should retain the current source UOp'
      )
    }

    await detached.sum().backward()
    assertClose(await source.grad.toArray(), [0, 0, 0, 0])
  })

  await test('gradient owner detached self retains seed', async () => {
    const source = Tensor.full([], 2, { dtype: 'float32' })
    const detached = source.detach()
    await detached.backward()
    assertClose(await detached.grad.toArray(), [1])
    assertClose(await source.grad.toArray(), [0])
  })

  await test('contiguousBackward has exact gradient barrier', async () => {
    const source = new Tensor([1, -2, 3], { dtype: 'float32' })
    const result = source.mul(2).contiguousBackward()
    assert(
      result.uopLogical.op === pg._core.ops.CONTIGUOUS_BACKWARD,
      'logical root should be CONTIGUOUS_BACKWARD'
    )
    assert(
      result.uop.op === pg._core.ops.CONTIGUOUS_BACKWARD,
      'physical root should be CONTIGUOUS_BACKWARD'
    )
    assert(
      result.uopLogical.src[0].op === pg._core.ops.MUL,
      'CONTIGUOUS_BACKWARD should wrap the exact MUL input'
    )
    assert(
      result.contiguous_backward().uop.op === pg._core.ops.CONTIGUOUS_BACKWARD,
      'snake-case alias should retain CONTIGUOUS_BACKWARD'
    )
    await result.square().sum().backward()
    assertClose(await source.grad.toArray(), [8, -16, 24])
  })

  await test('backward clones deviceless grad and accumulates in place', async () => {
    const x = Tensor.empty([4], { dtype: 'float32' })
    const loss = x.sum()
    await loss.backward()
    const firstGrad = x.grad
    // Storage identity belongs to the executable graph, not portable provenance.
    const firstRoot = firstGrad.uopPhysical
    const firstBuffer = firstRoot.src[0].buffer.key
    assert(firstRoot.src.length === 2, 'first grad should be AFTER')

    await loss.backward()
    assert(x.grad === firstGrad, 'gradient accumulation should preserve Tensor identity')
    const secondRoot = x.grad.uopPhysical
    assert(secondRoot.src[0].key === firstRoot.key, 'gradient effect root changed')
    assert(secondRoot.src[0].src[0].buffer.key === firstBuffer, 'gradient buffer identity changed')
    assertClose(await x.grad.toArray(), [2, 2, 2, 2])
  })

  await test('backward through clone reaches source', async () => {
    const source = Tensor.empty([4], { dtype: 'float32' })
    source.copyFrom(new Float32Array([1, 2, 3, 4]))
    const cloned = source.clone()
    await cloned.sum().backward()
    assertClose(await source.grad.toArray(), [1, 1, 1, 1])
    assertClose(await cloned.grad.toArray(), [1, 1, 1, 1])
  })

  await test('backward retains distinct wrappers sharing one UOp', async () => {
    const x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    // Pinned Tensor.__init__ wraps an existing current Tensor.uop directly
    // (tensor.py:92-121); retained logical provenance is not executable state.
    const y = new Tensor(x.uop, {})
    assert(x !== y, 'expected distinct Tensor wrappers')
    assert(x.uop.key === y.uop.key, 'expected one shared current UOp')

    await x.sum().backward()
    assertClose(await x.grad.toArray(), [1, 1, 1, 1])
    assertClose(await y.grad.toArray(), [1, 1, 1, 1])
  })

  await test('static constructors accept tinygrad-style shape arrays', async () => {
    const z = Tensor.zeros([2, 3])
    const o = Tensor.ones([2, 3])
    const e = Tensor.empty([2, 3])
    assertShape(z.shape, [2, 3])
    assertShape(o.shape, [2, 3])
    assertShape(e.shape, [2, 3])
    assertClose(await z.toArray(), [0, 0, 0, 0, 0, 0])
    assertClose(await o.toArray(), [1, 1, 1, 1, 1, 1])
  })

  await test('arange follows tinygrad start stop order', async () => {
    const deviceFree = Tensor.arange(6)
    const deviceFreeRoot = deviceFree.uop.key
    assert(Number(pg._core.ffi.poly_uop_device(deviceFree.uop.raw)) === 0,
      'pure arange should remain device-free before readback')
    assertClose(await deviceFree.toArray(), [0, 1, 2, 3, 4, 5])
    assert(deviceFree.uop.key === deviceFreeRoot,
      'device-free readback must realize a temporary without rewriting the source root')
    assertClose(await Tensor.arange(0, 6).toArray(), [0, 1, 2, 3, 4, 5])
    assertClose(await Tensor.arange(2, 8, 2).toArray(), [2, 4, 6])
  })

  await test('runtime exposes uop namespace', async () => {
    const t = new Tensor([[1, 2], [3, 4]])
    assert(pg.uop, 'runtime should expose pg.uop')
    assertShape(pg.uop.shape(t.uop), [2, 2])
    assert(pg.uop.dtype(t.uop) === 'int32', `expected int32, got ${pg.uop.dtype(t.uop)}`)
    // Tinygrad 2026-08-22/a9069c177a9d uop/ops.py:828-839 keeps the host
    // BUFFER behind a lazy COPY on every target, including Wasm.
    assert(!pg.uop.hasBufferIdentity(t.uop), 'host import should remain a lazy COPY')
    await t.realize()
    assert(pg.uop.hasBufferIdentity(t.uop), 'realized host tensor should have buffer identity')
    assert(pg.uop.buffer(t.uop), 'pg.uop.buffer should return a UOp')
  })

  await test('constructor rejects unsupported options', async () => {
    for (const key of ['shape', 'dytpe', '_unknown']) {
      let error = null
      try { new Tensor(new Float32Array([1, 2, 3, 4]), { [key]: [2, 2] }) }
      catch (e) { error = e }
      assert(error instanceof TypeError && error.message.includes(key), `expected option error for ${key}`)
    }
    const tensor = new Tensor(new Float32Array([1, 2, 3, 4])).reshape(2, 2)
    assertShape(tensor.shape, [2, 2])
    assertClose(await tensor.toArray(), [1, 2, 3, 4])
    tensor.dispose()
  })

  await test('customKernel explicit store cast supports mixed dtypes', async () => {
    const input = new Tensor([11, 22, 33, 44], { dtype: 'int32' })
    const output = Tensor.empty(4, { dtype: 'float32' })
    const result = output.customKernel(input, (out, value) => {
      const i = pg.uop.range(4, 0)
      return out.index(i).store(value.index(i).cast('float32')).end(i).sink(
        new pg.uop.KernelInfo('mixed_store_cast')
      )
    })[0]
    assertClose(await result.toArray(), [11, 22, 33, 44])
    result.dispose(); output.dispose(); input.dispose()
  })

  if (['cpu', 'wasm', 'x86'].includes(pg.device)) {
    await test('customKernel rejects vector store dtype mismatch', async () => {
      const input = new Tensor([11, 22, 33, 44], { dtype: 'int32' })
      const output = Tensor.empty(4, { dtype: 'float32' })
      let result = null, error = null
      try {
        result = output.customKernel(input, (out, value) => {
          const i = pg.uop.range(4, 0, pg.uop.AxisType.WEAK)
          return out.index(i).store(value.index(i)).end(i).sink(
            new pg.uop.KernelInfo('invalid_vector_store')
          )
        })[0]
        await result.toArray()
      } catch (e) { error = e }
      finally {
        if (result) result.dispose()
        output.dispose(); input.dispose()
      }
      assert(error instanceof Error, 'mismatched vector STORE must not return reinterpreted bits')
    })
  }

  if (pg.device === 'interp') {
    await test('customKernel interpreter converts integer store to float storage', async () => {
      const input = new Tensor([11, 22, 33, 44], { dtype: 'int32' })
      const output = Tensor.empty(4, { dtype: 'float32' })
      let result
      try {
        result = output.customKernel(input, (out, value) => {
          const i = pg.uop.range(4, 0)
          return out.index(i).store(value.index(i)).end(i).sink(
            new pg.uop.KernelInfo('numeric_store')
          )
        })[0]
        assertClose(await result.toArray(), [11, 22, 33, 44])
      } finally {
        if (result) result.dispose()
        output.dispose(); input.dispose()
      }
    })
  }

  await test('customKernel executes UOp CALL body', async () => {
    function addKernel(c, a, b) {
      c = c.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(c.numel(), 0)
      return c.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
        new pg.uop.KernelInfo('custom_add_4')
      )
    }
    // Pinned UOp.store preserves its value dtype (uop/ops.py:531-533); raw
    // custom kernels must cast explicitly or use matching storage/value types.
    const a = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    const b = new Tensor([10, 20, 30, 40], { dtype: 'float32' })
    const c = Tensor.empty([4], { dtype: 'float32' })
    const out = c.customKernel(a, b, addKernel)[0]
    assertClose(await out.toArray(), [11, 22, 33, 44])
  })

  await test('customKernel RANGE numeric scalar preserves weakint', async () => {
    const index = pg.uop.range(64, 0)
    const offset = index.mul(64)
    assert(pg.uop.dtype(index) === 'weakint', 'RANGE should expose weakint dtype')
    assert(pg.uop.dtype(index.src[0]) === 'weakint', 'RANGE bound should be weakint')
    assert(pg.uop.dtype(offset) === 'weakint', 'index expression should remain weakint')
    assert(
      offset.src.every(src => pg.uop.dtype(src) === 'weakint'),
      'numeric scalar should be coerced to the index weakint dtype'
    )
  })

  await test('customKernel multi-output backward matches tinygrad pattern', async () => {
    let callbackCall = null
    function addmulKernel(c, d, a, b) {
      c = c.flatten(); d = d.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(c.numel(), 0)
      const storeC = c.index(i).store(a.index(i).add(b.index(i)))
      const storeD = d.index(i).store(a.index(i).mul(b.index(i)))
      const grouped = storeC.group(storeD)
      const [empty, first, second] = grouped.src
      const ops = grouped.ffi.__polygradOps
      assert(grouped.op === ops.AFTER && empty.op === ops.STACK && empty.src.length === 0)
      assert(first.op === ops.STORE && second.op === ops.STORE)
      return grouped.end(i).sink({ arg: new pg.uop.KernelInfo('addmul') })
    }
    function backwardAddmul(gradC, gradD, call) {
      callbackCall = call
      const [, , , a, b] = call.src
      const gradA = new Tensor(gradC).add(new Tensor(gradD).mul(new Tensor(b))).uop
      const gradB = new Tensor(gradC).add(new Tensor(gradD).mul(new Tensor(a))).uop
      return [null, null, gradA, gradB]
    }
    const aVals = [
      0.3, -1.2, 0.7, 2.1,
      -0.5, 1.4, -2.2, 0.9,
      1.1, -0.8, 2.4, -1.7,
      0.2, 0.6, -0.4, 1.8,
    ]
    const bVals = [
      1.2, 0.5, -0.3, 0.8,
      2.0, -1.1, 0.4, -0.7,
      0.9, 1.5, -2.5, 0.1,
      -1.3, 0.2, 1.7, -0.6,
    ]
    const aRef = new Tensor(aVals, {}).reshape(4, 4)
    const bRef = new Tensor(bVals, {}).reshape(4, 4)
    await aRef.add(bRef).sum().add(aRef.mul(bRef).sum()).backward()

    const a = new Tensor(aVals, {}).reshape(4, 4)
    const b = new Tensor(bVals, {}).reshape(4, 4)
    await a.realize(b)
    const aPhysical = a.uopPhysical.key
    const bPhysical = b.uopPhysical.key
    const [c, d] = Tensor.empty([4, 4]).customKernel(
      Tensor.empty([4, 4]), a, b, { fxn: addmulKernel, gradFxn: backwardAddmul }
    )
    await c.sum().add(d.sum()).backward()
    assert(callbackCall.src[3].key === aPhysical, 'callback must receive physical a CALL slot')
    assert(callbackCall.src[4].key === bPhysical, 'callback must receive physical b CALL slot')
    assertClose(await a.grad.toArray(), await aRef.grad.toArray(), 1e-4)
    assertClose(await b.grad.toArray(), await bRef.grad.toArray(), 1e-4)
  })

  await test('customKernel physical AFTER preserves data gradient', async () => {
    function identityKernel(x) {
      x = x.flatten()
      const i = pg.uop.range(x.numel(), 0)
      return x.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('identity') })
    }
    function backwardIdentity(grad, call) {
      assert(call.src.length === 2, 'expected one-argument custom CALL in backward')
      return [null]
    }
    const x = Tensor.empty([4], { dtype: 'float32' })
    x.copyFrom(new Float32Array([1, 2, 3, 4]))
    const y = x.customKernel({ fxn: identityKernel, gradFxn: backwardIdentity })[0]
    assert(y.uopLogical && y.uopLogical.src.length === 2, 'expected logical AFTER')
    assert(y.uopPhysical && y.uopPhysical.src.length === 2, 'expected physical AFTER')
    assert(y.uopLogical.op === y.uopPhysical.op, 'logical and physical aliases must both be AFTER')
    await y.sum().backward()
    assertClose(await x.grad.toArray(), [1, 1, 1, 1])
    assertClose(await y.grad.toArray(), [1, 1, 1, 1])
  })

  await test('customKernel separates output and input gradient edges', async () => {
    function identityKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const i = pg.uop.range(out.numel(), 0)
      return out.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('identity_grad_edges') })
    }
    function backwardIdentity(grad, call) {
      assert(call.src.length === 3, 'expected output and input custom CALL arguments')
      return [null, grad]
    }
    const out = Tensor.empty([4], { dtype: 'float32' })
    const x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    const y = out.customKernel(x, { fxn: identityKernel, gradFxn: backwardIdentity })[0]
    await y.sum().backward()

    assertClose(await out.grad.toArray(), [1, 1, 1, 1])
    assertClose(await x.grad.toArray(), [1, 1, 1, 1])
    assertClose(await y.grad.toArray(), [1, 1, 1, 1])
  })

  await test('precompiled customKernel binds caller storage and differentiates its input', async () => {
    function identity(out, x) {
      const i = pg.uop.range(out.numel(), 0)
      return out.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('identity') })
    }
    const state = Tensor.empty([3], {dtype:'float32'})
    const copy = pg.function(x => state.customKernel(x, {
      fxn: identity, gradFxn: g => [null, g]
    })[0], {precompile:true, allowImplicit:true})
    const x = new Tensor([2, 4, 6], {dtype:'float32'})
    const y = copy(x)
    const [grad] = y.sum().gradient(x)
    assertClose(await grad.toArray(), [1, 1, 1], 0)
    await y.realize()
    assertClose(await state.toArray(), [2, 4, 6], 0)
    const fixed = Tensor.empty([3], {dtype:'float32'}).customKernel(x.detach(), identity)[0]
    const [direct] = x.add(fixed).sum().gradient(x)
    assertClose(await direct.toArray(), [1, 1, 1], 0)
  })

  await test('customKernel duplicate output alias passes one accumulated upstream', async () => {
    function identityKernel(out0, out1, x) {
      out0 = out0.flatten(); out1 = out1.flatten(); x = x.flatten()
      const i = pg.uop.range(out0.numel(), 0)
      return out0.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('duplicate_output_grad') })
    }
    const callbackCounts = []
    function backwardIdentity(...args) {
      const call = args.pop()
      callbackCounts.push(args.length)
      return [null, null, args[0]]
    }
    const out = Tensor.empty([4], { dtype: 'float32' })
    const x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    const [y0, y1] = out.customKernel(out, x, { fxn: identityKernel, gradFxn: backwardIdentity })
    assert(y0.uop.key === y1.uop.key, 'duplicate output aliases should share one AFTER')
    await y0.sum().add(y1.sum()).backward()

    assert(callbackCounts.length === 1 && callbackCounts[0] === 1, 'expected one accumulated callback upstream')
    assertClose(await x.grad.toArray(), [2, 2, 2, 2])
  })

  await test('customKernel without gradFxn rejects a needed input gradient', async () => {
    function identityKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const i = pg.uop.range(out.numel(), 0)
      return out.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('missing_grad_fxn') })
    }
    const out = Tensor.empty([4], { dtype: 'float32' })
    const x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    const y = out.customKernel(x, identityKernel)[0]
    let threw = false
    try {
      await y.sum().backward()
    } catch (e) {
      threw = String(e.message || e).includes('expected TUPLE body for gradient, got Ops.SINK')
    }
    assert(threw, 'missing gradFxn should reject an opaque CALL input gradient')
    assert(x.grad === null, 'failed backward must not assign x.grad')
    assert(y.grad === null, 'failed backward must not assign y.grad')
  })

  await test('customKernel callback is inactive behind stop-gradient ops', async () => {
    function identityKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const i = pg.uop.range(out.numel(), 0)
      return out.index(i).store(x.index(i)).end(i).sink({ arg: new pg.uop.KernelInfo('stopped_custom_grad') })
    }

    let out = Tensor.empty([4], { dtype: 'float32' })
    let x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    let y = out.customKernel(x, identityKernel)[0]
    await y.detach().sum().backward()
    assertClose(await x.grad.toArray(), [0, 0, 0, 0])
    assertClose(await y.grad.toArray(), [0, 0, 0, 0])

    const calls = []
    function backwardIdentity(grad, call) {
      calls.push(grad.op)
      return [null, new Tensor(grad).add(7).uop]
    }
    out = Tensor.empty([4], { dtype: 'float32' })
    x = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    y = out.customKernel(x, { fxn: identityKernel, gradFxn: backwardIdentity })[0]
    await y.lt(0).cast('float32').sum().backward()
    assert(calls.length === 0, 'stop-gradient ops must not invoke custom callbacks')
    assertClose(await x.grad.toArray(), [0, 0, 0, 0])
    assertClose(await y.grad.toArray(), [0, 0, 0, 0])
  })

  await test('customKernel reuses buffers after input update', async () => {
    function addKernel(c, a, b) {
      c = c.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(c.numel(), 0)
      return c.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
        new pg.uop.KernelInfo('custom_add_reuse_4')
      )
    }
    const a = Tensor.empty([4], { dtype: 'float32' })
    const b = new Tensor([10, 20, 30, 40], { dtype: 'float32' })
    const c = Tensor.empty([4], { dtype: 'float32' })
    const runs = [
      [new Float32Array([1, 2, 3, 4]), [11, 22, 33, 44]],
      [new Float32Array([5, 6, 7, 8]), [15, 26, 37, 48]],
    ]
    for (const [vals, expected] of runs) {
      a.copyFrom(vals)
      const out = c.customKernel(a, b, addKernel)[0]
      assert(out.uopLogical, 'custom output should keep a logical root')
      await out.realize()
      assert(out.uopPhysical && out.uopPhysical.hasBufferIdentity(), 'custom output should realize to a buffer-backed root')
      assertClose(await out.toArray(), expected)
    }
  })

  await test('customKernel exposes UOp compare where and unary methods', async () => {
    function selectKernel(out, a, b) {
      out = out.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(out.numel(), 0)
      const av = a.index(i)
      const bv = b.index(i)
      const selected = av.lt(0).where(av.neg(), av.max(bv))
      return out.index(i).store(selected).end(i).sink(
        new pg.uop.KernelInfo('custom_select')
      )
    }
    const out = Tensor.empty([4], { dtype: 'float32' })
    const a = new Tensor([-3, 2, 5, -1], { dtype: 'float32' })
    const b = new Tensor([1, 4, 3, 9], { dtype: 'float32' })
    assertClose(await out.customKernel(a, b, selectKernel)[0].toArray(), [3, 4, 5, 1])
  })

  await test('customKernel rejects bool INDEX coordinate before codegen', async () => {
    function invalidIndexKernel(out) {
      out = out.flatten()
      const zero = pg.uop.constant(0)
      const gate = zero.lt(1)
      const bad = out.index(gate)
      assert(bad !== null, 'UOp.index(bool) construction should match tinygrad')
      return bad.store(out.index(zero)).sink(
        new pg.uop.KernelInfo('invalid_bool_index')
      )
    }
    const out = Tensor.empty([1], { dtype: 'float32' })
    let threw = false
    try {
      await out.customKernel(invalidIndexKernel)[0].toArray()
    } catch (e) {
      threw = true
    }
    assert(threw, 'invalid bool INDEX coordinate must fail before codegen')
  })

  await test('customKernel exposes tinygrad-style floor div and mod', async () => {
    function divKernel(out, x, y) {
      out = out.flatten(); x = x.flatten(); y = y.flatten()
      const i = pg.uop.range(x.numel(), 0)
      const q = x.index(i).floordiv(y.index(i))
      const r = x.index(i).floormod(y.index(i))
      return out.index(i).store(q)
        .group(out.index(i.add(x.numel())).store(r))
        .end(i).sink(new pg.uop.KernelInfo('custom_signed_div_mod'))
    }
    const x = new Tensor(new Int32Array([-7, -7, 7, 7, -1, 1, 0]), { dtype: 'int32' })
    const y = new Tensor(new Int32Array([3, -3, -3, 3, 4, -4, 3]), { dtype: 'int32' })
    const out = Tensor.empty([14], { dtype: 'int32' })
    assertClose(
      await out.customKernel(x, y, divKernel)[0].toArray(),
      [-3, 2, -3, 2, -1, -1, 0, 2, -1, -2, 1, 3, -3, 0]
    )
  })


  await test('customKernel numeric literals follow float operand dtype', async () => {
    function literalKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const i = pg.uop.range(x.numel(), 0)
      const xv = x.index(i)
      const sameAdd = xv.sub(1).div(xv.add(1))
      const sameMul = xv.mul(2).div(xv.mul(3))
      assert(pg.uop.dtype(xv.add(1).src[1]) === 'weakfloat', 'float scalar promotion should retain weakfloat')
      assert(pg.uop.dtype(pg.uop.constant(true)) === 'bool', 'boolean literals should retain bool')
      assert(pg.uop.dtype(pg.uop.constant(1, 'float32')) === 'float32', 'typed int should convert to float')
      assert(pg.uop.dtype(pg.uop.constant(1.75, 'int32')) === 'int32', 'typed float should convert to int')
      const s0 = out.index(i).store(sameAdd)
      const s1 = out.index(i.add(x.numel())).store(sameMul)
      return s0.group(s1).end(i).sink(new pg.uop.KernelInfo('custom_numeric_literals'))
    }
    const xData = new Float32Array(16)
    for (let i = 0; i < xData.length; i++) xData[i] = i / 10 + 1
    const out = Tensor.empty([32], { dtype: 'float32' })
    const got = await out.customKernel(new Tensor(xData, { dtype: 'float32' }), literalKernel)[0].toArray()
    const expected = []
    for (const x of xData) expected.push((x - 1) / (x + 1))
    for (const x of xData) expected.push((x * 2) / (x * 3))
    assertClose(got, expected, 1e-6)
  })

  await test('customKernel descriptor branches keep indexed placeholders typed', async () => {
    function termKernel(out, x, fa, fb, op, p0, p1) {
      out = out.flatten(); x = x.flatten(); fa = fa.flatten(); fb = fb.flatten()
      op = op.flatten(); p0 = p0.flatten(); p1 = p1.flatten()
      const rows = 4
      const cols = 3
      const idx = pg.uop.range(out.numel(), 0)
      const c = idx.floordiv(rows)
      const r = idx.mod(rows)
      const a = x.index(r.mul(cols).add(fa.index(c)))
      const b = x.index(r.mul(cols).add(fb.index(c)))
      assert(pg.uop.dtype(a) === 'float32', `indexed placeholder should be float32, got ${pg.uop.dtype(a)}`)
      const ab = b.lt(0).where(b.neg(), b)
      const safeDen = ab.lt(1e-6).where(b.lt(0).where(-1e-6, 1e-6), b)
      const z = a.mul(p0.index(c)).add(p1.index(c))
      const opv = op.index(c)
      let v = a.add(b)
      v = opv.eq(1).where(a.sub(b), v)
      v = opv.eq(2).where(a.mul(b), v)
      v = opv.eq(3).where(a.div(safeDen), v)
      v = opv.eq(4).where(z.sin(), v)
      return out.index(idx).store(v).end(idx).sink(
        new pg.uop.KernelInfo('custom_descriptor_branches')
      )
    }
    const xData = new Float32Array([
      1, 2, 3,
      4, 5, 6,
      7, 8, 9,
      10, 11, 12,
    ])
    const fa = new Int32Array([0, 1])
    const fb = new Int32Array([1, 2])
    const op = new Int32Array([0, 1])
    const p0 = new Float32Array([1.25, -0.5])
    const p1 = new Float32Array([0.1, 0.2])
    const expected = []
    for (let c = 0; c < 2; c++) {
      for (let r = 0; r < 4; r++) {
        const a = xData[r * 3 + fa[c]]
        const b = xData[r * 3 + fb[c]]
        expected.push(c === 0 ? a + b : a - b)
      }
    }
    const out = Tensor.empty([8], { dtype: 'float32' })
    const got = out.customKernel(
      new Tensor(xData),
      new Tensor(fa, { dtype: 'int32' }),
      new Tensor(fb, { dtype: 'int32' }),
      new Tensor(op, { dtype: 'int32' }),
      new Tensor(p0),
      new Tensor(p1),
      termKernel
    )[0]
    assertClose(await got.toArray(), expected, 1e-4)
  })

  await test('jit repeated scalar readback preserves replay', async () => {
    const x = new Tensor(new Float32Array([1, 2, 3]))
    await x.realize()
    const step = pg.jit((value) => value.mul(2).add(1).sum().realize())
    try {
      for (let i = 0; i < 32; i++) {
        await x.copyFrom(new Float32Array([i, i + 1, i + 2]))
        const out = await step(x)
        const root = out.uop.key
        assertClose(await out.toArray(), [6 * i + 9])
        assertClose(await out.toArray(), [6 * i + 9])
        assert(out.uop.key === root, 'readback must preserve the realized root')
      }
      assert(step.stats().replayCount === 30, 'readback must not reset capture')
    } finally {
      step.dispose()
      x.dispose()
    }
  })

  for (const lastView of [false, true]) {
    await test(`jit readback reclaims dropped storage ${lastView ? 'view' : 'direct'}`, isolatedRuntime(async pg => {
      const x = new pg.Tensor(new Float32Array([3]))
      await x.realize()
      const step = pg.jit(value => value.add(1).realize())
      let large, view
      try {
        for (let i = 0; i < 5; i++) assertClose(await (await step(x)).toArray(), [4])
        pg.collect()
        const baseline = pg.stats().coreStats.memUsed
        large = new pg.Tensor(new Float32Array(1 << 20))
        await large.realize()
        assert(pg.stats().coreStats.memUsed >= baseline + (1 << 22), 'large storage must be allocated')
        if (lastView) view = large.shrink([[0, 1]])
        await large.dispose()
        if (lastView) {
          pg.collect()
          assert(pg.stats().coreStats.memUsed >= baseline + (1 << 22), 'view must keep base storage alive')
          await view.dispose()
        }
        assertClose(await (await step(x)).toArray(), [4])
        assert(pg.stats().coreStats.memUsed <= baseline, 'next readback must reclaim retired storage')
      } finally {
        if (view) await view.dispose()
        if (large) await large.dispose()
        step.dispose()
        await x.dispose()
      }
    }))
  }

  await test('jit correctness protects output fed back as input', async () => {
    const f = pg.jitAsync((buf, frame) => {
      const joined = buf.shrink([[1, 3]]).cat(frame)
      return [joined.contiguous(), joined.shrink([[0, 1]]).contiguous()]
    })
    try {
      let buf = new Tensor(new Float32Array([0, 1, 2])).contiguous()
      for (let i = 0; i < 6; i++) {
        const expected = Array.from(await buf.toArrayAsync()).slice(1).concat(10 + i)
        const outputs = await f(buf, new Tensor(new Float32Array([10 + i])).contiguous())
        buf = outputs[0]
        assertClose(await buf.toArrayAsync(), expected)
        assertClose(await outputs[1].toArrayAsync(), expected.slice(0, 1))
      }
    } finally { await f.dispose() }
  })

  await test('jit correctness protects overlapping single-output replay', async () => {
    const n = 8192
    const f = pg.jitAsync((buf, frame) => buf.shrink([[n / 2, n]]).cat(frame).contiguous())
    try {
      let buf = new Tensor(new Float32Array(n)).contiguous()
      for (let i = 0; i < 5; i++) {
        buf = await f(buf, new Tensor(new Float32Array(n / 2).fill(i + 1)).contiguous())
        const expected = new Float32Array(n).fill(i)
        expected.fill(i + 1, n / 2)
        assertClose(await buf.toArrayAsync(), expected)
      }
    } finally { await f.dispose() }
  })

  for (const read of ['array', 'batch']) await test(`jit correctness rejects capture ${read} reads and recovers`, async () => {
    const f = pg.jitAsync(async x => {
      if (read === 'batch') await Tensor.toTypedArraysAsync(x)
      else await x.toArrayAsync()
      return x.add(1)
    })
    const x = new Tensor(new Float32Array([1, 2]))
    try {
      assertClose(await (await f(x)).toArrayAsync(), [2, 3])
      let error
      try { await f(x) } catch (e) { error = e }
      assert(error && /cannot access tensor data during JIT capture/.test(error.message), 'capture read must fail explicitly')
    } finally { await f.dispose() }
    const other = pg.jitAsync(x => x.add(2))
    try {
      for (let i = 0; i < 3; i++) assertClose(await (await other(x)).toArrayAsync(), [3, 4])
    } finally { await other.dispose() }
  })

  await test('jit captures customKernel and replays after input update', async () => {
    function addKernel(c, a, b) {
      c = c.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(c.numel(), 0)
      return c.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
        new pg.uop.KernelInfo('jit_custom_add_4')
      )
    }
    const f = pg.jit((a, b) => {
      const c = Tensor.empty([4], { dtype: 'float32' })
      return c.customKernel(a, b, addKernel)[0]
    })
    const a = Tensor.empty([4], { dtype: 'float32' })
    const b = new Tensor([10, 20, 30, 40], { dtype: 'float32' })
    a.copyFrom(new Float32Array([1, 2, 3, 4]))
    assertClose(await (await f(a, b)).toArray(), [11, 22, 33, 44])
    assertClose(await (await f(a, b)).toArray(), [11, 22, 33, 44])
    assert(f.scheduleCount === 1, `expected one captured schedule, got ${f.scheduleCount}`)
    a.copyFrom(new Float32Array([5, 6, 7, 8]))
    assertClose(await (await f(a, b)).toArray(), [15, 26, 37, 48])
    assert(f.stats().replayCount === 1, 'third customKernel call should replay')
  })

  await test('compile captures customKernel and replays after input update', async () => {
    function addKernel(c, a, b) {
      c = c.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(c.numel(), 0)
      return c.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
        new pg.uop.KernelInfo('compile_custom_add_4')
      )
    }
    const a = Tensor.empty([4], { dtype: 'float32' })
    const b = new Tensor([10, 20, 30, 40], { dtype: 'float32' })
    a.copyFrom(new Float32Array([1, 2, 3, 4]))
    const compiled = await pg.compile((x, y) => {
      const c = Tensor.empty([4], { dtype: 'float32' })
      return c.customKernel(x, y, addKernel)[0]
    }, [a, b])
    assert(compiled.scheduleCount === 1, `expected one captured schedule, got ${compiled.scheduleCount}`)
    a.copyFrom(new Float32Array([5, 6, 7, 8]))
    const out = await compiled.run([a, b])
    assertClose(await out.toArray(), [15, 26, 37, 48])
    assert(compiled.stats().runCount === 1, 'compiled customKernel run should update runCount')
    compiled.dispose()
  })

  await test('compile captures current custom sum and replays after input update', async () => {
    function sumKernel(out, a) {
      out = out.flatten(); a = a.flatten()
      const r = pg.uop.range(8, 0, pg.uop.AxisType.REDUCE)
      let acc = out.index(0).set(0.0)
      acc = acc.index(0).set(acc.after(r).index(0).add(a.index(r)), r)
      return acc.sink(new pg.uop.KernelInfo({ name: 'custom_sum_8', opts_to_apply: [] }))
    }
    const a = Tensor.empty([8], { dtype: 'float32' })
    a.copyFrom(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]))
    const compiled = await pg.compile((x) => {
      const out = Tensor.empty([1], { dtype: 'float32' })
      return out.customKernel(x, sumKernel)[0]
    }, [a])
    assert(compiled.scheduleCount === 1, `expected one captured schedule, got ${compiled.scheduleCount}`)
    assertClose(await (await compiled.run([a])).toArray(), [36])
    a.copyFrom(new Float32Array([2, 3, 4, 5, 6, 7, 8, 9]))
    assertClose(await (await compiled.run([a])).toArray(), [44])
    assert(compiled.stats().runCount === 2, 'compiled custom reduction should replay twice')
    compiled.dispose()
  })

  await test('compile captures current customKernel multi-output addmul', async () => {
    function addmulKernel(out0, out1, a, b) {
      out0 = out0.flatten(); out1 = out1.flatten(); a = a.flatten(); b = b.flatten()
      const i = pg.uop.range(4, 0)
      const st0 = out0.index(i).store(a.index(i).add(b.index(i)))
      const st1 = out1.index(i).store(a.index(i).mul(b.index(i)))
      return st0.group(st1).end(i).sink(
        new pg.uop.KernelInfo('custom_addmul_4')
      )
    }
    const a = Tensor.empty([4], { dtype: 'float32' })
    const b = new Tensor([1, 2, 3, 4], { dtype: 'float32' })
    a.copyFrom(new Float32Array([1, 2, 3, 4]))
    const compiled = await pg.compile((x, y) => {
      const out0 = Tensor.empty([4], { dtype: 'float32' })
      const out1 = Tensor.empty([4], { dtype: 'float32' })
      const outs = out0.customKernel(out1, x, y, addmulKernel)
      return [outs[0], outs[1]]
    }, [a, b])
    const got0 = await compiled.run([a, b])
    assertClose(await got0[0].toArray(), [2, 4, 6, 8])
    assertClose(await got0[1].toArray(), [1, 4, 9, 16])
    a.copyFrom(new Float32Array([2, 3, 4, 5]))
    const got1 = await compiled.run([a, b])
    assertClose(await got1[0].toArray(), [3, 5, 7, 9])
    assertClose(await got1[1].toArray(), [2, 6, 12, 20])
    assert(compiled.stats().runCount === 2, 'compiled custom multi-output reduction should replay twice')
    compiled.dispose()
  })

  await test('compile captures customKernel tinygrad-style set accumulator reduction', async () => {
    function sumKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const candidates = 4
      const rows = 64
      const c = pg.uop.range(candidates, 0)
      const r = pg.uop.range(rows, 1, pg.uop.AxisType.REDUCE)
      let acc = out.index(c).set(0.0)
      acc = acc.index(c).set(acc.after(r).index(c).add(x.index(c.mul(rows).add(r))), r)
      return acc.end(c).sink(new pg.uop.KernelInfo({ name: 'custom_sum_4_64', opts_to_apply: [] }))
    }
    const xData = Float32Array.from({ length: 256 }, (_, i) => i + 1)
    const expected = []
    for (let c = 0; c < 4; c++) {
      let s = 0
      for (let r = 0; r < 64; r++) s += xData[c * 64 + r]
      expected.push(s)
    }
    const x = new Tensor(xData)
    const compiled = await pg.compile((tx) => {
      const out = Tensor.empty([4], { dtype: 'float32' })
      return out.customKernel(tx, sumKernel)[0]
    }, [x])
    assertClose(await (await compiled.run([x])).toArray(), expected)
    compiled.dispose()
  })

  await test('compiled customKernel consumer reads producer output after readback', async () => {
    const n = 1024
    function producerKernel(out, x) {
      out = out.flatten(); x = x.flatten()
      const i = pg.uop.range(out.numel(), 0)
      return out.index(i).store(x.index(i).mul(2).add(1)).end(i).sink(
        new pg.uop.KernelInfo({ name: 'custom_producer_readback_rebind', opts_to_apply: [] })
      )
    }
    function consumerKernel(out, y) {
      out = out.flatten(); y = y.flatten()
      const r = pg.uop.range(n, 0, pg.uop.AxisType.REDUCE)
      let acc = out.index(0).set(0.0)
      acc = acc.index(0).set(acc.after(r).index(0).add(y.index(r)), r)
      return acc.sink(new pg.uop.KernelInfo({
        name: 'custom_consumer_readback_rebind', opts_to_apply: []
      }))
    }
    const x0 = Float32Array.from({ length: n }, (_, i) => i / 17)
    const x1 = Float32Array.from({ length: n }, (_, i) => 10 + i / 11)
    const x = new Tensor(x0, { dtype: 'float32' })
    const producer = await pg.compile((tx) => {
      const out = Tensor.empty([n], { dtype: 'float32' })
      return out.customKernel(tx, producerKernel)[0]
    }, [x])

    const firstY = await producer.run([x])
    await firstY.realize()
    const consumer = await pg.compile((ty) => {
      const out = Tensor.empty([1], { dtype: 'float32' })
      return out.customKernel(ty, consumerKernel)[0]
    }, [firstY])

    const first = await consumer.run([firstY])
    assertClose(await first.toArray(), [Array.from(x0).reduce((s, v) => s + v * 2 + 1, 0)], 1e-2)

    x.copyFrom(x1)
    const secondY = await producer.run([x])
    const second = await consumer.run([secondY])
    assertClose(await second.toArray(), [Array.from(x1).reduce((s, v) => s + v * 2 + 1, 0)], 1e-2)

    producer.dispose()
    consumer.dispose()
  })

  await test('runtime exposes conservative stats and capability checks', async () => {
    assert(typeof pg.stats === 'function', 'runtime should expose stats()')
    assert(typeof pg.canRun === 'function', 'runtime should expose canRun()')
    const stats = pg.stats()
    assert(stats.core === pg.core, 'runtime stats should include core')
    assert(stats.device === pg.device, 'runtime stats should include device')
    assert(stats.coreStats && typeof stats.coreStats.launchCount === 'number', 'runtime stats should include core counters')
    assert(typeof stats.coreStats.globalOps === 'number', 'runtime stats should include globalOps')
    assert(typeof stats.coreStats.globalMem === 'number', 'runtime stats should include globalMem')
    assert(typeof stats.coreStats.timeSumS === 'number', 'runtime stats should include timeSumS')
    assert(typeof stats.coreStats.kernelCount === 'number', 'runtime stats should include kernelCount')
    assert(typeof stats.coreStats.memUsed === 'number', 'runtime stats should include memUsed')
    assert(stats.jit && typeof stats.jit.liveCount === 'number', 'runtime stats should include jit live count')
    assert(typeof pg.resetCounters === 'function', 'runtime should expose resetCounters()')
    const liveMem = stats.coreStats.memUsed
    pg.resetCounters()
    const before = pg.stats().coreStats
    assert(before.globalOps === 0 && before.globalMem === 0 && before.kernelCount === 0,
      'resetCounters should clear execution counters')
    assert(before.memUsed === liveMem, 'resetCounters should preserve live memory')
    const x = Tensor.empty([3], { dtype: 'float32' })
    x.copyFrom(new Float32Array([1, 2, 3]))
    const written = pg.stats().coreStats
    assert(written.bufferWriteCount === before.bufferWriteCount + 1, 'host write should count exactly once')
    assert(written.bufferWriteBytes === before.bufferWriteBytes + 12, 'host write should count exactly 12 bytes')
    const t = await x.add(1).realize()
    assertClose(await t.toArray(), [2, 3, 4])
    const after = pg.stats().coreStats
    assert(after.bufferWriteBytes >= before.bufferWriteBytes + 12, 'stats should count host writes')
    assert(after.bufferReadBytes >= before.bufferReadBytes + 12, 'stats should count host reads')
    assert(after.launchCount >= before.launchCount + 1, 'stats should count backend launches')
    // Pinned tinygrad CPU:X86 computes estimates after ISA register allocation;
    // this exact add is therefore 0/0/1 there while value backends are 3/24/1.
    const expectedOps = pg.device === 'x86' ? 0 : 3
    const expectedMem = pg.device === 'x86' ? 0 : 24
    assert(after.globalOps === expectedOps, `expected ${expectedOps} global ops, got ${after.globalOps}`)
    assert(after.globalMem === expectedMem, `expected ${expectedMem} global memory bytes, got ${after.globalMem}`)
    assert(after.kernelCount === 1, `expected one tracked call, got ${after.kernelCount}`)
    // The first execution initializes a cold WebGPU runtime; replacement now
    // uses its normal C write path, not frontend-key snapshot publication.
    x.copyFrom(new Float32Array([4, 5, 6]))
    const rewritten = pg.stats().coreStats
    assert(rewritten.bufferWriteCount === after.bufferWriteCount + 1, 'warm write should count exactly once')
    assert(rewritten.bufferWriteBytes === after.bufferWriteBytes + 12, 'warm write should count exactly 12 bytes')
    assertClose(await x.toArray(), [4, 5, 6])
    assert(pg.canRun({ dtype: 'float32' }), 'float32 should be supported by every current runtime')
    if (pg.caps.f64 === false) {
      assert(!pg.canRun({ dtype: 'float64' }), 'canRun should reject f64 when caps.f64 is false')
    }
    assert(pg.canRun({ op: 'add', dtype: 'float32', shape: [4] }), 'canRun should probe add')
    assert(
      pg.canRun({ op: 'matmul', dtype: 'float32', shapes: [[2, 3], [3, 4]] }),
      'canRun should probe matmul shapes'
    )
    assert(pg.canRun({ op: 'gather', dtype: 'float32', shape: [2, 3] }), 'canRun should probe gather')
    assert(pg.canRun({ op: 'sort', dtype: 'float32', shape: [2, 3] }), 'canRun should probe sort')
    assert(pg.canRun({ op: 'argsort', dtype: 'float32', shape: [2, 3] }), 'canRun should probe argsort')
    assert(pg.canRun({ op: 'topk', dtype: 'float32', shape: [2, 3] }), 'canRun should probe topk')
    let threw = false
    try {
      pg.canRun({ shape: [4], dtype: 'float32' })
    } catch (e) {
      threw = String(e.message || e).includes('require an op')
    }
    assert(threw, 'shape-only canRun queries should fail explicitly')
  })

  await test('runtime capability probe reports construction budgets', async () => {
    // Compilation queries alone do not initialize the lazy WebGPU runtime.
    const x = new Tensor([1, 2])
    assertClose(await x.add(1).toArray(), [2, 3])
    assert(pg.canRun({ op: 'add', dtype: 'float32', shape: [2] }), 'add should compile')
    let budgetError
    try { pg.canRun({ op: 'qr', dtype: 'float32', shape: [17, 17] }) } catch (e) { budgetError = e }
    assert(budgetError && /cannot prove/.test(budgetError.message), 'probe budget is not unsupported')
  })

  await test('runtime compile wrapper warms capture and replays', async () => {
    assert(typeof pg.compile === 'function', 'runtime should expose pg.compile')
    const sample = new Tensor(new Float32Array([1, 2, 3]))
    const compiled = await pg.compile((x) => x.add(1), [sample])
    assert(compiled.scheduleCount === 1, `expected one captured schedule, got ${compiled.scheduleCount}`)
    const out = await compiled.run([new Tensor(new Float32Array([10, 20, 30]))])
    assertClose(await out.toArray(), [11, 21, 31])
    const stats = compiled.stats()
    assert(stats.captureRuns === 2, 'compile should perform two setup runs')
    assert(stats.runCount === 1, 'compiled run should update runCount')
    compiled.dispose()
  })

  await test('toTypedArray aliases flat typed readback', async () => {
    const t = new Tensor([1, 2, 3])
    const arr = await t.toTypedArray()
    assert(arr instanceof Int32Array, `expected Int32Array, got ${arr.constructor.name}`)
    assertClose(arr, [1, 2, 3])
  })

  await test('toTypedArrays batches flat typed readback', async () => {
    const t = new Tensor([1, 2, 3])
    const outs = await Tensor.toTypedArrays(t.add(1), t.mul(2))
    assert(Array.isArray(outs) && outs.length === 2, 'expected two output arrays')
    assert(outs[0] instanceof Int32Array, `expected Int32Array, got ${outs[0].constructor.name}`)
    assertClose(outs[0], [2, 3, 4])
    assertClose(outs[1], [2, 4, 6])

    const i32 = new Tensor(new Int32Array([1, 2, 3]), { dtype: 'int32' })
    const empty = Tensor.zeros([0])
    assertShape(empty.shape, [0])
    const more = await Tensor.toTypedArrays([i32, empty])
    assert(more[0] instanceof Int32Array, `expected Int32Array, got ${more[0].constructor.name}`)
    assert(more[1] instanceof Float32Array && more[1].length === 0, 'expected empty Float32Array')
    assertClose(more[0], [1, 2, 3])
  })

  await test('empty rejects named tensor keyword like tinygrad', async () => {
    let threw = false
    try {
      Tensor.empty([2, 3], { name: 'z' })
    } catch (_) {
      threw = true
    }
    assert(threw, 'expected Tensor.empty(..., {name}) to reject')
  })

  // -- Elementwise --
  console.log('\n-- Elementwise --')

  await test('add', async () => {
    const a = new Tensor([1, 2, 3])
    const b = new Tensor([4, 5, 6])
    assertClose(await a.add(b).toArray(), [5, 7, 9])
  })

  await test('sub', async () => {
    const a = new Tensor([10, 20, 30])
    const b = new Tensor([1, 2, 3])
    const out = a.sub(b)
    assert(out.uop.op === pg._core.ops.ADD, 'subtraction root must be ADD')
    assert(out.uop.src[1].op === pg._core.ops.MUL, 'subtraction rhs must be negating MUL')
    assertClose(await out.toArray(), [9, 18, 27])
  })

  await test('mul', async () => {
    const a = new Tensor([2, 3, 4])
    const b = new Tensor([5, 6, 7])
    assertClose(await a.mul(b).toArray(), [10, 18, 28])
  })

  await test('div', async () => {
    const a = new Tensor([10, 20, 30])
    const b = new Tensor([2, 4, 5])
    assertClose(await a.div(b).toArray(), [5, 5, 6])
  })

  await test('div rounding modes match tinygrad topology', async () => {
    const ints = new Tensor([-7, -4, 4, 7], { dtype: 'int32' })
    const intDivisors = new Tensor([3, -3, 3, -3], { dtype: 'int32' })
    const truncInt = ints.div(intDivisors, 'trunc')
    const floorInt = ints.div(intDivisors, 'floor')
    assert(truncInt.uop.op === pg._core.ops.TRUNCDIV, 'integer trunc division must be TRUNCDIV')
    assert(floorInt.uop.op === pg._core.ops.DIV, 'integer floor division must be DIV')
    assertClose(await truncInt.toArray(), [-2, 1, 1, -2])
    assertClose(await floorInt.toArray(), [-3, 1, 1, -3])

    const floats = new Tensor([-7.5, -4.5, 4.5, 7.5], { dtype: 'float32' })
    const floatDivisors = new Tensor([2, -2, 2, -2], { dtype: 'float32' })
    const truncFloat = floats.div(floatDivisors, 'trunc')
    const floorFloat = floats.div(floatDivisors, 'floor')
    assert(truncFloat.uop.op === pg._core.ops.TRUNC, 'float trunc division must end in TRUNC')
    assert(floorFloat.uop.op === pg._core.ops.WHERE, 'float floor division must end in WHERE')
    assertClose(await truncFloat.toArray(), [-3, 2, 2, -3])
    assertClose(await floorFloat.toArray(), [-4, 2, 2, -4])

    let threw = false
    try { ints.div(intDivisors, 'nearest') } catch (err) {
      threw = /rounding_mode='nearest' is not supported/.test(String(err.message))
    }
    assert(threw, 'unsupported division rounding mode must throw')
  })

  await test('neg', async () => {
    const a = new Tensor([1, -2, 3])
    const out = a.neg()
    assert(out.uop.op === pg._core.ops.MUL, 'negation root must be MUL')
    assertClose(await out.toArray(), [-1, 2, -3])
  })

  await test('scalar add', async () => {
    const a = new Tensor([1, 2, 3])
    assertClose(await a.add(10).toArray(), [11, 12, 13])
  })

  await test('scalar mul', async () => {
    const a = new Tensor([1, 2, 3])
    assertClose(await a.mul(3).toArray(), [3, 6, 9])
  })

  await test('chain: (a + 2) * b', async () => {
    const a = new Tensor([1, 2, 3])
    const b = new Tensor([4, 5, 6])
    assertClose(await a.add(2).mul(b).toArray(), [12, 20, 30])
  })

  // -- Composed math --
  console.log('\n-- Composed math --')

  await test('exp', async () => {
    const a = new Tensor([0, 1])
    const arr = await a.exp().toArray()
    assertClose(arr, [1, Math.E], 1e-3)
  })

  await test('log', async () => {
    const a = new Tensor([1, Math.E])
    const arr = await a.log().toArray()
    assertClose(arr, [0, 1], 1e-3)
  })

  await test('logaddexp integral promotion before subtraction', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const rows = [
      ['bool', [false, false, true, true], [false, true, false, true]],
      ['uint8', [0, 1, 254, 255], [1, 0, 255, 254]],
      ['int8', [-128, -1, 0, 1], [127, 1, 1, 0]],
      ['uint16', [0, 1, 65534, 65535], [1, 0, 65535, 65534]],
      ['int16', [-32768, -1, 0, 1], [32767, 1, 1, 0]],
      ['uint32', [0, 1, 4294967294, 4294967295], [1, 0, 4294967295, 4294967294]],
      ['int32', [-2147483648, -1, 0, 1], [2147483647, 1, 1, 0]]
    ]
    for (const [dtype, av, bv] of rows) {
      const a = await new Tensor(av, {dtype}).realize()
      const b = await new Tensor(bv, {dtype}).realize()
      const y = a.logaddexp(b)
      const promoted = a.cast('float32').logaddexp(b.cast('float32'))
      assert(y.uop.key === promoted.uop.key, `${dtype} physical promotion graph differs`)
      assert(y.uopLogical.key === promoted.uopLogical.key, `${dtype} logical promotion graph differs`)
      const got = await y.toArray()
      for (let i = 0; i < got.length; i++) {
        const x = Number(av[i]), z = Number(bv[i])
        const expected = Math.max(x, z) + Math.log1p(Math.exp(-Math.abs(x-z)))
        assert(Number.isFinite(got[i]) && Math.abs(got[i]/expected-1) < 2e-6,
          `${dtype} logaddexp: ${got[i]} vs ${expected}`)
      }
    }
    const a = await new Tensor([[0], [3]], {dtype: 'uint8'}).realize()
    const b = await new Tensor([[1, 0, 2]], {dtype: 'float32'}).realize()
    assertClose(await a.logaddexp(b).toArray(), [1.3132616875, .6931471806, 2.126928011,
      3.126928011, 3.048587352, 3.3132616875], 2e-6)
    assertClose(await a.logaddexp(1).toArray(), [1.3132616875, 3.126928011], 2e-6)
  }))

  await test('logsigmoid integral promotion before negation', isolatedRuntime(async runtime => {
    const rows = [
      ['bool', [false, true]], ['uint8', [0, 1, 255]], ['int8', [-128, -1, 0, 1, 127]],
      ['uint16', [0, 1, 65535]], ['int16', [-32768, -1, 0, 1, 32767]],
      ['uint32', [0, 1, 4294967295]], ['int32', [-2147483648, -1, 0, 1, 2147483647]]
    ]
    for (const [dtype, values] of rows) {
      const x = await new runtime.Tensor(values, {dtype}).realize()
      const y = x.logsigmoid(), promoted = x.cast('float32').logsigmoid()
      assert(y.uop.key === promoted.uop.key, `${dtype} physical promotion graph differs`)
      assert(y.uopLogical.key === promoted.uopLogical.key, `${dtype} logical promotion graph differs`)
      const got = await y.toArray()
      values.forEach((value, i) => {
        const v = Number(value)
        const expected = Math.fround(-Math.max(-v, 0) - Math.log1p(Math.exp(-Math.abs(v))))
        assert(Math.abs(got[i]-expected) <= Math.abs(expected)*2e-6,
          `${dtype} logsigmoid: ${got[i]} vs ${expected}`)
      })
    }
  }))

  await test('logsigmoid BCE logits integral promotion before negation', isolatedRuntime(async runtime => {
    const rows = [
      ['bool', [false, true]], ['uint8', [0, 1, 255]], ['int8', [-128, -1, 0, 1, 127]],
      ['uint16', [0, 1, 65535]], ['int16', [-32768, -1, 0, 1, 32767]],
      ['uint32', [0, 1, 4294967295]], ['int32', [-2147483648, -1, 0, 1, 2147483647]]
    ]
    const target = await new runtime.Tensor([[0, 1]], {dtype: 'float32'}).realize()
    const weight = await new runtime.Tensor([.5, 3], {dtype: 'float32'}).realize()
    for (const [dtype, values] of rows) {
      const x = await new runtime.Tensor(values.map(v => [v]), {dtype}).realize()
      for (const posWeight of [null, weight]) {
        const expected = values.flatMap(v => [0, 1].map(label => {
          const z = label ? -Number(v) : Number(v)
          return (Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)))) * (label && posWeight ? 3 : 1)
        }))
        for (const reduction of ['none', 'sum', 'mean']) {
          const opts = {reduction, posWeight}
          const y = x.binaryCrossEntropyLogits(target, opts)
          const promoted = x.cast('float32').binaryCrossEntropyLogits(target, opts)
          assert(y.uop.key === promoted.uop.key, `${dtype} physical BCE graph differs`)
          assert(y.uopLogical.key === promoted.uopLogical.key, `${dtype} logical BCE graph differs`)
          const got = await y.toArray()
          const sum = expected.reduce((a, b) => a+b, 0)
          const want = reduction === 'none' ? expected : [reduction === 'sum' ? sum : sum/expected.length]
          want.forEach((v, i) => assert(Math.abs(got[i]-Math.fround(v)) <= Math.abs(v)*2e-6,
            `${dtype} ${reduction} BCE logits: ${got[i]} vs ${v}`))
        }
      }
    }
  }))

  await test('integral hyperbolic, softsign, BCE, and overflow-safe isclose', isolatedRuntime(async runtime => {
    const u8 = await new runtime.Tensor([0, 1, 2, 20, 255], {dtype: 'uint8'}).realize()
    for (const [op, fn] of [
      ['atanh', Math.atanh], ['asinh', Math.asinh], ['acosh', Math.acosh],
      ['sinh', Math.sinh], ['cosh', Math.cosh], ['softsign', v => v / (1 + Math.abs(v))],
      ['hardswish', v => v >= 3 ? v : v * (v + 3) / 6]
    ]) {
      const y = u8[op]()
      if (op !== 'asinh' && op !== 'acosh') {
        const promoted = u8.cast('float32')[op]()
        assert(y.uop.key === promoted.uop.key, `uint8 ${op} physical promotion graph differs`)
        assert(y.uopLogical.key === promoted.uopLogical.key, `uint8 ${op} logical promotion graph differs`)
      }
      const got = await y.toArray()
      ;[0, 1, 2, 20, 255].forEach((v, i) => {
        const exp = fn(v)
        if (Number.isNaN(exp)) assert(Number.isNaN(got[i]), `uint8 ${op}[${i}] expected NaN, got ${got[i]}`)
        else if (!Number.isFinite(exp) || Math.abs(exp) > 3.4e38) assert(got[i] === (exp > 0 ? Infinity : -Infinity), `uint8 ${op}[${i}] expected Inf, got ${got[i]}`)
        else assert(Math.abs(got[i] - exp) <= Math.max(Math.abs(exp) * 1e-4, 1e-4),
          `uint8 ${op}[${i}]: ${got[i]} vs ${exp}`)
      })
    }

    const i8 = await new runtime.Tensor([-128, 0, 127], {dtype: 'int8'}).realize()
    assertClose(await i8.softsign().toArray(), [-128 / 129, 0, 127 / 128], 1e-5)
    assertClose(await i8.hardswish().toArray(), [0, 0, 127], 1e-5)

    const probs = await new runtime.Tensor([0.25, 0.5], {dtype: 'float32'}).realize()
    for (const [dtype, vals] of [['uint8', [0, 1]], ['bool', [false, true]]]) {
      const target = await new runtime.Tensor(vals, {dtype}).realize()
      const y = probs.binaryCrossEntropy(target, 'none')
      const promoted = probs.binaryCrossEntropy(target.cast('float32'), 'none')
      assert(y.uop.key === promoted.uop.key, `${dtype} BCE physical promotion graph differs`)
      assertClose(await y.toArray(), [-Math.log(0.75), -Math.log(0.5)], 1e-5)
    }

    const a8 = await new runtime.Tensor([0, 1, 0, 255], {dtype: 'uint8'}).realize()
    const b8 = await new runtime.Tensor([1, 0, 3, 253], {dtype: 'uint8'}).realize()
    const got8 = Array.from(await a8.isclose(b8, {rtol: 0, atol: 2}).toArray(), v => Number(Boolean(v)))
    assert(JSON.stringify(got8) === '[1,1,0,1]', `uint8 isclose got ${JSON.stringify(got8)}`)

    const a32 = await new runtime.Tensor([16777216, 16777216, 0, 0], {dtype: 'int32'}).realize()
    const b32 = await new runtime.Tensor([16777217, 16777216, 16777217, 16777216], {dtype: 'int32'}).realize()
    const got32Exact = Array.from(await a32.isclose(b32, {rtol: 0, atol: 0}).toArray(), v => Number(Boolean(v)))
    const got32Atol = Array.from(await a32.isclose(b32, {rtol: 0, atol: 16777216}).toArray(), v => Number(Boolean(v)))
    assert(JSON.stringify(got32Exact) === '[0,1,0,0]', `int32 isclose exact got ${JSON.stringify(got32Exact)}`)
    assert(JSON.stringify(got32Atol) === '[1,1,0,1]', `int32 isclose atol got ${JSON.stringify(got32Atol)}`)

    const fMin = await new runtime.Tensor([-2147483648.0], {dtype: 'float32'}).realize()
    const iMin = await new runtime.Tensor([-2147483648], {dtype: 'int32'}).realize()
    const gotMixMin = Array.from(await fMin.isclose(iMin).toArray(), v => Number(Boolean(v)))
    assert(JSON.stringify(gotMixMin) === '[1]', `f32/i32 min isclose got ${JSON.stringify(gotMixMin)}`)

    if (pg.device !== 'webgpu') {
      const uMax = await new runtime.Tensor(new BigUint64Array([18446744073709551615n]), {dtype: 'uint64'}).realize()
      assertClose(await uMax.asinh().toArray(), [45.05456674], 1e-4)
      assertClose(await uMax.acosh().toArray(), [45.05456674], 1e-4)

      const s32 = await new runtime.Tensor([16777217], {dtype: 'int32'}).realize()
      const u64 = await new runtime.Tensor(new BigUint64Array([16777216n]), {dtype: 'uint64'}).realize()
      const fwd = Array.from(await s32.isclose(u64, {rtol: 0, atol: 0}).toArray(), v => Number(Boolean(v)))
      const rev = Array.from(await u64.isclose(s32, {rtol: 0, atol: 0}).toArray(), v => Number(Boolean(v)))
      assert(JSON.stringify(fwd) === '[0]' && JSON.stringify(rev) === '[0]', `i32/u64 isclose got ${fwd}/${rev}`)

      const neg2 = await new runtime.Tensor(new BigInt64Array([-2n, -1n]), {dtype: 'int64'}).realize()
      const uMax2 = await new runtime.Tensor(new BigUint64Array([18446744073709551615n, 18446744073709551615n]), {dtype: 'uint64'}).realize()
      const atol2p64 = new runtime.Tensor([2 ** 64], {dtype: 'float32'})
      const carry = Array.from(await neg2.isclose(uMax2, {rtol: 0, atol: atol2p64}).toArray(), v => Number(Boolean(v)))
      assert(JSON.stringify(carry) === '[0,1]', `i64/u64 carry boundary got ${JSON.stringify(carry)}`)
      const atolAbove = new runtime.Tensor([2 ** 64 + 2 ** 41], {dtype: 'float32'})
      const carryAbove = Array.from(await neg2.isclose(uMax2, {rtol: 0, atol: atolAbove}).toArray(), v => Number(Boolean(v)))
      assert(JSON.stringify(carryAbove) === '[1,1]', `i64/u64 carry above got ${JSON.stringify(carryAbove)}`)
    }
  }))

  await test('sequential uniform realizations keep distinct storage', isolatedRuntime(async runtime => {
    runtime.Tensor.manual_seed(17)
    const weights = Array.from({length: 4}, () => runtime.Tensor.uniform(16, 4, {low: -0.5, high: 0.5}))
    for (const t of weights) await t.realize()
    const before = await Promise.all(weights.map(t => t.toArray()))
    const bumped = Float32Array.from(before[2], v => v + 0.25)
    await weights[2].assign(new runtime.Tensor(bumped).reshape([16, 4])).realize()
    const after = await Promise.all(weights.map(t => t.toArray()))
    const changed = after.map((arr, i) => arr.some((v, j) => v !== before[i][j]) ? i : -1).filter(i => i >= 0)
    assert(JSON.stringify(changed) === '[2]', `expected only [2] changed, got ${JSON.stringify(changed)}`)
  }))

  await test('logaddexp tails and mixed curvature', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const relative = (actual, expected, tolerance = 1e-5) => {
      assert(actual.length === expected.length, 'length mismatch')
      for (let i = 0; i < expected.length; i++) {
        assert(Number.isFinite(actual[i]) && Math.abs(actual[i] - expected[i]) <= tolerance * Math.abs(expected[i]),
          `relative error at ${i}: ${actual[i]} vs ${expected[i]}`)
      }
    }
    const values = [-60, -30, -Math.log(16)-1e-5, -Math.log(16)+1e-5,
      -1e-5, -0, 0, 1e-5, Math.log(16)-1e-5, Math.log(16)+1e-5, 30, 60]
    const x = await new Tensor(values, {dtype: 'float32'}).realize()
    const y = x.logsigmoid(), [g] = y.sum().gradient(x), [h] = g.sum().gradient(x)
    relative(await y.toArray(), values.map(v => -Math.log1p(Math.exp(-v))))
    relative(await g.toArray(), values.map(v => 1 / (1 + Math.exp(v))))
    relative(await h.toArray(), values.map(v => -Math.exp(-Math.abs(v)) / (1 + Math.exp(-Math.abs(v))) ** 2), 3e-5)
    const a = await new Tensor([[0], [2]], {dtype: 'float32'}).realize()
    const b = await new Tensor([[0, -30, 30]], {dtype: 'float32'}).realize()
    const out = a.logaddexp(b), [ga] = out.sum().gradient(a)
    const [haa, hab] = ga.sum().gradient(a, b)
    const curvatures = [0, 2].map(av => [0, -30, 30].map(bv => {
      const e = Math.exp(-Math.abs(av-bv))
      return e / (1+e)**2
    }))
    relative(await haa.toArray(), curvatures.map(row => row.reduce((a, b) => a+b, 0)), 3e-5)
    relative(await hab.toArray(), curvatures[0].map((v, i) => -v-curvatures[1][i]), 3e-5)
  }))

  await test('logaddexp softplus scalar and tensor beta', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const values = [-30, -1, 0, 1, 30]
    const x = await new Tensor(values.map(v => [v]), {dtype: 'float32'}).realize()
    for (const beta of [.5, 2, -.5, await new Tensor([[-.5, .5, 2]], {dtype: 'float32'}).realize()]) {
      const betas = typeof beta === 'number' ? [beta] : Array.from(await beta.toArray())
      const y = x.softplus(beta), got = await y.toArray()
      const expected = values.flatMap(v => betas.map(b => Math.log1p(Math.exp(v*b))/b))
      for (let i = 0; i < expected.length; i++) {
        assert(Number.isFinite(got[i]) && Math.abs(got[i]-expected[i]) <= 1e-5*Math.abs(expected[i]),
          `softplus beta: ${got[i]} vs ${expected[i]}`)
      }
      const [g] = y.sum().gradient(x), [h] = g.sum().gradient(x)
      assertClose(await g.toArray(), values.map(v => betas.reduce((s, b) => s+1/(1+Math.exp(-v*b)), 0)), 3e-5)
      assertClose(await h.toArray(), values.map(v => betas.reduce((s, b) => {
        const e = Math.exp(-Math.abs(v*b))
        return s+b*e/(1+e)**2
      }, 0)), 3e-5)
    }
  }))

  await test('logaddexp nonfinite values and finite operand gradients', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const av = [Infinity, Infinity, -Infinity, -Infinity, NaN, Infinity, 1, NaN]
    const bv = [Infinity, -Infinity, -Infinity, 1, Infinity, NaN, NaN, 1]
    const expected = [Infinity, Infinity, -Infinity, 1, NaN, NaN, NaN, NaN]
    const a = await new Tensor(av, {dtype: 'float32'}).realize()
    const b = await new Tensor(bv, {dtype: 'float32'}).realize()
    const got = await a.logaddexp(b).toArray()
    for (let i = 0; i < expected.length; i++) {
      assert(Number.isNaN(expected[i]) ? Number.isNaN(got[i]) : got[i] === expected[i],
        `nonfinite logaddexp: ${got[i]} vs ${expected[i]}`)
    }
    const ties = await new Tensor([Infinity, -Infinity, 0], {dtype: 'float32'}).realize()
    const other = await ties.clone().realize()
    for (const g of ties.logaddexp(other).sum().gradient(ties, other)) {
      assertClose(await g.toArray(), [NaN, NaN, 0.5], 0)
    }
    const x = await new Tensor([-60, 0, 60], {dtype: 'float32'}).realize()
    for (const [other, expected] of [[Infinity, 0], [-Infinity, 1]]) {
      const [g] = x.logaddexp(other).sum().gradient(x)
      assertClose(await g.toArray(), [expected, expected, expected], 0)
    }
  }))

  await test('logaddexp softplus nonfinite limits and tie', isolatedRuntime(async runtime => {
    const values = [-Infinity, -60, -0, 0, 60, Infinity, NaN]
    const x = await new runtime.Tensor(values, {dtype: 'float32'}).realize()
    for (const beta of [1, -.5]) {
      const y = x.softplus(beta), [g] = y.sum().gradient(x), [h] = g.sum().gradient(x)
      const actual = [await y.toArray(), await g.toArray(), await h.toArray()]
      for (let i = 0; i < values.length; i++) {
        const z = values[i]*beta, e = Math.exp(-Math.abs(z))
        const expected = [(Math.max(z, 0) + Math.log1p(e))/beta,
          z < 0 ? e/(1+e) : 1/(1+e), beta*e/(1+e)**2]
        for (let order = 0; order < 3; order++) {
          if (Number.isNaN(z) && order > 0) continue
          const got = actual[order][i], want = expected[order]
          if (Number.isNaN(want)) assert(Number.isNaN(got), 'softplus NaN')
          else if (!Number.isFinite(want) || want === 0) {
            assert(got === want, `softplus limit order ${order}: ${got} vs ${want}`)
            if (order === 0) assert(Object.is(got, want), 'softplus signed zero')
          } else assert(Math.abs(got/want-1) < 3e-5, `softplus order ${order}: ${got} vs ${want}`)
        }
      }
    }
  }))

  await test('logaddexp softplus mish match stable graph', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const x = new Tensor([
        [-20, -3, -0, 2, 20],
        [1, -1, 4, -4, 0.5]
      ])
      const other = new Tensor([[-2], [3]])
      const stableLogaddexp = (lhs, rhs) => {
        // Match promotion before classification, retaining weak constants and
        // implicit broadcasting rather than inserting movement nodes.
        const a = lhs, input = lhs._ensureTensor(rhs)
        const b = typeof rhs === 'number'
          ? new Tensor(rhs, {dtype: 'weakfloat', _ctx: lhs._ctx, device: lhs.device})
          : input.dtype.startsWith('weak') ? input : input.cast(lhs.dtype)
        const choose = a.gt(b)
        const hi = choose.where(a, b), lo = choose.where(b, a), finite = hi.isfinite()
        const tail = lo.sub(hi).exp().log1p()
        return a.isnan().where(a, b.isnan().where(b, hi.add(finite.where(tail, 0))))
      }
      const scalarFloat = value => new Tensor(value, {dtype: 'weakfloat', _ctx: x._ctx, device: x.device})
      const stableSoftplus = (value, beta) => {
        const z = value.mul(beta === undefined ? scalarFloat(1) : beta), zero = scalarFloat(0)
        const positive = z.gt(zero)
        return positive.where(z, zero).add(positive.where(z.neg(), z).exp().log1p())
          .mul(scalarFloat(1 / (beta === undefined ? 1 : beta)), true)
      }
      const pairs = [
        [x.logaddexp(0), stableLogaddexp(x, 0)],
        [x.logaddexp(other), stableLogaddexp(x, other)],
        [x.softplus(), stableSoftplus(x)],
        [x.softplus(2), stableSoftplus(x, 2)],
        [x.mish(), x.mul(stableSoftplus(x).tanh())]
      ]
      for (const [actual, expected] of pairs) {
        assert(actual.uop.key === expected.uop.key, 'physical graph differs')
        assert(actual.uopLogical.key === expected.uopLogical.key, 'logical graph differs')
        assertClose(await actual.toArray(), await expected.toArray(), 1e-6)
      }
  })

  await test('where scalar branch shapes before promotion', async () => {
    const cond = new Tensor([[true, false], [false, true]], { dtype: 'bool' })
    const out = cond.where(0, -Infinity)

    // Tinygrad 2026-08-22/a9069c177a9d mixin/elementwise.py:422-435 keeps
    // scalar branches as weak CONSTs; broadcasting is implicit.
    const zeroBranch = out.uop.src[1]
    assert(zeroBranch.op === pg._core.ops.CONST, 'expected scalar CONST branch')
    assert(pg.uop.dtype(zeroBranch) === 'weakfloat', 'expected promoted weakfloat branch')
    const values = await out.toArray()
    assert(values[0] === 0 && values[1] === -Infinity && values[2] === -Infinity && values[3] === 0,
      `unexpected where values ${Array.from(values)}`)
  })

  await test('log1p expm1 use core tensor roots', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const x = new Tensor([-1e-6, 0, 1e-6, 0.25], { device: 'cpu' })
      const rows = [
        ['log1p', x.log1p(), [-1e-6, 0, 1e-6, 0.25].map(Math.log1p)],
        ['expm1', x.expm1(), [-1e-6, 0, 1e-6, 0.25].map(Math.expm1)]
      ]
      // Compare authoring roots before any readback retires their shared input.
      for (const [name, actual] of rows) {
        const rawFn = pg._core.ffi[`poly_uop_${name}`]
        const expectedLogical = rawFn(x._ctx, x.uopLogical.raw)
        const expectedPhysical = rawFn(x._ctx, x.uop.raw)
        assert(
          actual.uopLogical.key === String(pg._core.ffi.poly_uop_key(expectedLogical)),
          `${name} logical graph differs`
        )
        assert(
          actual.uop.key === String(pg._core.ffi.poly_uop_key(expectedPhysical)),
          `${name} physical graph differs`
        )
      }
      for (const [, actual, expectedValues] of rows)
        assertClose(await actual.toArray(), expectedValues, 1e-6)

      const moved = (await Tensor.empty([4], {
        device: 'cpu'
      }).realize()).to('cuda').to('cpu')
      for (const [name, actual] of [
        ['log1p', moved.log1p()],
        ['expm1', moved.expm1()]
      ]) {
        const expected = pg._core.ffi[`poly_uop_${name}`](moved._ctx, moved.uop.raw)
        assert(
          actual.uop.key === String(pg._core.ffi.poly_uop_key(expected)),
          `${name} lost the nested physical occurrence`
        )
      }
  })

  await test('sin cos tan match pinned promotion', async () => {
    const integer = new Tensor([0, 1, 2], { dtype: 'int32' })
    for (const [name, actual, expected] of [
      ['sin', integer.sin(), [0, Math.sin(1), Math.sin(2)]],
      ['cos', integer.cos(), [1, Math.cos(1), Math.cos(2)]],
      ['tan', integer.tan(), [0, Math.tan(1), Math.tan(2)]]
    ]) {
      assert(actual.dtype === 'float32', `integer ${name} should promote to float32`)
      assertClose(await actual.toArray(), expected, 1e-6)
    }
    assert(integer.sin().uop.src[0].op !== pg._core.ops.CAST,
      'integer SIN should retain its original source without a frontend CAST')

    const bool = new Tensor([false, true], { dtype: 'bool' })
    assertClose(await bool.sin().toArray(), [0, Math.sin(1)], 1e-6)

    const angles = new Tensor([0, 0.25, 0.5])
    assertClose(await angles.cos().toArray(), [Math.cos(0), Math.cos(0.25), Math.cos(0.5)], 1e-6)
    assertClose(await angles.tan().toArray(), [Math.tan(0), Math.tan(0.25), Math.tan(0.5)], 1e-6)
  })

  await testIf(supportsF16, 'sin cos tan preserve float16 promotion', async () => {
    const half = new Tensor([0, 1]).cast('float16')
    const halfCos = half.cos()
    assert(halfCos.dtype === 'float16', 'float16 cos should cast back to float16')
    assertClose(await halfCos.cast('float32').toArray(), [1, Math.cos(1)], 2e-3)
  })

  await testIf(supportsF64, 'sin cos tan preserve float64 promotion', async () => {
    const angles = new Tensor([0, 0.25, 0.5], { dtype: 'float64' })
    const cos = angles.cos()
    const tan = angles.tan()
    assert(cos.dtype === 'float64', 'float64 cos should retain dtype')
    assert(tan.dtype === 'float64', 'float64 tan should retain dtype')
    assertClose(await cos.toArray(), [Math.cos(0), Math.cos(0.25), Math.cos(0.5)], 1e-12)
    assertClose(await tan.toArray(), [Math.tan(0), Math.tan(0.25), Math.tan(0.5)], 1e-12)
  })

  await test('sin cos tan preserve nested current occurrence', async () => {
    const x = await new Tensor([0.25], { device: 'cpu' }).realize()
    const moved = x.to('cuda').to('cpu')
    assert(
      countGraphOp(moved.sin().uop, pg._core.ops.COPY) === 2,
      'sin should retain the nested COPY source occurrence'
    )
    assert(
      countGraphOp(moved.cos().uop, pg._core.ops.COPY) === 2,
      'cos should retain the nested COPY source occurrence'
    )
    assert(
      countGraphOp(moved.tan().uop, pg._core.ops.COPY) === 2,
      'tan should retain the nested COPY source occurrence'
    )
  })

  await test('sqrt', async () => {
    const a = new Tensor([1, 4, 9, 16])
    assertClose(await a.sqrt().toArray(), [1, 2, 3, 4])
  })

  await test('abs', async () => {
    const a = new Tensor([-1, 2, -3])
    assertClose(await a.abs().toArray(), [1, 2, 3])
  })

  await test('square', async () => {
    const a = new Tensor([2, 3, 4])
    assertClose(await a.square().toArray(), [4, 9, 16])
  })

  await test('named reverse add and mul preserve scalar-first ordering', async () => {
    const moved = (await new Tensor([1, 2], { device: 'cpu' }).realize())
      .to('cuda').to('cpu')
    for (const out of [moved.add(3, true), moved.mul(3, true)]) {
      assert(out.uop.src[0].op === pg._core.ops.CONST,
        'reverse scalar should be the first implicit-broadcast operand')
      assert(out.uop.src[1].key === moved.uop.key,
        'nested current occurrence should be the second operand')
    }
    const values = new Tensor([1, 2], { device: 'cpu' })
    assertClose(await values.add(3, true).toArray(), [4, 5])
    assertClose(await values.mul(3, true).toArray(), [3, 6])
  })

  await test('literal elementwise composites match pinned', async () => {
    const values = [-2.5, -1, 0, 0.5, 2.5]
    const x = new Tensor(values)
    const sigmoid = v => 1 / (1 + Math.exp(-v))
    const expected = {
      square: values.map(v => v * v),
      ceil: values.map(Math.ceil),
      floor: values.map(Math.floor),
      sigmoid: values.map(sigmoid),
      tanh: values.map(Math.tanh),
      relu6: values.map(v => Math.min(Math.max(v, 0), 6)),
      leakyRelu: values.map(v => v < 0 ? 0.01 * v : v),
      hardswish: values.map(v => v * Math.min(Math.max(v + 3, 0), 6) / 6),
      hardsigmoid: values.map(v => Math.min(Math.max(v / 6 + 0.5, 0), 1)),
      hardtanh: values.map(v => Math.min(Math.max(v, -1), 1)),
      silu: values.map(v => v * sigmoid(v)),
      elu: values.map(v => v > 0 ? v : Math.exp(v) - 1),
      sign: values.map(Math.sign),
      abs: values.map(Math.abs),
      isnan: values.map(Number.isNaN)
    }
    for (const [method, wanted] of Object.entries(expected)) {
      assertClose(await x[method]().toArray(), wanted, 2e-6)
    }

    assertClose(
      await x.hardsigmoid(0.2, 0.3).toArray(),
      values.map(v => Math.min(Math.max(0.2 * v + 0.3, 0), 1)),
      2e-6
    )

    const ints = new Tensor(new Int32Array([-2, 0, 3]), { dtype: 'int32' })
    assertClose(await ints.sign().toArray(), [-1, 0, 1])
    assertClose(await ints.abs().toArray(), [2, 0, 3])
    const bools = new Tensor([false, true], { dtype: 'bool' })
    assertClose(await bools.sign().toArray(), [0, 1])
    assertClose(await bools.abs().toArray(), [0, 1])

    const constant = x.constLike(1)
    assert(constant.dtype === x.dtype, 'constLike should retain dtype')
    assertShape(constant.shape, x.shape)
    assert(constant.uop.op === pg._core.ops.EXPAND, 'constLike should remain a CONST graph')
    assertClose(await constant.toArray(), values.map(() => 1))

    for (const method of ['ceil', 'floor']) {
      const gradInput = new Tensor(values, {})
      await gradInput[method]().sum().backward()
      assertClose(await gradInput.grad.toArray(), values.map(() => 0))
    }

    const moved = (await new Tensor([0.5], { device: 'cpu' }).realize())
      .to('cuda').to('cpu')
    for (const method of ['square', 'sigmoid', 'tanh', 'relu6', 'sign', 'abs']) {
      assert(countGraphOp(moved[method]().uop, pg._core.ops.COPY) === 2,
        `${method} should retain the nested current occurrence`)
    }
  })

  await testIf(supportsF16, 'literal composites preserve float16 promotion', async () => {
    const values = [-2.5, -1, 0, 0.5, 2.5]
    const half = new Tensor(values).cast('float16')
    assert(half.sigmoid().dtype === 'float16', 'float16 sigmoid should retain dtype')
    assert(half.tanh().dtype === 'float16', 'float16 tanh should retain dtype')
    assertClose(await half.tanh().cast('float32').toArray(), values.map(Math.tanh), 2e-3)
  })

  await test('multiple squeeze axes and accumulated roll', async () => {
    const x = new Tensor([[[0], [1], [2], [3]]])
    assert(x.squeeze([]) === x)
    assertShape(x.squeeze([0, -1, 0]).shape, [4])
    assertClose(await x.roll([1, 2], [1, -2]).flatten().toArray(), [1, 2, 3, 0])
  })

  await test('unbatched NLL and normalization with infinite orders', async () => {
    const x = new Tensor([-4, -2], { dtype: 'float32' })
    assert((await x.nllLoss(new Tensor(1, { dtype: 'int32' })).item()) === 2)
    assertClose(await x.normalize({ p: Infinity, dim: 0 }).toArray(), [-1, -0.5], 0)
    assertClose(await x.normalize({ p: -Infinity, dim: 0 }).toArray(), [-2, -1], 0)
  })

  await test('selection preserves integer values and floating padding', async () => {
    const x = new Tensor(new Int32Array([33554433]), { dtype: 'int32' })
    assert((await x.round().toArray())[0] === 33554433, 'integer rounded through a float')
    const y = await x.maskedSelect(x.gt(0), 2, 0.0).toArray()
    assert(y[0] === 33554433 && y[1] === 0, 'selection lost precision')
    const a = new Tensor(new Int32Array([1, 2, 3, 4, 5]), { dtype: 'int32' })
    assertClose(await a.cast('float32').pad([0, 3], 'constant', 1.5).toArray(), [1, 2, 3, 4, 5, 1.5, 1.5, 1.5])
  })

  await test('round and isinf match pinned compositions', async () => {
    // Pinned mixin/elementwise.py:872-880 is round-half-to-even.
    const values = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    const expectedRound = [-2, -2, 0, 0, 2, 2]

    const rounded32 = new Tensor(values).round()
    assert(rounded32.dtype === 'float32', `expected float32, got ${rounded32.dtype}`)
    assertClose(await rounded32.toArray(), expectedRound)

    if (supportsF16) {
      // Keep this composition gate independent of direct host-bit packing.
      const rounded16 = new Tensor(values).cast('float16').round()
      assert(rounded16.dtype === 'float16', `expected float16, got ${rounded16.dtype}`)
      assertClose(await rounded16.cast('float32').toArray(), expectedRound)
    }
    if (supportsF64) {
      const rounded64 = new Tensor(values).cast('float64').round()
      assert(rounded64.dtype === 'float64', `expected float64, got ${rounded64.dtype}`)
      assertClose(await rounded64.toArray(), expectedRound)
    }

    const roundedInt = new Tensor(
      new Int32Array([-2, -1, 0, 1, 2]), { dtype: 'int32' }
    ).round()
    assert(roundedInt.dtype === 'int32', `expected int32, got ${roundedInt.dtype}`)
    assertClose(await roundedInt.toArray(), [-2, -1, 0, 1, 2])

    const roundedBool = new Tensor([false, true], { dtype: 'bool' }).round()
    assert(roundedBool.dtype === 'bool', `expected bool, got ${roundedBool.dtype}`)
    assertClose(await roundedBool.toArray(), [0, 1])

    // Pinned mixin/elementwise.py:596-604 independently gates each sign.
    const infinityValues = new Tensor(
      [-Infinity, -1, -0, 0, 1, Infinity, Number.NaN]
    )
    for (const [detectPositive, detectNegative, expected] of [
      [false, false, [false, false, false, false, false, false, false]],
      [false, true, [true, false, false, false, false, false, false]],
      [true, false, [false, false, false, false, false, true, false]],
      [true, true, [true, false, false, false, false, true, false]]
    ]) {
      const result = infinityValues.isinf(detectPositive, detectNegative)
      assert(result.dtype === 'bool', `expected bool, got ${result.dtype}`)
      assertClose(await result.toArray(), expected)
    }

    for (const tensor of [
      new Tensor([0, 1]),
      new Tensor(new Int32Array([0, 1]), { dtype: 'int32' }),
      new Tensor([false, true], { dtype: 'bool' })
    ]) {
      const result = tensor.isinf()
      assert(result.dtype === 'bool', `expected bool, got ${result.dtype}`)
      assertClose(await result.toArray(), [false, false])
    }

    const moved = (await new Tensor([0.5], { device: 'cpu' }).realize())
      .to('cuda').to('cpu')
    assert(countGraphOp(moved.round().uop, pg._core.ops.COPY) === 2,
      'round should retain the nested current occurrence')
    for (const [detectPositive, detectNegative] of [
      [false, false], [false, true], [true, false], [true, true]
    ]) {
      assert(
        countGraphOp(
          moved.isinf(detectPositive, detectNegative).uop,
          pg._core.ops.COPY
        ) === 2,
        'isinf should retain the nested current occurrence'
      )
    }
  })

  await test('sigmoid', async () => {
    const a = new Tensor([0])
    const arr = await a.sigmoid().toArray()
    assertClose(arr, [0.5], 1e-3)
  })

  // -- Activations --
  console.log('\n-- Activations --')

  await test('relu', async () => {
    const a = new Tensor([-1, 0, 1, 2])
    assertClose(await a.relu().toArray(), [0, 0, 1, 2])
  })

  await test('gelu', async () => {
    const values = [-2.5, -1, 0, 0.5, 2.5]
    const expected = values.map(
      x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))
    )
    assertClose(await new Tensor(values).gelu().toArray(), expected, 2e-6)

    if (supportsF16) {
      // Isolate GELU from the separately tested direct host-bit packing path.
      const half = new Tensor(values).cast('float16').gelu()
      assert(half.dtype === 'float16', `expected float16, got ${half.dtype}`)
      assertClose(await half.cast('float32').toArray(), expected, 2e-3)
    }

    const moved = (await new Tensor(values, { device: 'cpu' }).realize())
      .to('cuda').to('cpu').gelu()
    assert(countGraphOp(moved.uop, pg._core.ops.COPY) === 2,
      'gelu should retain the nested current occurrence')
  })

  await test('sigmoid and its gradient stay finite when realized together', async () => {
    for (const dtype of (supportsF16 ? ['float32', 'float16'] : ['float32'])) {
      const input = () => new Tensor([-100, -7, 0, 100]).cast(dtype)
      // The forward value must match separate evaluation bit for bit.
      const forward = await input().sigmoid().realizeAsync()
      const x = input(), y = x.sigmoid()
      const [grad] = y.sum().gradient(x)
      await y.realizeAsync(grad)
      assertClose(await y.toArray(), await forward.toArray(), 0)
      const p = 1 / (1 + Math.exp(7))
      assertClose(await grad.toArray(), [0, p * (1 - p), 0.25, 0], dtype === 'float16' ? 3e-6 : 1e-7)
    }
  })

  await test('GELU promotes before cubing and retains the negative tail', async () => {
    const ints = new Tensor([-50000, -2000, 2000, 50000], { dtype: 'int32' })
    assertClose(await ints.gelu().toArray(), [0, 0, 2000, 50000], 0)
    const x = new Tensor([-6, -5], { dtype: 'float32' })
    const [grad] = x.gelu().sum().gradient(x)
    const [a, b] = await grad.toArray()
    assert(Math.abs(a + 7.70997393e-10) < 1e-14 && Math.abs(b + 1.54636199e-6) < 1e-11,
      'GELU derivative must survive sigmoid saturation')
  })

  await test('quick gelu', async () => {
    // Pinned tinygrad/mixin/elementwise.py:752-753:
    // quick_gelu(x) = x * sigmoid(1.702*x).
    const values = [-2.5, -1, 0, 0.5, 2.5]
    const expected = values.map(x => x / (1 + Math.exp(-(1.702 * x))))
    assertClose(await new Tensor(values).quickGelu().toArray(), expected, 2e-6)

    if (supportsF16) {
      // Keep numeric host staging out of this API boundary exactly as GELU
      // does above: the graph-level float32 -> float16 cast is already exact.
      const half = new Tensor(values).cast('float16').quickGelu()
      assert(half.dtype === 'float16', `expected float16, got ${half.dtype}`)
      // Pinned tinygrad CUDA returns 2.462890625 for x=2.5 (0x40ed), exactly
      // matching Polygrad; the full-precision formula differs by 0.0021232.
      assertClose(await half.cast('float32').toArray(), expected, 2.5e-3)
    }

    const moved = (await new Tensor(values, { device: 'cpu' }).realize())
      .to('cuda').to('cpu').quickGelu()
    assert(countGraphOp(moved.uop, pg._core.ops.COPY) === 2,
      'quickGelu should retain the nested current occurrence')
  })

  await test('silu', async () => {
    const a = new Tensor([0])
    const arr = await a.silu().toArray()
    assert(Math.abs(arr[0]) < 0.01, `silu(0) should be ~0, got ${arr[0]}`)
  })

  await test('transcendental vector widths and silu gradients', async () => {
    // Lowered exponentials mix float arithmetic, integer casts and bool masks.
    // Include both complete vector widths and scalar tails.
    const input = [-10, -4, -1, -0, 0, 0.125, 0.5, 1, 4, 10]
    const sigmoid = x => 1 / (1 + Math.exp(-x))
    for (const n of [1, 3, 4, 5, 17]) {
      const values = Array.from({length: n}, (_, i) => input[i % input.length])
      const x = new Tensor(values, { dtype: 'float32' })
      const y = x.silu()
      await y.sum().backward()
      assertClose(await y.toArray(), values.map(v => v * sigmoid(v)), 2e-5)
      assertClose(await x.grad.toArray(), values.map(v => {
        const s = sigmoid(v)
        return s + v * s * (1 - s)
      }), 2e-5)
    }
    const special = new Tensor([-Infinity, -90, 0, 90, Infinity, NaN, -1])
    const actual = await special.sigmoid().toArray()
    assertClose(actual, [0, 0, 0.5, 1, 1, NaN, sigmoid(-1)], 2e-5)
  })

  // -- Comparisons --
  console.log('\n-- Comparisons --')

  await test('eq', async () => {
    const a = new Tensor([1, 2, 3])
    const b = new Tensor([1, 5, 3])
    assertClose(await a.eq(b).toArray(), [1, 0, 1])
  })

  await test('gt', async () => {
    const a = new Tensor([1, 5, 3])
    const b = new Tensor([2, 3, 3])
    assertClose(await a.gt(b).toArray(), [0, 1, 0])
  })

  await test('mixed dtype comparison and where promote like tinygrad', async () => {
    const x = new Tensor([
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9, 10, 11],
      [12, 13, 14, 15]
    ])
    const out = Tensor.full([4, 4], 7).gt(x)
      .where(x, Tensor.full([4, 4], -2)).sum(0)
    assertClose(await out.toArray(), [0, 2, 4, -3])
  })

  await test('where with optimized-away middle input keeps param slots', async () => {
    const idx = Tensor.arange(2)
    const out = idx.ge(0).where(new Tensor([1, 3]), new Tensor([7, 8]))
    assertClose(await out.toArray(), [1, 3])
  })

  await test('maximum', async () => {
    const a = new Tensor([1, 5, 3])
    const b = new Tensor([2, 3, 4])
    assertClose(await a.maximum(b).toArray(), [2, 5, 4])
  })

  await test('clamp', async () => {
    const a = new Tensor([1, 5, 3])
    assertClose(await a.clamp(2, 4).toArray(), [2, 4, 3])

    const values = new Tensor([-Infinity, -2, 2, Infinity])
    const minOnly = await values.clamp(-1, undefined).toArray()
    const maxOnly = await values.clamp(undefined, 1).toArray()
    assert(
      minOnly[0] === -1 && minOnly[1] === -1 && minOnly[2] === 2 &&
        minOnly[3] === Infinity,
      `clamp min-only mismatch: ${minOnly}`
    )
    assert(
      maxOnly[0] === -Infinity && maxOnly[1] === -2 && maxOnly[2] === 1 &&
        maxOnly[3] === 1,
      `clamp max-only mismatch: ${maxOnly}`
    )

    const clipped = new Tensor([-3, -0.5, 2]).clip(-1, 1)
    assert(clipped.uop.op === pg._core.ops.WHERE, 'clip alias must end in WHERE')
    assertClose(await clipped.toArray(), [-1, -0.5, 1])
  })

  await test('clamp preserves nested current occurrence', async () => {
    const x = await new Tensor([1], { device: 'cpu' }).realize()
    const clamped = x.to('cuda').to('cpu').clamp(-1, 1)
    assert(
      countGraphOp(clamped.uop, pg._core.ops.COPY) === 2,
      'clamp should retain the nested COPY source occurrence'
    )
    assert(
      countGraphOp(clamped.uop, pg._core.ops.WHERE) === 2,
      'two-bound clamp should contain two conditional WHERE nodes'
    )
  })

  // -- Movement --
  console.log('\n-- Movement --')

  await test('movement helpers maximum shape', async () => {
    const t = Tensor.empty(2, 3)
    const before = t.uop.key
    assertShape(t.maxShape, [2, 3])
    assert(t.maxNumel() === 6 && t.uop.key === before)
    assertShape(new Tensor(3).maxShape, [])
    assert(new Tensor(3).maxNumel() === 1)
    assert(Tensor.empty(0, 3).maxNumel() === 0)
  })

  await test('movement helpers optional shrink and exact graph', async () => {
    const t = new Tensor([[0, 1, 2], [3, 4, 5]])
    const y = t.shrink([null, [1, 3]])
    assert(y.uop.key === t.shrink([[0, 2], [1, 3]]).uop.key)
    assert(y.uop.src.length === 3)
    assertShape(y.shape, [2, 2])
    assertClose(await y.toArrayAsync(), [1, 2, 4, 5])
    const empty = t.shrink([[1, 1], null])
    assertShape(empty.shape, [0, 3])
    assertClose(await empty.toArrayAsync(), [])
  })

  await test('movement helpers noops preserve tensor identity', async () => {
    const t = new Tensor([[0, 1, 2], [3, 4, 5]])
    for (const run of [t => t.shrink([[0, 2], [0, 3]]), t => t.shrink([null, null]),
      t => t.shrinkTo(null, 3), t => t.padTo(null, 3, {value: 5}),
      t => t.flip([]), t => t.getitem(), t => t.getitem({step: 1})]) assert(run(t) === t)
    const row = new Tensor([[1, 2, 3]])
    assert(row.flip(0) === row)
    assertClose(await t.toArrayAsync(), [0, 1, 2, 3, 4, 5])
  })

  await test('movement helpers pad shrink to values and graphs', async () => {
    const t = new Tensor([[0, 1, 2], [3, 4, 5]])
    for (const value of [0, -1, true, 1.5]) {
      const y = t.padTo([3, 5], {value})
      const expected = t.pad([[0, 1], [0, 2]], 'constant', value)
      assert(y.uop.key === expected.uop.key)
      assertClose(await y.toArrayAsync(), await expected.toArrayAsync())
    }
    assertClose(await t.shrinkTo(null, 2).toArrayAsync(), [0, 1, 3, 4])
    assertClose(await t.shrinkTo([1, 2]).toArrayAsync(), [0, 1])
    assertClose(await Tensor.empty(0, 3).padTo(2, 3, {value: 7}).toArrayAsync(), [7, 7, 7, 7, 7, 7])
  })

  await test('movement helpers reject invalid dimensions', async () => {
    const t = Tensor.empty(2, 3)
    for (const run of [t => t.shrink([null]), t => t.shrink([null, null, null]),
      t => t.shrinkTo(1), t => t.shrinkTo(1, 2, 3),
      t => t.padTo(3), t => t.padTo(3, 4, 5), t => t.padTo(1, 3)]) {
      let error
      try { run(t) } catch (e) { error = e }
      assert(error instanceof Error, 'invalid shape must reject')
    }
  })

  await test('reshape', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6]).reshape(2, 3)
    assertShape(t.shape, [2, 3])
    assertClose(await t.toArray(), [1, 2, 3, 4, 5, 6])
  })

  await test('reshape inference validates cardinality', async () => {
    assertShape(Tensor.empty(6).reshape(2, -1).shape, [2, 3])
    assertShape(Tensor.empty(0).reshape(-1, 3).shape, [0, 3])
    assertShape(Tensor.empty(0).reshape(1, 0).shape, [1, 0])
    assertShape(Tensor.empty(2, 3).reshape(null, 3).shape, [2, 3])

    for (const [shape, target, message] of [
      [[3072], [-1, 3073], 'size mismatch'],
      [[5], [2, -1], 'size mismatch'],
      [[6], [-1, -1], 'only one dimension can be inferred'],
      [[0], [0, -1], 'division by zero']
    ]) {
      let error = null
      try { Tensor.empty(...shape).reshape(...target) } catch (e) { error = e }
      assert(error && error.message.includes(message), `expected ${message}, got ${error && error.message}`)
    }
  })

  await test('flip', async () => {
    const t = new Tensor([1, 2, 3])
    assertClose(await t.flip(0).toArray(), [3, 2, 1])
  })

  await test('permute', async () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6]])  // [2,3]
    const p = t.permute(1, 0)  // [3,2]
    assertShape(p.shape, [3, 2])
    assertClose(await p.toArray(), [1, 4, 2, 5, 3, 6])
  })

  await test('expand negative and null keep original dim like tinygrad', async () => {
    const x = Tensor.arange(2, { dtype: 'int32' }).reshape(2, 1, 1, 1)
    const y = x.expand(-1, 3, 4, null)
    assertShape(y.shape, [2, 3, 4, 1])
    assertClose(Array.from(await y.toArray()).slice(0, 4), [0, 0, 0, 0])
    assertClose(Array.from(await y.toArray()).slice(12, 16), [1, 1, 1, 1])

    const img = Tensor.arange(2 * 3 * 34 * 34).reshape(2, 3, 34, 34)
    const lowX = Tensor.randint(2, { low: 0, high: 2 }).reshape(2, 1, 1, 1)
    const idxX = Tensor.arange(32, { dtype: 'int32' }).reshape(1, 1, 1, 32)
    const cropIdx = lowX.add(idxX).expand(-1, 3, img.shape[2], -1)
    assertShape(cropIdx.shape, [2, 3, 34, 32])
    assertShape(img.gather(-1, cropIdx).shape, [2, 3, 34, 32])
  })

  await test('numeric boundary: round long values once to float32', async () => {
    // Keep inputs as BigInts so JavaScript does not round them before the cast.
    const data = BigInt64Array.of(-6442451201n, 72057598332895233n)
    const x = new Tensor(data, {dtype: 'int64'})
    assertClose(await x.cast('float32').toArray(), [-6442451456, 72057602627862528], 0)
    const unsigned = BigUint64Array.of(33554435n, 140737513521151n, (1n << 63n) + (1n << 39n) + 1n)
    const y = new Tensor(unsigned, {dtype: 'uint64'})
    assertClose(await y.cast('float32').toArray(), [33554436, 140737505132544, 2**63 + 2**40], 0)
  })

  await test('numeric boundary: weak assignment after broadcasting', async () => {
    const rhs = new Tensor([5, 6], {dtype: 'int32'}).add(Tensor.arange(2)).eq(7)
      .where(0, 1).pad([[1, 0]])
    assert(rhs.dtype === 'weakint', rhs.dtype)
    const target = new Tensor(new Int32Array(6), {dtype: 'int32'}).reshape(2, 3)
    target.assign(rhs)
    assertClose(await target.toArray(), [0, 1, 0, 0, 1, 0], 0)
    let message
    try { target.assign(rhs.cast('float32')) } catch (e) { message = e.message }
    assert(message && message.includes('assign dtype mismatch'), 'accepted a strong dtype mismatch')
  })

  await test('numeric boundary: negative zero in integer expressions', async () => {
    const values = new Tensor([0, 1, 2].map(i => -i))
    const x = new Tensor([2, 4, 6])
    const i = 0
    assert(values.dtype === 'int32', values.dtype)
    assert(new Tensor(-i).dtype === 'weakint', 'scalar -0 must stay weakint')
    assert(Tensor.full([2], -i).dtype === 'int32', 'full inferred a float')
    const sum = x.add(-i)
    assert(sum.dtype === 'int32', sum.dtype)
    assertClose(await sum.toArray(), [2, 4, 6], 0)
    assertClose(await x.gather(0, new Tensor([-i, 1])).toArray(), [2, 4], 0)
    const selection = x.lt(4).where(-i, 1)
    assert(selection.dtype === 'weakint', selection.dtype)
    assertClose(await selection.toArray(), [0, 1, 1], 0)
  })

  await test('numeric boundary: signed zero fills', async () => {
    const x = new Tensor(Float32Array.of(-0, 2, 3, 4))
    const cond = Tensor.arange(4).lt(2)
    for (const [result, expected] of [
      [x.pad([[1, 1]], 'constant', -0), [-0, -0, 2, 3, 4, -0]],
      [x.padTo(5, {value: -0}), [-0, 2, 3, 4, -0]],
      [cond.where(x, -0), [-0, 2, -0, -0]],
      [cond.where(-0, x), [-0, -0, 3, 4]],
      [cond.where(x, 0), [-0, 2, 0, 0]],
      [cond.where(-0, 1.5), [-0, -0, 1.5, 1.5]],
      [cond.where(1.5, -0), [1.5, 1.5, -0, -0]],
      [Tensor.full([2], -0, {dtype: 'float32'}), [-0, -0]],
      [new Tensor([-0, 1], {dtype: 'float32'}), [-0, 1]],
      [new Tensor([-0, 1.5]), [-0, 1.5]],
      [x.constLike(-0), [-0, -0, -0, -0]],
      [cond.constLike(-0, 'float32'), [-0, -0, -0, -0]]
    ]) {
      const actual = await result.toArray()
      assertClose(actual, expected, 0)
      const signs = a => Array.from(a, v => Object.is(v, -0) ? '-0' : String(v)).join(',')
      assert(actual.every((v, i) => Object.is(v, expected[i])), `[${signs(actual)}] vs [${signs(expected)}]`)
    }
  })

  await test('pad', async () => {
    const t = new Tensor([1, 2, 3])
    const p = t.pad([[1, 1]])
    assertShape(p.shape, [5])
    assertClose(await p.toArray(), [0, 1, 2, 3, 0])

    const x = Tensor.arange(9, { dtype: 'float32' }).reshape(1, 1, 3, 3)
    const flat = x.pad([1, 0, 0, 1])
    assertShape(flat.shape, [1, 1, 4, 4])
    assertClose(await flat.toArray(), [0, 0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 0, 0, 0])

    const moved = Tensor.arange(12).reshape(3, 4).pad([[-1, 2], [1, -1]])
    assertShape(moved.shape, [4, 4])
    assertClose(await moved.toArray(), [0, 4, 5, 6, 0, 8, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0])

    const promoted = new Tensor([1, 2], { dtype: 'int32' }).pad([[1, 1]], 'constant', 5.5)
    assert(promoted.dtype === 'weakfloat', `expected weakfloat, got ${promoted.dtype}`)
    assertClose(await promoted.toArray(), [5.5, 1, 2, 5.5])
    const boolFill = new Tensor([1, 2], { dtype: 'int32' }).pad([[1, 1]], 'constant', true)
    assert(boolFill.dtype === 'int32', `expected int32, got ${boolFill.dtype}`)
    assertClose(await boolFill.toArray(), [1, 1, 2, 1])
  })

  await test('pad readback preserves non-float dtype', async () => {
    const p = new Tensor([1, 2, 3], { dtype: 'int32' }).pad([[1, 1]])
    assert(p.dtype === 'int32', `expected int32, got ${p.dtype}`)
    const arr = await p.toArray()
    assert(arr.constructor.name === 'Int32Array', `expected Int32Array, got ${arr.constructor.name}`)
    assertClose(arr, [0, 1, 2, 3, 0])
  })

  await test('pad readback preserves byte dtype', async () => {
    const p = new Tensor([1, 0, 1], { dtype: 'uint8' }).pad([[1, 1]])
    assert(p.dtype === 'uint8', `expected uint8, got ${p.dtype}`)
    const arr = await p.toArray()
    assert(arr instanceof Uint8Array, `expected Uint8Array-compatible view, got ${arr.constructor.name}`)
    assertClose(arr, [0, 1, 0, 1, 0])
  })

  await test('pinned selection fixed and dynamic masks', async () => {
    const x = new Tensor([[1, 0, 3], [4, 5, 0]], {dtype:'float32'})
    const mask = new Tensor([true, false, true], {dtype:'bool'})
    assertClose(await x.maskedSelect(mask, 5, -0.5).toArray(), [1, 3, 4, 0, -0.5])
    assertClose(await x.masked_select(mask, 2).toArray(), [1, 3])
    assertClose(await x.nonzero(5, -1).toArray(), [0, 0, 0, 2, 1, 0, 1, 1, -1, -1])
    assertClose(await (await x.maskedSelectAsync(mask)).toArray(), [1, 3, 4, 0])
    assertClose(await (await x.nonzeroAsync()).toArray(), [0, 0, 0, 2, 1, 0, 1, 1])
    if (pg.device !== 'webgpu') assertClose(await x.maskedSelect(mask).toArray(), [1, 3, 4, 0])
  })

  await test('pinned selection multinomial draws', isolatedRuntime(async rt => {
    const x = new rt.Tensor([[1, 0, 3], [0, 5, 1]], {dtype:'float32'})
    rt.Tensor.manualSeed(42)
    assertClose(await x.multinomial(2, true).toArrayAsync(), [2, 2, 1, 1])
    rt.Tensor.manualSeed(42)
    assertClose(await x.multinomial(2).toArrayAsync(), [2, 0, 1, 2])
  }))

  await test('gather matches tinygrad probe', async () => {
    const t = new Tensor([[1, 2], [3, 4]])
    const idx = new Tensor(new Int32Array([0, 0, 1, 0]), { dtype: 'int32' }).reshape(2, 2)
    const out = t.gather(1, idx)
    assertShape(out.shape, [2, 2])
    assertClose(await out.toArray(), [1, 1, 4, 3])
    const x3 = Tensor.arange(24).reshape(2, 3, 4)
    const idx3 = new Tensor(new Int32Array([0, 2, 1, 0, 2, 1, 0, 2]), { dtype: 'int32' }).reshape(2, 2, 2)
    const out3 = x3.gather(1, idx3)
    assertShape(out3.shape, [2, 2, 2])
    assertClose(await out3.toArray(), [0, 9, 4, 1, 20, 17, 12, 21])
  })

  await test('large gather single kernel and signed zero', isolatedRuntime(async rt => {
    const { Tensor } = rt
    for (const n of [32767, 32768, 32771, 38178]) {
      const data = Float32Array.from({length: n}, (_, i) => i)
      data[0] = -0
      const indices = Int32Array.from({length: n}, (_, i) => i)
      indices[n - 1] = 0
      const source = await new Tensor(data).realizeAsync()
      const index = await new Tensor(indices, {dtype: 'int32'}).realizeAsync()
      try {
        for (const operation of ['getitem', 'gather']) {
          const out = operation === 'getitem' ? source.getitem(index) : source.gather(0, index)
          try {
            const before = rt.stats().coreStats.kernelCount
            const actual = await out.toArrayAsync()
            assertClose(actual, Array.from(indices, i => data[i]), 0)
            assert(Object.is(actual[0], -0) && Object.is(actual[n - 1], -0), 'selected negative zero lost')
            assert(rt.stats().coreStats.kernelCount - before === 1, 'gather retained a partial-sum kernel')
          } finally { out.dispose() }
        }
      } finally { source.dispose(); index.dispose() }
    }
  }))

  await test('large gather fused reciprocal observes signed zero', isolatedRuntime(async rt => {
    const { Tensor } = rt
    const data = new Float32Array(38178)
    data[1] = -0
    const source = await new Tensor(data).realizeAsync()
    const index = await new Tensor(new Int32Array([1, 0, data.length]), {dtype: 'int32'}).realizeAsync()
    const selected = source.gather(0, index)
    const out = selected.reciprocal()
    try {
      const before = rt.stats().coreStats.kernelCount
      const result = await out.toArrayAsync()
      assert(result[0] === -Infinity && result[1] === Infinity && result[2] === Infinity,
             'reciprocal must distinguish selected -0 from +0 and out-of-bounds zero')
      assert(rt.stats().coreStats.kernelCount - before === 1, 'gather reciprocal did not fuse')
    } finally { out.dispose(); selected.dispose(); source.dispose(); index.dispose() }
  }))

  await test('large gather NaN bits match unsplit read', isolatedRuntime(async rt => {
    const { Tensor } = rt
    const index = await new Tensor(new Int32Array([0, 1, 2]), {dtype: 'int32'}).realizeAsync()
    try {
      for (const operation of ['getitem', 'gather']) {
        const results = []
        for (const n of [16, 38178]) {
          const bits = new Uint32Array(n)
          bits.set([0x7f800001, 0x7fc01234, 0xffc01234])
          const source = await new Tensor(new Float32Array(bits.buffer)).realizeAsync()
          const selected = operation === 'getitem' ? source.getitem(index) : source.gather(0, index)
          const out = selected.bitcast('uint32')
          try { results.push(await out.toArrayAsync()) }
          finally { out.dispose(); selected.dispose(); source.dispose() }
        }
        assertClose(results[1], results[0], 0)
      }
    } finally { index.dispose() }
  }))

  await test('large computed gather fuses downstream arithmetic', isolatedRuntime(async rt => {
    const { Tensor } = rt
    const data = Float32Array.from({length: 38178}, (_, i) => i)
    const source = await new Tensor(data).realizeAsync()
    const index = await new Tensor(new Int32Array([0, 5, 38177, 38178]), {dtype: 'int32'}).realizeAsync()
    const computed = source.add(3).mul(2)
    const out = computed.gather(0, index).mul(3).sub(1)
    try {
      const before = rt.stats().coreStats.kernelCount
      assertClose(await out.toArrayAsync(), [17, 47, 229079, -1], 0)
      assert(rt.stats().coreStats.kernelCount - before === 1, 'computed gather did not fuse')
    } finally { out.dispose(); computed.dispose(); index.dispose(); source.dispose() }
  }))

  await test('large gather split reduction', async () => {
    for (const n of [32767, 32768, 60000, 150000]) {
      const data = Float32Array.from({ length: n }, (_, i) => i % 113 - 57)
      const indices = Int32Array.from({ length: 4096 }, (_, i) => (i * 37) % n)
      indices.set([0, n - 1, Math.floor(n / 2), n - 1])
      const source = new Tensor(data), index = new Tensor(indices, { dtype: 'int32' })
      const out = source.gather(0, index)
      try { assertClose(await out.toArray(), Array.from(indices, i => data[i])) }
      finally { out.dispose(); index.dispose(); source.dispose() }
    }
  })

  await test('oneHot matches tinygrad probe', async () => {
    const out = new Tensor(new Int32Array([0, 2, 1]), { dtype: 'int32' }).oneHot(4)
    assertShape(out.shape, [3, 4])
    assert(out.dtype === 'weakint', `expected weakint, got ${out.dtype}`)
    assertClose(await out.toArray(), [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0])
  })

  await test('tensor row indexing matches tinygrad probe', async () => {
    const idx = new Tensor(new Int32Array([-1, 0, 2]), { dtype: 'int32' })
    const out = Tensor.arange(12).reshape(3, 4).getitem(idx)
    assertShape(out.shape, [3, 4])
    assertClose(await out.toArray(), [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11])
  })

  await test('squeeze and integer indexing preserve scalar rank', async () => {
    const scalar = new Tensor(7)
    assert(scalar.squeeze() === scalar, 'scalar squeeze must be a no-op')
    assertShape(Tensor.empty([1]).squeeze(0).shape, [])
    assertShape(Tensor.empty([1, 1]).squeeze().shape, [])
    assertShape(Tensor.empty([2, 1]).squeeze(1).shape, [2])

    const indexed = Tensor.arange(2, { dtype: 'int32' }).getitem(0)
    assertShape(indexed.shape, [])
    assert(indexed.uop.op === pg._core.ops.RESHAPE, 'integer index must collapse to RESHAPE')
    assertClose(await indexed.toArray(), [0])
  })

  await test('basic indices use one shrink before dimension collapse', async () => {
    const base = Tensor.zeros(2, 1, 8, 1, 4).contiguous()
    await base.realize()
    const indexed = base.getitem(0, [0, 1], [0, 3], [0, 1], [0, 4])
    assertShape(indexed.shape, [1, 3, 1, 4])
    assert(indexed.uop.op === pg._core.ops.RESHAPE, 'basic index root must be RESHAPE')
    assert(indexed.uop.src[0].op === pg._core.ops.SHRINK, 'aggregate SHRINK must precede collapse')
    assert(countGraphOp(indexed.uop, pg._core.ops.SHRINK) === 1, 'basic indexing must emit one SHRINK')
    assertClose(await indexed.toArray(), new Array(12).fill(0))

    const injected = base.getitem(0, null, [0, 1], [1, 4], [0, 1], [0, 4])
    assertShape(injected.shape, [1, 1, 3, 1, 4])
    assert(injected.uop.op === pg._core.ops.SHRINK, 'identity final reshape must be elided')
  })

  await test('scatter matches tinygrad probe', async () => {
    const base = Tensor.zeros(3, 5)
    const idx0 = new Tensor(new Int32Array([0, 1, 2, 0]), { dtype: 'int32' }).reshape(1, 4)
    const src0 = new Tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], { dtype: 'float32' }).reshape(2, 5)
    assertClose(await base.scatter(0, idx0, src0).toArray(), [1, 0, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0])

    const idx1 = new Tensor(new Int32Array([0, 1, 2, 0, 1, 4, 2, 3, 4]), { dtype: 'int32' }).reshape(3, 3)
    const src1 = new Tensor([1, 2, 3, 6, 7, 8, 9, 10, 11], { dtype: 'float32' }).reshape(3, 3)
    assertClose(await base.scatter(1, idx1, src1).toArray(), [1, 2, 3, 0, 0, 6, 7, 0, 0, 8, 0, 0, 9, 10, 11])

    const dupIdx = new Tensor(new Int32Array([1, 1, 2]), { dtype: 'int32' }).reshape(1, 3)
    const dupSrc = new Tensor([7, 9, 8]).reshape(1, 3)
    assertClose(await new Tensor([[0, 0, 0, 0]]).scatter(1, dupIdx, dupSrc).toArray(), [0, 9, 8, 0])

    const scalarIdx = new Tensor(new Int32Array([2, 3]), { dtype: 'int32' }).reshape(2, 1)
    const floatBase = Tensor.full([2, 4], 2, { dtype: 'float32' })
    assertClose(await floatBase.scatter(1, scalarIdx, 1.23, 'add').toArray(), [2, 2, 3.23, 2, 2, 2, 2, 3.23])
    assertClose(await floatBase.scatter(1, scalarIdx, 1.23, 'multiply').toArray(), [2, 2, 2.46, 2, 2, 2, 2, 2.46])

    let threw = false
    try { base.scatter(1, idx1, src1, 'sum') } catch (e) { threw = true }
    assert(threw, 'expected invalid scatter reduce string to throw')
    threw = false
    try { base.scatter(1, idx1, src1, 'add') } catch (e) { threw = true }
    assert(threw, 'expected tensor src with scatter reduce arg to throw')
  })

  await test('scatterReduce matches tinygrad probe', async () => {
    const base = new Tensor([[1, 2, 3, 4, 5]], { dtype: 'float32' })
    const idx = new Tensor(new Int32Array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4]), { dtype: 'int32' }).reshape(1, 10)
    const src = new Tensor([[1, 6, 2, 7, 3, 8, 4, 9, 5, 10]], { dtype: 'float32' })
    assertClose(await base.scatterReduce(1, idx, src, 'sum').toArray(), [8, 11, 14, 17, 20])
    assertClose(await base.scatter_reduce(1, idx, src, 'prod').toArray(), [6, 28, 72, 144, 250])
    assertClose(await base.scatterReduce(1, idx, src, 'mean', false).toArray(), [3.5, 4.5, 5.5, 6.5, 7.5])
    const extremeBase = new Tensor([[-10, 20, 0, 5, 10]], { dtype: 'float32' })
    assertClose(await extremeBase.scatterReduce(1, idx, src, 'amax').toArray(), [6, 20, 8, 9, 10])
    assertClose(await extremeBase.scatterReduce(1, idx, src, 'amin').toArray(), [-10, 2, 0, 4, 5])
    let threw = false
    try { base.scatterReduce(1, idx, src, 'max') } catch (e) { threw = true }
    assert(threw, 'expected invalid scatterReduce reduction to throw')
  })

  await test('scatterReduce preserves missing lanes and duplicate indices on both axes', async () => {
    // Pinned mixin/op.py:scatter_reduce; the no-hit mask uses bool storage.
    for (const n of [3, 5, 9]) {
      const m = 2 * (n - 1)
      for (const axis of [0, 1]) {
        const at = (c, i, width) => axis === 0 ? i * 2 + c : c * width + i
        const baseData = new Array(2 * n)
        const indexData = new Int32Array(2 * m)
        const sourceData = new Array(2 * m)
        for (let c = 0; c < 2; c++) {
          for (let i = 0; i < n; i++) baseData[at(c, i, n)] = c === 0 ? i + 1 : -i - 1
          for (let j = 0; j < m; j++) {
            indexData[at(c, j, m)] = Math.floor(j / 2)
            sourceData[at(c, j, m)] = (j % 2 === 0 ? -2 : 3) + c
          }
        }
        const base = new Tensor(baseData, { dtype: 'float32' }).reshape(axis === 0 ? [n, 2] : [2, n])
        const idx = new Tensor(indexData, { dtype: 'int32' }).reshape(axis === 0 ? [m, 2] : [2, m])
        const src = new Tensor(sourceData, { dtype: 'float32' }).reshape(axis === 0 ? [m, 2] : [2, m])
        for (const includeSelf of [false, true]) {
          for (const reduction of ['sum', 'prod', 'mean', 'amax', 'amin']) {
            const expected = baseData.slice()
            for (let c = 0; c < 2; c++) {
              for (let i = 0; i < n - 1; i++) {
                const values = [-2 + c, 3 + c]
                if (includeSelf) values.unshift(baseData[at(c, i, n)])
                expected[at(c, i, n)] = reduction === 'prod' ? values.reduce((a, b) => a * b, 1)
                  : reduction === 'amax' ? Math.max(...values)
                    : reduction === 'amin' ? Math.min(...values)
                      : values.reduce((a, b) => a + b, 0) / (reduction === 'mean' ? values.length : 1)
              }
            }
            const result = base.scatterReduce(axis, idx, src, reduction, includeSelf)
            try {
              assertClose(await result.toArray(), expected)
            } catch (err) {
              throw new Error(`n=${n} axis=${axis} ${reduction} includeSelf=${includeSelf}: ${err.message}`)
            } finally {
              result.dispose()
            }
          }
        }
        base.dispose()
        idx.dispose()
        src.dispose()
      }
    }
  })

  await test('packed storage reductions preserve small integer and bool values', async () => {
    // Wide reductions cover packed storage and odd-length tails.
    for (const n of [257, 1024]) {
      for (const dtype of ['bool', 'int8', 'uint8', 'int16', 'uint16', 'float32']) {
        const values = Array.from({ length: n }, (_, i) => dtype === 'bool' ? i % 2
          : dtype === 'int8' ? i % 121 - 60 : dtype === 'uint8' ? i % 251
            : dtype === 'int16' ? (i * 173) % 60001 - 30000
              : dtype === 'uint16' ? (i * 173) % 65536 : i % 121 - 60)
        const input = new Tensor(values, { dtype })
        const hi = input.max()
        assertClose(await hi.toArray(), [Math.max(...values)])
        hi.dispose()
        input.dispose()
      }
    }
  })

  await test('scatter construction bypasses frontend substitution', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const base = new Tensor([[1, 2, 3, 4, 5]])
      const idx = new Tensor(new Int32Array([0, 1, 1, 3, 4]), { dtype: 'int32' }).reshape(1, 5)
      const src = new Tensor([[6, 7, 8, 9, 10]])
      assertClose(await base.scatter(1, idx, src).toArray(), [6, 8, 3, 9, 10])
      assertClose(await base.scatterReduce(1, idx, src, 'sum').toArray(), [7, 17, 3, 13, 15])
  })

  // -- Step slicing --
  console.log('\n-- Step slicing --')

  await test('step2 1d', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6, 7, 8])
    const r = t.getitem({ start: 0, stop: 8, step: 2 })
    assertShape(r.shape, [4])
    assertClose(await r.toArray(), [1, 3, 5, 7])
  })

  await test('step3 1d', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
    const r = t.getitem({ start: 0, stop: 9, step: 3 })
    assertShape(r.shape, [3])
    assertClose(await r.toArray(), [1, 4, 7])
  })

  await test('step2 with start stop', async () => {
    const t = new Tensor([0, 1, 2, 3, 4, 5, 6, 7])
    const r = t.getitem({ start: 1, stop: 7, step: 2 })
    assertShape(r.shape, [3])
    assertClose(await r.toArray(), [1, 3, 5])
  })

  await test('step non-divisible', async () => {
    const t = new Tensor([0, 1, 2, 3, 4, 5, 6])
    const r = t.getitem({ start: 0, stop: 7, step: 3 })
    assertShape(r.shape, [3])
    assertClose(await r.toArray(), [0, 3, 6])
  })

  await test('negative step (reverse)', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6])
    const r = t.getitem({ step: -1 })
    assertClose(await r.toArray(), [6, 5, 4, 3, 2, 1])
  })

  await test('negative step2', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6])
    const r = t.getitem({ step: -2 })
    assertShape(r.shape, [3])
    assertClose(await r.toArray(), [6, 4, 2])
  })

  await test('step 2d axis0', async () => {
    const t = new Tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    const r = t.getitem({ start: 0, stop: 4, step: 2 })
    assertShape(r.shape, [2, 3])
    assertClose(await r.toArray(), [0, 1, 2, 6, 7, 8])
  })

  await test('step 2d both axes', async () => {
    const t = new Tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]])
    const r = t.getitem({ start: 0, stop: 4, step: 2 }, { start: 0, stop: 4, step: 2 })
    assertShape(r.shape, [2, 2])
    assertClose(await r.toArray(), [0, 2, 8, 10])
  })

  // -- Cast --
  console.log('\n-- Cast --')

  await testIf(supportsF64, 'cast float32 to float64', async () => {
    const t = new Tensor([1, 2, 3])
    const r = t.cast('float64')
    assert(r.dtype === 'float64', `expected float64, got ${r.dtype}`)
    const arr = await r.toArray()
    console.log('DEBUG cast f32->f64', Array.from(arr))
    assertClose(arr, [1, 2, 3])
  })

  await testIf(supportsF64, 'cast float64 to float32', async () => {
    const t = new Tensor([1.5, 2.5, 3.5], { dtype: 'float64' })
    const r = t.cast('float32')
    assert(r.dtype === 'float32', `expected float32, got ${r.dtype}`)
    const arr = await r.toArray()
    console.log('DEBUG cast f64->f32', Array.from(arr))
    assertClose(arr, [1.5, 2.5, 3.5])
  })

  await test('cast no-op same dtype', async () => {
    const t = new Tensor([1, 2, 3], { dtype: 'float32' })
    const r = t.cast('float32')
    assert(r === t, 'same dtype should return self')
    assertClose(await r.toArray(), [1, 2, 3])
  })

  await test('owned identity C return survives JS adoption', async () => {
    const t = new Tensor([1, 2], { dtype: 'float32', device: 'cpu' })
    t._adoptCoreTensor(t._coreToDevice('cpu'))
    assertClose(await t.toArray(), [1, 2])
  })

  await test('cast and bitcast store exact physical roots', async () => {
    const source = Tensor.arange(4, { dtype: 'uint32' })
    const casted = source.cast('uint64')
    const bitcasted = source.bitcast('float32')

    assert(casted.uopLogical.op === pg._core.ops.CAST, 'cast logical root must be CAST')
    assert(casted.uopPhysical.op === pg._core.ops.CAST, 'cast physical root must be CAST')
    assert(casted.uopLogical.src[0].key === source.uopLogical.key, 'cast logical source mismatch')
    assert(casted.uopPhysical.src[0].key === source.uopPhysical.key, 'cast physical source mismatch')
    assert(bitcasted.uopLogical.op === pg._core.ops.BITCAST, 'bitcast logical root must be BITCAST')
    assert(bitcasted.uopPhysical.op === pg._core.ops.BITCAST, 'bitcast physical root must be BITCAST')
    assert(bitcasted.uopLogical.src[0].key === source.uopLogical.key, 'bitcast logical source mismatch')
    assert(bitcasted.uopPhysical.src[0].key === source.uopPhysical.key, 'bitcast physical source mismatch')
  })

  await test('unequal-width bitcast matches pinned lane order', async () => {
    const wide = Tensor.full([8], 1, { dtype: 'uint8' }).bitcast('uint32')
    const narrow = Tensor.full([2], 1, { dtype: 'uint32' }).bitcast('uint8')
    assert(wide.shape.length === 1 && wide.shape[0] === 2, 'wide bitcast shape mismatch')
    assert(narrow.shape.length === 1 && narrow.shape[0] === 8, 'narrow bitcast shape mismatch')
    assertClose(await wide.toArray(), [0x01010101, 0x01010101], 0)
    assertClose(await narrow.toArray(), [1, 0, 0, 0, 1, 0, 0, 0], 0)
    let invalid = null
    try { Tensor.empty([3], { dtype: 'uint8' }).bitcast('uint32') } catch (err) { invalid = err }
    assert(invalid && /unsupported size in bitcast/.test(invalid.message),
      'statically non-divisible bitcast must fail in the C Tensor boundary')
    let weak = null
    try { Tensor.full([1], 1.5, { buffer: false }).bitcast('uint32') } catch (err) { weak = err }
    assert(weak && /bitcast requires concrete dtypes/.test(weak.message),
      'weak bitcast must fail at the Tensor API boundary')
  })

  for (const mode of ['plain', 'reshape', 'shrink', 'aligned-shrink', 'detach', 'nested', 'repeated']) {
    await test(`bitcast view assign matches current tinygrad: ${mode}`, async () => {
      const initial = mode === 'aligned-shrink' ? Array(64).fill(1).concat([2, 3, 4]) : [1, 2, 3, 4]
      const a = new Tensor(initial, { dtype: 'float32' })
      await a.realize()
      let view = a.bitcast('uint32')
      let values = new Uint32Array([0x40800000, 0x40400000, 0x40000000, 0x3f800000])
      let expected = [4, 3, 2, 1]
      if (mode === 'reshape') view = view.reshape(2, 2)
      if (mode === 'shrink') {
        view = a.shrink([[1, 3]]).bitcast('uint32')
        values = values.slice(1, 3)
        expected = [1, 3, 2, 4]
      }
      if (mode === 'aligned-shrink') {
        view = a.shrink([[64, 66]]).bitcast('uint32')
        values = values.slice(1, 3)
        expected = Array(64).fill(1).concat([3, 2, 4])
      }
      if (mode === 'detach') view = view.detach()
      if (mode === 'nested') {
        view = view.bitcast('int32')
        values = new Int32Array(values.buffer)
      }
      view.assign(new Tensor(values).reshape(view.shape))
      // The upstream partial STORE writes through the full buffer's index.
      // Even the four-byte offset needs no unaligned WebGPU binding.
      await view.realize()
      assertClose(await a.toArray(), expected, 0)
      if (mode === 'repeated') {
        view = a.bitcast('uint32')
        view.assign(new Tensor(new Uint32Array(4).fill(0x40000000)))
        await view.realize()
        assertClose(await a.toArray(), [2, 2, 2, 2], 0)
      }
    })
  }

  await testIf(supportsF16, 'half and double convenience', async () => {
    const t = new Tensor([1, 2, 3])
    const h = t.half()
    assert(h.dtype === 'float16', `expected float16, got ${h.dtype}`)
    assertClose(await h.toArray(), [1, 2, 3])
    if (supportsF64) {
      const d = t.double()
      assert(d.dtype === 'float64', `expected float64, got ${d.dtype}`)
      assertClose(await d.toArray(), [1, 2, 3])
    }
  })

  await testIf(supportsF64, 'cast then compute', async () => {
    const t = new Tensor([1, 2, 3]).cast('float64')
    const r = t.add(new Tensor([10, 20, 30], { dtype: 'float64' }))
    assertClose(await r.toArray(), [11, 22, 33])
  })

  // -- Triu/Tril --
  console.log('\n-- Triu/Tril --')

  await test('triu 2d', async () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    const r = t.triu()
    const arr = await r.toArray()
    console.log('DEBUG triu', Array.from(arr))
    assertClose(arr, [1, 2, 3, 0, 5, 6, 0, 0, 9])
  })

  await test('tril 2d', async () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    const r = t.tril()
    const arr = await r.toArray()
    console.log('DEBUG tril', Array.from(arr))
    assertClose(arr, [1, 0, 0, 4, 5, 0, 7, 8, 9])
  })

  await test('triu with diagonal', async () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    const r = t.triu(1)
    const arr = await r.toArray()
    console.log('DEBUG triu diag', Array.from(arr))
    assertClose(arr, [0, 2, 3, 0, 0, 6, 0, 0, 0])
  })

  await test('triu/tril batched last two dims', async () => {
    const data = [
      [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
      [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
    ]
    const t = new Tensor(data)
    const upper = t.triu()
    const lower = t.tril(1)
    assertShape(upper.shape, [2, 3, 3])
    assertShape(lower.shape, [2, 3, 3])
    assertClose(await upper.toArray(), [1, 2, 3, 0, 5, 6, 0, 0, 9, 10, 11, 12, 0, 14, 15, 0, 0, 18])
    assertClose(await lower.toArray(), [1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 11, 0, 13, 14, 15, 16, 17, 18])

    const z = Tensor.zeros(5, 0, 3)
    assertShape(z.triu().shape, [5, 0, 3])
    assertShape(z.tril().shape, [5, 0, 3])
    assertClose(await z.triu().toArray(), [])
  })

  await test('triu/tril use pinned composition without substitution', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const x = new Tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8]
      ])
      const upper = x.triu(-1)
      const lower = x.tril(1)
      const expectedUpper = Tensor._tri(2, 4, -1, x.device).where(x, x.constLike(0))
      const expectedLower = Tensor._tri(2, 4, 2, x.device).where(x.constLike(0), x)
      assert(upper.uop.key === expectedUpper.uop.key, 'triu physical graph differs')
      assert(lower.uop.key === expectedLower.uop.key, 'tril physical graph differs')
      assert(upper.uopLogical.key === expectedUpper.uopLogical.key, 'triu logical graph differs')
      assert(lower.uopLogical.key === expectedLower.uopLogical.key, 'tril logical graph differs')
      assertClose(await upper.toArray(), [1, 2, 3, 4, 5, 6, 7, 8])
      assertClose(await lower.toArray(), [1, 2, 0, 0, 5, 6, 7, 0])

      const moved = (await new Tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8]
      ], { device: 'cpu' }).realize()).to('cuda').to('cpu')
      assert(countGraphOp(moved.triu().uop, pg._core.ops.COPY) === 2,
        'triu lost moved occurrence')
      assert(countGraphOp(moved.tril().uop, pg._core.ops.COPY) === 2,
        'tril lost moved occurrence')
  })

  // -- Reduction --
  console.log('\n-- Reduction --')

  await test('linear vector and matrix match pinned semantics', async () => {
    const x = new Tensor(Float32Array.from({ length: 16 }, (_, i) => i / 7)).reshape(2, 2, 4)
    const vector = x.linear(
      new Tensor(new Float32Array([1, 2, 3, 4])),
      new Tensor(new Float32Array([0.5, 1, 1.5, 2]))
    )
    const matrixWeight = new Tensor(Float32Array.from({ length: 12 }, (_, i) => i / 11)).reshape(4, 3)
    const matrix = x.linear(matrixWeight, new Tensor(new Float32Array([0.25, -0.5, 0.75])))
    assertShape(vector.shape, [2, 2, 4])
    assertShape(matrix.shape, [2, 2, 3])
    assertClose(await vector.toArray(), [
      0.5, 1 + 2 / 7, 1.5 + 6 / 7, 2 + 12 / 7,
      4 / 7 + 0.5, 1 + 10 / 7, 1.5 + 18 / 7, 2 + 28 / 7,
      8 / 7 + 0.5, 1 + 18 / 7, 1.5 + 30 / 7, 2 + 44 / 7,
      12 / 7 + 0.5, 1 + 26 / 7, 1.5 + 42 / 7, 2 + 60 / 7,
    ])
    assertClose(await matrix.toArray(), [
      42 / 77 + 0.25, 48 / 77 - 0.5, 54 / 77 + 0.75,
      114 / 77 + 0.25, 136 / 77 - 0.5, 158 / 77 + 0.75,
      186 / 77 + 0.25, 224 / 77 - 0.5, 262 / 77 + 0.75,
      258 / 77 + 0.25, 312 / 77 - 0.5, 366 / 77 + 0.75,
    ])
  })

  await test('attention shared C dropout and rank-five GQA', async () => {
    const q = Tensor.arange(48).cast('float32').reshape(1, 2, 4, 2, 3).div(37)
    const k = Tensor.arange(36).cast('float32').reshape(1, 2, 2, 3, 3).div(29)
    const v = Tensor.arange(12).cast('float32').reshape(1, 2, 1, 3, 2).div(17)
    const oldTraining = Tensor.training
    try {
      let invalid = false
      try { q.scaledDotProductAttention(k, v, { dropout_p: NaN }) }
      catch (err) { invalid = /out of range/.test(String(err)) }
      assert(invalid, 'snake-case dropout probability must reject NaN')
      const empty = Tensor.zeros(2, 0).scaledDotProductAttention(Tensor.zeros(3, 0), Tensor.ones(3, 4))
      assertShape(empty.shape, [2, 4])
      assertClose(await empty.toArray(), Array(8).fill(NaN))
      empty.dispose()
      const active = q._rt._activeAsync
      q._rt._activeAsync++
      Tensor.training = true
      try {
        for (const call of [() => q.dropout(0.25), () => q.scaledDotProductAttention(k, v)]) {
          let rejected = false
          try { call() } catch (err) { rejected = /active async work/.test(String(err)) }
          assert(rejected, 'attention/dropout must not enter a suspended core')
        }
      } finally { q._rt._activeAsync = active }
      for (const [training, p] of [[false, 0.25], [true, 0.25], [true, 1]]) {
        Tensor.training = training
        Tensor.manual_seed(11)
        const actual = q.scaledDotProductAttention(k, v, { enableGqa: true, dropoutP: p })
        const nextActual = Tensor.rand(4)
        Tensor.manual_seed(11)
        const scores = q.matmul(k.repeatInterleave(2, -3).transpose(-2, -1), false, 'float32').div(Math.sqrt(3))
        let weights = scores.cast(q.dtype).softmax(-1)
        if (training) {
          weights = p === 1 ? weights.constLike(0) : Tensor.randLike(weights, { dtype: 'float32', contiguous: false })
            .ge(p).contiguous().where(weights, 0).div(1-p)
        }
        const expected = weights.matmul(v.repeatInterleave(4, -3))
        const nextExpected = Tensor.rand(4)
        assertShape(actual.shape, [1, 2, 4, 2, 2])
        assertClose(await actual.toArray(), await expected.toArray())
        assertClose(await nextActual.toArray(), await nextExpected.toArray(), 0)
        for (const t of [actual, expected, nextActual, nextExpected]) t.dispose()
      }
    } finally {
      Tensor.training = oldTraining
      for (const t of [q, k, v]) t.dispose()
    }
  })

  await test('attention primitives match pinned compositions', async () => {
    const x = new Tensor([[1, 2], [3, 4]], { dtype: 'float32' })
    const repeated = x.repeatInterleave(2, 1)
    const expectedRepeat = x.reshape(2, 2, 1).expand(2, 2, 2).reshape(2, 4)
    assert(repeated.uop.key === expectedRepeat.uop.key, 'repeatInterleave graph differs')
    assertClose(await repeated.toArray(), [1, 1, 2, 2, 3, 3, 4, 4])

    assert(x.dropout(0.25) === x, 'eval dropout must return self')
    let rangeError = false
    try { x.dropout(1.1) } catch (err) { rangeError = /out of range/.test(String(err)) }
    assert(rangeError, 'dropout must reject p outside [0,1]')
    Tensor.manual_seed(11); Tensor.training = true
    const dropped = x.dropout(0.25)
    Tensor.manual_seed(11)
    const expectedDropout = Tensor.randLike(x, { dtype: 'float32', contiguous: false })
      .ge(0.25).contiguous().where(x, 0).div(0.75)
    Tensor.training = false
    // Pinned manual_seed clears RNG state but allocates a fresh seed/counter
    // occurrence, so the reset graph is structurally equal but not the same
    // UOp identity. Exact topology is gated by dropout_stateful_rng in the
    // cross-engine canonical graph corpus.
    assert(dropped.uop.key !== expectedDropout.uop.key, 'reset RNG occurrences must remain distinct')
    assertClose(await dropped.toArray(), await expectedDropout.toArray())

    const q = new Tensor(Float32Array.from({ length: 12 }, (_, i) => i / 13)).reshape(1, 2, 2, 3)
    const k = new Tensor(Float32Array.from({ length: 12 }, (_, i) => (i - 4) / 11)).reshape(1, 2, 2, 3)
    const v = new Tensor(Float32Array.from({ length: 16 }, (_, i) => (i + 1) / 17)).reshape(1, 2, 2, 4)
    const causal = q.scaledDotProductAttention(k, v, { isCausal: true })
    const qk = q.matmul(k.transpose(-2, -1), false, 'float32').div(Math.sqrt(3))
    const mask = qk.cast('bool').constLike(true).tril().where(0, -Infinity)
    const expectedCausal = qk.add(mask).cast(q.dtype).softmax(-1).matmul(v)
    assert(causal.uop.key === expectedCausal.uop.key, 'causal attention graph differs')
    assertClose(await causal.toArray(), await expectedCausal.toArray())

    const qg = new Tensor(Float32Array.from({ length: 24 }, (_, i) => i / 19)).reshape(1, 4, 2, 3)
    const gqa = qg.scaledDotProductAttention(k, v, { enableGqa: true })
    assertShape(gqa.shape, [1, 4, 2, 4])
    assertClose(await gqa.toArray(), [
      0.17793298, 0.23675652, 0.29558003, 0.35440356,
      0.18231565, 0.24113917, 0.2999627, 0.35878623,
      0.18668212, 0.24550565, 0.3043292, 0.3631527,
      0.1910204, 0.24984394, 0.30866745, 0.36749098,
      0.66590714, 0.72473067, 0.7835542, 0.8423777,
      0.6701545, 0.7289781, 0.78780156, 0.84662515,
      0.67434025, 0.7331638, 0.7919873, 0.8508109,
      0.67845434, 0.73727787, 0.79610145, 0.8549249,
    ], 1e-5)
  })

  await test('permute resolves negative axes validates and preserves identity', async () => {
    const x = new Tensor(Float32Array.from({ length: 24 }, (_, i) => i)).reshape(2, 3, 4)
    const direct = x.permute(0, 2, 1)
    const negative = x.permute(0, -1, 1)
    assert(direct.uop.key === negative.uop.key, 'negative permute graph differs')
    const axes = direct.uop.src[1].src
    assert(axes.length === 3 && axes.every(axis => axis.op === pg._core.ops.CONST))
    assertShape(direct.shape, [2, 4, 3])
    assert(x.permute(0, 1, 2) === x, 'identity permute must return self')
    let invalid = false
    try { x.permute(0, 0, 1) } catch (err) { invalid = /not a valid permutation/.test(String(err)) }
    assert(invalid, 'duplicate permute axes must fail')
  })

  await test('sum all', async () => {
    const t = new Tensor([1, 2, 3])
    const v = await t.sum().item()
    assert(Math.abs(v - 6) < 1e-4, `Expected 6, got ${v}`)
  })

  await testIf(supportsF64, 'sum supports an explicit accumulation dtype', async () => {
    const x = new Tensor(new Float32Array([1.25, -2, 0.5, 3, 0.25, -1.5])).reshape(2, 3)
    const out = x.sum(1, false, 'float64')
    assert(out.dtype === 'float64', `expected float64, got ${out.dtype}`)
    assertClose(await out.toArray(), [-0.25, 1.75])
  })

  await test('sum axis', async () => {
    const t = new Tensor([[1, 2], [3, 4]])
    const s = t.sum(1)
    assertShape(s.shape, [2])
    assertClose(await s.toArray(), [3, 7])
  })

  await test('mean', async () => {
    const t = new Tensor([2, 4, 6])
    const v = await t.mean().item()
    assert(Math.abs(v - 4) < 1e-4, `Expected 4, got ${v}`)
  })

  await test('var matches backported expression without substitution', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const x = new Tensor([[1, 2, 4], [3, 5, 9]])
      const pinnedExpression = (axis, keepdim = false, correction = 1) => {
        const squares = x.sub(x.mean(axis, true)).square()
        const reducedShape = squares.sum(axis, true).shape
        const n = x.shape.filter((si, i) => si !== reducedShape[i]).reduce((a, b) => a * b, 1)
        // Upstream 34eabf657 accumulates the floating squares without
        // truncating them to the integer input dtype.
        const reduced = squares.sum(axis, keepdim)
        return reduced.div(Math.max(n - correction, 0)).cast('float32')
      }
      for (const [axis, keepdim, correction] of [
        [1, false, 1], [0, true, 0], [null, false, 1], [[0, 1], false, 1], [1, false, 3]
      ]) {
        const actual = x.var(axis, keepdim, correction)
        const expected = pinnedExpression(axis, keepdim, correction)
        assert(actual.uop.key === expected.uop.key, 'variance physical graph differs')
        assert(actual.uopLogical.key === expected.uopLogical.key, 'variance logical graph differs')
        const actualValues = await actual.toArray()
        const expectedValues = await expected.toArray()
        if (correction === 3) {
          assert(
            actualValues.length === expectedValues.length &&
            actualValues.every((value, i) => value === expectedValues[i]),
            'variance non-finite values differ'
          )
        } else {
          assertClose(actualValues, expectedValues)
        }
      }
  })

  await test('max', async () => {
    const t = new Tensor([[1, 5], [3, 2]])
    const m = t.max(1)
    assertClose(await m.toArray(), [5, 3])
  })

  await test('argmax matches tinygrad probe', async () => {
    const t = new Tensor([[1.2, 0.5, 1.2], [2.2, 1.9, 0.0]])
    assertClose(await t.argmax(1).toArray(), [0, 0])
    assertShape(t.argmax(1, true).shape, [2, 1])
    assertClose(await t.argmax(1, true).toArray(), [0, 0])
    const flat = await t.argmax().item()
    assert(flat === 3, `expected flattened argmax 3, got ${flat}`)
    const singleton = Tensor.arange(6, { dtype: 'float32' }).reshape(2, 1, 3)
    assertClose(await singleton.argmax(1).toArray(), [0, 0, 0, 0, 0, 0])
    const empty = Tensor.empty(2, 0, 3, { device: 'cpu' })
    assertClose(
      await empty.argmax(1).toArray(),
      [-2147483648, -2147483648, -2147483648, -2147483648, -2147483648, -2147483648]
    )
  })

  await test('sort large vector internal rank', async () => {
    const n = 32769
    const data = Int32Array.from({length: n}, (_, i) => (i * 97) % 1009 - 504)
    const x = new Tensor(data, {dtype: 'int32'})
    const [values, indices] = x.sort()
    try {
      assertShape(values.shape, [n])
      assertShape(indices.shape, [n])
      assertClose(await values.toArray(), data.slice().sort(), 0)
    } finally {
      await indices.dispose()
      await values.dispose()
      await x.dispose()
    }
  })

  await test('floating order preserves NaNs, signed zeros and stable indices', async () => {
    const t = new Tensor([3, NaN, -0, Infinity, -Infinity, 0, NaN], {dtype:'float32'})
    const [values, indices] = t.sort()
    assertClose(await indices.toArray(), [4,2,5,0,3,1,6], 0)
    const v = await values.toArray()
    assert(v[0] === -Infinity && Object.is(v[1], -0) && Object.is(v[2], 0) &&
      v[3] === 3 && v[4] === Infinity && Number.isNaN(v[5]) && Number.isNaN(v[6]), 'sort changed a value')
    assert((await t.argmax().item()) === 1, 'argmax should select the first NaN')
    const bits = new Tensor(new Uint32Array([0xffc00123, 0x7f800000, 0x7fc00876, 0x80000000, 0]))
    const [ordered] = bits.bitcast('float32').sort()
    assertClose(await ordered.bitcast('uint32').toArray(), [0x80000000, 0, 0x7f800000, 0xffc00123, 0x7fc00876], 0)
    const data = Float32Array.from({length: 65}, (_, i) => i % 11 === 0 ? NaN : (i * 3) % 7)
    const expected = Array.from(data.keys()).sort((i, j) => {
      if (Number.isNaN(data[i])) return Number.isNaN(data[j]) ? i - j : -1
      return Number.isNaN(data[j]) ? 1 : data[j] - data[i] || i - j
    })
    assertClose(await new Tensor(data).argsort(-1, true).toArray(), expected, 0)
    const columns = new Tensor([[3, 0], [1, 0], [3, 1]], {dtype: 'int32'})
    assertClose(await columns.argsort(0).toArray(), [1, 0, 0, 1, 2, 2], 0)
    const invalid = await new Tensor([-32768], {dtype:'float32'}).acosh().item()
    assert(Number.isNaN(invalid), 'acosh outside its domain')
    const x = new Tensor([-2, -1, 0, 1, 2], {dtype:'float32'})
    await x.acosh().sum().backward()
    const g = await x.grad.toArray()
    assertClose([g[0], g[4]], [1 / Math.sqrt(3), 1 / Math.sqrt(3)], 2e-6)
    assert(g[1] === Infinity && Number.isNaN(g[2]) && g[3] === Infinity, 'acosh boundary gradients')
  })

  await testIf(pg.canRun({dtype: 'uint64'}), 'uint64 sort padding preserves ties at the maximum', async () => {
    const max = (1n << 64n) - 1n
    const x = new Tensor([max, max - 1n, max], {dtype: 'uint64'})
    const [values, indices] = x.sort()
    const v = await values.toArray()
    assert(v[0] === max - 1n && v[1] === max && v[2] === max, 'padding changed a uint64 value')
    assertClose(await indices.toArray(), [1, 0, 2], 0)
    assertClose(await x.argsort().toArray(), [1, 0, 2], 0)
  })

  await test('sort argsort topk match tinygrad probe', async () => {
    const x = new Tensor([[0.1, 0.5, 1.2, 3.4, 2.1], [2.2, 1.9, 0.3, 4.5, 0.8]])
    let pair = x.sort(1, false)
    assertShape(pair[0].shape, [2, 5])
    assertShape(pair[1].shape, [2, 5])
    assertClose(await pair[0].toArray(), [0.1, 0.5, 1.2, 2.1, 3.4, 0.3, 0.8, 1.9, 2.2, 4.5])
    assertClose(await pair[1].toArray(), [0, 1, 2, 4, 3, 2, 4, 1, 0, 3])

    pair = x.sort(1, true)
    assertClose(await pair[0].toArray(), [3.4, 2.1, 1.2, 0.5, 0.1, 4.5, 2.2, 1.9, 0.8, 0.3])
    assertClose(await pair[1].toArray(), [3, 4, 2, 1, 0, 3, 0, 1, 4, 2])

    pair = x.topk(2, 1)
    assertShape(pair[0].shape, [2, 2])
    assertShape(pair[1].shape, [2, 2])
    assertClose(await pair[0].toArray(), [3.4, 2.1, 4.5, 2.2])
    assertClose(await pair[1].toArray(), [3, 4, 3, 0])

    pair = x.topk(2, 1, false)
    assertClose(await pair[0].toArray(), [0.1, 0.5, 0.3, 0.8])
    assertClose(await pair[1].toArray(), [0, 1, 2, 4])

    const t = new Tensor([[2, 3, 4, 1], [1, 4, 3, 2]])
    assertClose(await t.argsort().toArray(), [3, 0, 1, 2, 0, 3, 2, 1])
  })

  await test('topk tie order and errors match tinygrad probe', async () => {
    const tie = new Tensor([[1.0, 1.0, 0.0, 1.0]])
    const pair = tie.topk(3, 1)
    assertClose(await pair[0].toArray(), [1.0, 1.0, 1.0])
    assertClose(await pair[1].toArray(), [0, 1, 3])

    let threw = false
    try {
      new Tensor([[0.1, 0.2]]).topk(6, 1)
    } catch (_) {
      threw = true
    }
    assert(threw, 'expected topk k out of range to throw')

    threw = false
    try {
      new Tensor([[0.1, 0.2]]).topk(1, 1, true, false)
    } catch (_) {
      threw = true
    }
    assert(threw, 'expected topk sorted_=false to throw')
  })

  await test('typed softmax shifts before casting', async () => {
    const x = new Tensor([1000, 999.9, 998], { dtype: 'float32' })
    for (const method of ['softmax', 'logSoftmax', 'softmin']) {
      const out = x[method](0, 'float16')
      const values = await out.toArray()
      assert(values[0] !== values[1], method + ' rounded away the difference')
      const ref = method === 'logSoftmax' ? [-0.714, -0.814, -2.714]
        : method === 'softmax' ? [0.490, 0.443, 0.066] : [0.105, 0.116, 0.778]
      assertClose(values, ref, 0.003)
    }
  })

  await testIf(supportsF16, 'half cast rounds the same in a fused expression and in storage', async () => {
    const values = [0, -0, 2 ** -25, 2 ** -24, 3 * 2 ** -25, 1 + 2 ** -11, 1 + 3 * 2 ** -11,
      -40959.625, 65505, 65519, 65520, -65520, NaN]
    const expected = [0, -0, 0, 2 ** -24, 2 ** -23, 1, 1 + 2 ** -9, -40960, 65504, 65504, Infinity, -Infinity, NaN]
    for (const stored of [false, true]) {
      const x = new Tensor(Float32Array.from(values)).half()
      if (stored) await x.realize()
      const actual = await x.cast('float32').toArray()
      for (let i = 0; i < values.length; i++) {
        assert(Object.is(actual[i], expected[i]), `half(${values[i]}) = ${actual[i]}, stored=${stored}`)
      }
    }
  })

  await testIf(supportsF16, 'half softmax preserves subnormal probabilities', async () => {
    const n = 65536
    const x = new Tensor(new Float32Array(n)).half()
    const p = x.softmax()
    const logs = x.logSoftmax()
    assert(p.dtype === 'float16' && logs.dtype === 'float16')
    assert((await p.toArray()).every(v => v === 1 / n))
    assert((await logs.toArray()).every(v => v === -11.09375))
  })

  await test('softmax', async () => {
    const t = new Tensor([1, 2, 3])
    const arr = await (await t.softmax()).toArray()
    const sum = arr[0] + arr[1] + arr[2]
    assert(Math.abs(sum - 1.0) < 1e-4, `Softmax sum should be 1, got ${sum}`)
  })

  await test('fusion fuzzer smoke patterns', async () => {
    const movement = new Tensor([
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9, 10, 11]
    ]).pad([[1, 0], [0, 1]]).shrink([[1, 4], [1, 5]])
      .mul(0.25).add(1).sum(1)
    assertShape(movement.shape, [3])
    assertClose(await movement.toArray(), [5.5, 8.5, 11.5], 2e-4)

    const x = new Tensor([
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9, 10, 11],
      [12, 13, 14, 15]
    ])
    const whereReduce = Tensor.full([4, 4], 7).gt(x).where(x, Tensor.full([4, 4], -2)).sum(0)
    assertShape(whereReduce.shape, [4])
    assertClose(await whereReduce.toArray(), [0, 2, 4, -3], 2e-4)

    const base = new Tensor([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9]
    ])
    const noBarrier = base.add(1)
    assertClose(await noBarrier.square().add(noBarrier).sum(0).toArray(), [108, 144, 186], 2e-4)

    const barrier = base.add(1)
    await barrier.realize()
    assertClose(await barrier.square().add(barrier).sum(0).toArray(), [108, 144, 186], 2e-4)

    const [q, r] = new Tensor([[1, 2], [-1, 3], [0.5, 4]]).qr()
    assertClose(await q.dot(r).toArray(), [1, 2, -1, 3, 0.5, 4], 2e-3)

    const [qb, rb] = new Tensor([[1, 2], [-1, 3], [0.5, 4]]).qr()
    await qb.realize(rb)
    assertClose(await qb.dot(rb).toArray(), [1, 2, -1, 3, 0.5, 4], 2e-3)

    const chol = new Tensor([[4, 2], [2, 5]]).cholesky()
    assertClose(
      await chol.choleskySolve(new Tensor([[1, 2], [3, 4]])).toArray(),
      [-0.0625, 0.125, 0.625, 0.75],
      3e-4
    )

    const cholBarrier = new Tensor([[4, 2], [2, 5]]).cholesky()
    await cholBarrier.realize()
    assertClose(
      await cholBarrier.choleskySolve(new Tensor([[1, 2], [3, 4]])).toArray(),
      [-0.0625, 0.125, 0.625, 0.75],
      3e-4
    )

    assertClose(
      await new Tensor([[0, 2], [1, 3]]).solve(new Tensor([4, 5])).toArray(),
      [-1, 2],
      4e-4
    )

    assertClose(
      await new Tensor([[1, 0], [1, 1], [1, 2]]).lstsq(new Tensor([1, 2, 3])).toArray(),
      [1, 1],
      6e-4
    )
  })

  await test('matmul', async () => {
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[5, 6], [7, 8]])
    assertClose(await a.dot(b).toArray(), [19, 22, 43, 50])
  })

  await test('signed int32 shifts preserve bits and sign', async () => {
    const values = [-2147483648, -1073741825, -1, 0, 1, 1073741824, 2147483647]
    const x = new Tensor(values, { dtype: 'int32' })
    for (const amount of [1, 7, 31]) {
      assertClose(await x.lshift(amount).toArray(), values.map(v => v << amount), 0)
      assertClose(await x.rshift(amount).toArray(), values.map(v => v >> amount), 0)
    }
  })

  await testIf(['interp', 'wasm', 'webgpu'].includes(backend), 'nested narrow arithmetic preserves intermediate truncation', async () => {
    // PG-DIV-008 preserves narrow register values; native C integer promotion is separate.
    for (const [dtype, input, expected] of [
      ['int8', [126, -128, -2], [-128, -126, 0]],
      ['uint8', [255, 127, 0], [1, 129, 2]],
      ['int16', [32766, -32768, -2], [-32768, -32766, 0]],
      ['uint16', [65535, 32767, 0], [1, 32769, 2]],
    ]) {
      const x = new Tensor(input, { dtype })
      const one = new Tensor([1, 1, 1], { dtype })
      assertClose(await x.add(one).add(one).cast('int32').toArray(), expected, 0)
    }
  })

  await test('integer dot restores output dtype after wide accumulation', async () => {
    for (const dtype of ['int8', 'uint8', 'int16', 'uint16']) {
      const a = new Tensor([[100, 100, 100]], { dtype })
      const b = new Tensor([[1], [1], [1]], { dtype })
      const result = a.dot(b)
      assert(result.dtype === dtype, `expected ${dtype}, got ${result.dtype}`)
      assertClose(await result.toArray(), [dtype.endsWith('8') ? 44 : 300])
      const wide = a.dot(b, 'int32')
      assert(wide.dtype === 'int32')
      assertClose(await wide.toArray(), [300])
    }
  })

  await testIf(supportsF64, 'dot supports an explicit accumulation dtype', async () => {
    const a = new Tensor(new Float32Array([1.25, -2, 0.5, 3, 0.25, -1.5])).reshape(2, 3)
    const b = new Tensor(new Float32Array([0.5, -1, 2, 0.25, -0.75, 3])).reshape(3, 2)
    const out = a.dot(b, 'float64')
    assert(out.dtype === 'float64', `expected float64, got ${out.dtype}`)
    assertClose(await out.toArray(), [-3.75, -0.25, 3.125, -7.4375])
  })

  await test('vector dot is scalar', async () => {
    const scalar = new Tensor(new Float32Array([1, 2, 3])).dot(new Tensor(new Float32Array([4, 5, 6])))
    assert(scalar.shape.length === 0, `expected scalar shape, got ${JSON.stringify(scalar.shape)}`)
  })

  await testIf(supportsF16, 'mixed float16 float32 dot promotes to float32', async () => {
    const mixedA = new Tensor([1.25, -2, 0.5, 3, 0.25, -1.5]).reshape(2, 3).cast('float16')
    const mixedB = new Tensor([0.5, -1, 2, 0.25, -0.75, 3]).reshape(3, 2)
    const mixed = mixedA.dot(mixedB)
    assert(mixed.dtype === 'float32', `expected mixed dot float32, got ${mixed.dtype}`)
    assert(mixed.uop.op === mixed.uop.ffi.__polygradOps.REDUCE, 'expected mixed dot REDUCE')
    assertClose(await mixed.toArray(), [-3.75, -0.25, 3.125, -7.4375], 1e-5)
  })

  await test('matmul shape mismatch throws', async () => {
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[1, 2, 3]])
    let ok = false
    try {
      const c = a.dot(b)
      ok = c.shape.length === 0  // native: returns empty-shape result
    } catch (e) { ok = true }    // wasm: throws immediately
    assert(ok, 'expected dot to fail on shape mismatch')
  })

  await test('matmul broadcast batch', async () => {
    const a = new Tensor([
      [[1, 2], [3, 4]],
      [[5, 6], [7, 8]]
    ])
    const b = new Tensor([
      [[1, 10], [100, 1000]]
    ])
    const out = a.dot(b)
    assertShape(out.shape, [2, 2, 2])
    assertClose(await out.toArray(), [201, 2010, 403, 4030, 605, 6050, 807, 8070])
  })

  await test('matmul broadcast mismatch throws', async () => {
    const a = new Tensor([
      [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
      [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    ])
    const b = new Tensor(new Array(5).fill(0).map(() => [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0]
    ]))
    let ok = false
    try {
      const c = a.dot(b)
      ok = c.shape.length === 0
    } catch (e) { ok = true }
    assert(ok, 'expected dot to fail on broadcast-mismatched shapes')
  })

  await test('einsum uses the shared native/WASM adapter contract', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[5, 6], [7, 8]])
      const formula = 'ij,jk->ik'
      const logical = pg._core.ffi.poly_uop_einsum(
        a._ctx, formula, [{ _uop: a._logicalUopRaw() }, { _uop: b._logicalUopRaw() }]
      ).uop
      const physical = pg._core.ffi.poly_uop_einsum(
        a._ctx, formula, [{ _uop: a._currentUopRaw() }, { _uop: b._currentUopRaw() }]
      ).uop
      const out = Tensor.einsum(formula, a, b)
      assertShape(out.shape, [2, 2])
      assert(
        out.uopLogical.key === String(pg._core.ffi.poly_uop_key(logical)),
        'einsum logical graph differs'
      )
      assert(
        out.uop.key === String(pg._core.ffi.poly_uop_key(physical)),
        'einsum physical graph differs'
      )
      assertClose(await out.toArray(), [19, 22, 43, 50])
  })

  await test('rearrange forwards named axis sizes on native and WASM', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const source = Tensor.arange(6)
      const out = source.rearrange('(h w) -> h w', { h: 2, w: 3 })
      const expectedLogical = pg._core.ffi.poly_uop_rearrange(
        source._ctx, '(h w) -> h w', source.uopLogical.raw, source.shape,
        { h: 2, w: 3 }
      )
      const expectedPhysical = pg._core.ffi.poly_uop_rearrange(
        source._ctx, '(h w) -> h w', source.uop.raw, source.shape,
        { h: 2, w: 3 }
      )
      assert(
        out.uopLogical.key === String(pg._core.ffi.poly_uop_key(expectedLogical.uop)),
        'rearrange logical graph differs'
      )
      assert(
        out.uop.key === String(pg._core.ffi.poly_uop_key(expectedPhysical.uop)),
        'rearrange physical graph differs'
      )
      assertShape(out.shape, [2, 3])
      assertClose(await out.toArray(), [0, 1, 2, 3, 4, 5])

      const moved = (await Tensor.empty([6], { device: 'cpu' }).realize())
        .to('cuda').to('cpu').reshape([2, 3])
      const movedOut = moved.rearrange('h w -> w h')
      const expectedMoved = pg._core.ffi.poly_uop_rearrange(
        moved._ctx, 'h w -> w h', moved.uop.raw, moved.shape, {}
      )
      assert(
        movedOut.uop.key === String(pg._core.ffi.poly_uop_key(expectedMoved.uop)),
        'rearrange lost the nested physical occurrence'
      )
  })

  await test('einsum and rearrange reject malformed core inputs', async () => {
    const x = new Tensor([1, 2, 3])
    let message = ''
    try {
      Tensor.einsum('i->z', x)
    } catch (error) {
      message = String(error && error.message ? error.message : error)
    }
    assert(/poly_uop_einsum failed/.test(message), `unexpected einsum error: ${message}`)

    for (const formula of ['invalid', `${'a'.repeat(300)}->a`, 'a->a->a', '((a))->a']) {
      message = ''
      try {
        x.rearrange(formula)
      } catch (error) {
        message = String(error && error.message ? error.message : error)
      }
      assert(/poly_uop_rearrange failed/.test(message),
        `unexpected rearrange error for ${formula.slice(0, 24)}: ${message}`)
    }
  })

  await test('functional linalg delegates to the same lazy graphs', async () => {
    assert(pg.optim === pg.nn.optim)
    const a = new Tensor([[4, 1], [1, 3]])
    const b = new Tensor([2, 1])
    const args = {
      solve: [b], solveTriangular: [b], solve_triangular: [b], triangularSolve: [b], triangular_solve: [b],
      choleskySolve: [b], cholesky_solve: [b], lstsq: [b], newtonSchulz: [1, [1.5, -.5]],
      newton_schulz: [1, [1.5, -.5]], qr: [{mode: 'r', stable: true}], svd: [false],
      matrixRank: [{rtol: .1}], matrixNorm: ['nuc'], vectorNorm: [3, -1, true]
    }
    const before = pg.stats().coreStats.launchCount
    for (const [name, fn] of Object.entries(pg.linalg)) {
      const params = args[name] || []
      const expected = [a[name](...params)].flat()
      const actual = [fn(a, ...params)].flat()
      assert(actual.length === expected.length, name)
      for (let i = 0; i < actual.length; i++) {
        assert(actual[i].uopPhysical.key === expected[i].uopPhysical.key, name)
        assert(actual[i].uopLogical?.key === expected[i].uopLogical?.key, name)
      }
    }
    assert(pg.stats().coreStats.launchCount === before, 'graph construction launched kernels')
    const other = await createRuntime()
    try {
      const y = new other.Tensor([[1, 0], [0, 1]])
      for (const f of [() => pg.linalg.inv(y), () => pg.linalg.solve(a, y),
        () => pg.linalg.lstsq(a, y), () => pg.linalg.choleskySolve(a, y), () => pg.linalg.solveTriangular(a, y)]) {
        let rejected = false
        try { f() } catch (e) { rejected = /Runtime/.test(e.message) }
        assert(rejected, 'foreign input must be rejected')
      }
    } finally { await other.dispose() }
  })

  await test('functional linalg pivoted LU, determinant and inverse', async () => {
    const la = pg.linalg
    const a = new Tensor([[[0, 2, 1], [3, 4, 0]], [[0, 1, 2], [0, 3, 4]]])
    const [p, lower, upper] = la.lu(a)
    assertShape(p.shape, [2, 2, 2])
    assertShape(lower.shape, [2, 2, 2])
    assertShape(upper.shape, [2, 2, 3])
    assertClose(await p.matmul(lower).matmul(upper).toArray(), await a.toArray())
    const x = new Tensor([[1, 2, 3], [2, 4, 1], [3, 1, .5]])
    const [sign, logabs] = la.slogdet(x)
    assertClose(await sign.toArray(), [-1])
    assertClose(await logabs.toArray(), [Math.log(25)])
    assertClose(await la.det(x).toArray(), [-25])
    assertClose(await la.inv(x).matmul(x).toArray(), [1, 0, 0, 0, 1, 0, 0, 0, 1])
    const singular = la.slogdet(new Tensor([[0, 1], [0, 2]]))
    assert(await singular[0].item() === 0 && await singular[1].item() === -Infinity)
    const fresh = new Tensor([[1, 2, 3], [2, 4, 1], [3, 1, .5]])
    assertClose(await la.det(fresh).gradient(fresh)[0].toArray(), [1, 2, -10, 2, -8.5, 5, -10, 5, 0])
  })

  await test('functional linalg spectra, norms and cutoffs', async () => {
    const la = pg.linalg
    const a = new Tensor([[[3, 0], [0, -4]], [[1, 0], [0, 0]]])
    assertClose(await la.svdvals(a).toArray(), [4, 3, 1, 0])
    assertClose(await la.eigvalsh(a).toArray(), [-4, 3, 0, 1])
    assertClose(Array.from(await la.matrixRank(a).toArray(), Number), [2, 1], 0)
    assertClose(Array.from(await la.matrix_rank(a, {atol: 3, hermitian: true}).toArray(), Number), [1, 0], 0)
    assertClose(await la.vectorNorm(a, 2, [-1, -2]).toArray(), [5, 1])
    assertClose(await la.vector_norm(a, 0, -1).toArray(), [1, 1, 1, 0])
    assertClose(await la.matrixNorm(a, 'nuc').toArray(), [7, 1])
    assertClose(await la.matrix_norm(a, -Infinity).toArray(), [3, 0])
    assertClose(await la.norm(a).toArray(), [Math.sqrt(26)])
    assertClose(await la.norm(a, 2, [-1, -2]).toArray(), [4, 1])
    const cond = await la.cond(a).toArray()
    assert(Math.abs(cond[0] - 4/3) < 1e-5 && cond[1] === Infinity)
    assertClose([(await la.vectorNorm(new Tensor(new Float32Array([3e25, 4e25]))).item()) / 1e25], [5])
    for (const fail of [() => la.vectorNorm(a, 2, [0, -3]), () => la.matrixRank(a, {rtol: -1}),
      () => la.cond(a, 3), () => la.matrixNorm(a, 'bad'), () => la.eigvalsh(a, 'both')]) {
      let rejected = false
      try { fail() } catch (e) { rejected = e instanceof RangeError }
      assert(rejected, 'invalid arguments must be rejected')
    }
  })

  await test('linalg construction bypasses frontend substitution', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const a = new Tensor([[4, 2], [2, 5]])
      const b = new Tensor([1, 3])
      const lower = new Tensor([[2, 0], [1, 3]])
      const [q, r] = a.qr()
      assertShape(q.shape, [2, 2])
      assertShape(r.shape, [2, 2])
      assert(Number.isFinite(await q.sum().item()), 'qr result must execute')
      assertShape(lower.triangularSolve(b).shape, [2])
      const chol = a.cholesky()
      assertShape(chol.shape, [2, 2])
      assertShape(chol.choleskySolve(b).shape, [2])
      assertShape(a.solve(b).shape, [2])
      assertShape(
        new Tensor([[1, 0], [1, 1], [1, 2]]).lstsq(new Tensor([1, 2, 3])).shape,
        [2]
      )
  })

  await test('linalg Newton-Schulz polynomial and normalization', async () => {
    const x = new Tensor([[3, 0], [0, 4], [0, 0]])
    assertClose(await x.newtonSchulz(0, [], 0).toArray(), [0.6, 0, 0, 0.8, 0, 0])
    const y = x.newton_schulz(1, new Float64Array([1.5, -0.5]), 0)
    assertShape(y.shape, [3, 2])
    assertClose(await y.toArray(), [0.792, 0, 0, 0.944, 0, 0])
    assertClose(await Tensor.zeros(2, 2).newtonSchulz(2, [1, -0.5]).toArray(), [0, 0, 0, 0])
    for (const [steps, params] of [[1, []], [1.5, [1]], [2 ** 32, [1]]]) {
      let threw = false
      try { x.newtonSchulz(steps, params) } catch (_) { threw = true }
      assert(threw, 'invalid polynomial arguments should fail')
    }
    for (const params of [new Float32Array(2), new Float64Array(1)]) {
      let threw = false
      try { x._rt._core.ffi.poly_tensor_newton_schulz(x._ctx, x._tensor, 1, params, 2, 0) }
      catch (err) { threw = err instanceof RangeError }
      assert(threw, 'coefficient element type and count must match the C signature')
    }
  })

  await test('linalg SVD full and reduced factors', async () => {
    const x = new Tensor([[0, 3, 0], [4, 0, 0]])
    const [u, s, vh] = x.svd(false)
    assertShape(u.shape, [2, 2])
    assertShape(s.shape, [2])
    assertShape(vh.shape, [2, 3])
    assertClose(await u.mul(s.unsqueeze(-2)).matmul(vh).toArray(), [0, 3, 0, 4, 0, 0])
    assertClose(await s.toArray(), [4, 3])
    const full = x.svd()
    assertShape(full[2].shape, [3, 3])
    assertClose(await full[2].dot(full[2].transpose(0, 1)).toArray(), [1, 0, 0, 0, 1, 0, 0, 0, 1])
  })

  await test('linalg SVD polar gradient at orthogonal columns', async () => {
    for (const d of [1, 2]) {
      const x = new Tensor([[d, 0], [0, 1]], {dtype: 'float32'})
      const [u, , vh] = x.svd(false)
      const loss = u.matmul(vh).mul(new Tensor([[0, 1], [0, 0]])).sum()
      const [gradient] = loss.gradient(x)
      // The product has a unique derivative even when the bases do not.
      assertClose(await gradient.toArray(), [0, 1 / (d + 1), -1 / (d + 1), 0], 1e-5)
    }
  })

  await test('linalg singular determinant retains the off-diagonal cofactor', async () => {
    const x = new Tensor([[0, 2], [0, 3]], {dtype: 'float32'})
    const [gradient] = x.det().gradient(x)
    assertClose(await gradient.toArray(), [3, 0, -2, 0])
  })

  await test('linalg least squares avoids overflow before rescaling', async () => {
    const a = new Tensor([[1e38, 0], [0, 1.25e37]], {dtype: 'float32'})
    const b = new Tensor([1e38, 1e38], {dtype: 'float32'})
    assertClose(await a.lstsq(b).toArray(), [1, 8], 1e-5)
    const tiny = new Tensor([[1e-30, 0], [0, 1e-30], [0, 0]], {dtype: 'float32'})
    const mixed = new Tensor([1e-30, 2e-30, 1e38], {dtype: 'float32'})
    assertClose([await tiny.lstsq(mixed).square().sum().item()], [5], 1e-5)
  })

  await test('linalg materializes a generated identity for precompiled steps', async () => {
    const x = Tensor.eye(2)
    assertClose(await x.pinv().toArray(), [1, 0, 0, 1], 1e-6)
    assertClose(await x.svdvals().toArray(), [1, 1], 1e-6)
  })

  async function checkSmallProjection(t) {
    const a = new Tensor([[t], [0]], {dtype: 'float32'})
    const b = new Tensor([[t, -t], [1e38, 0]], {dtype: 'float32'})
    assertClose(await a.lstsq(b).toArray(), [1, -1], 2e-6)
  }

  await test('linalg least squares retains the smallest normal projection', () =>
    checkSmallProjection(2 ** -126))

  const subnormalTest = 'linalg least squares retains subnormal projections'
  let flushesSubnormals = false
  if (pg.device === 'webgpu') {
    // WGSL 15.7 permits arithmetic to flush subnormal inputs. Check the
    // stored bits and an independent multiply before requiring this case.
    await test(subnormalTest + ' (WebGPU input arithmetic)', async () => {
      const t = new Tensor([2 ** -149, 2 ** -126], {dtype: 'float32'})
      assertClose(await t.bitcast('uint32').toArray(), [1, 2 ** 23], 0)
      const raised = await t.mul(2 ** 23).toArray()
      flushesSubnormals = raised[0] === 0
      assertClose(raised, [flushesSubnormals ? 0 : 2 ** -126, 2 ** -103], 0)
    })
  }
  await testIf(!flushesSubnormals, subnormalTest, () => checkSmallProjection(2 ** -149))

  await test('qr stable rescales each column independently', async () => {
    const x = new Tensor([[3e-22, 4e20], [4e-22, -3e20], [0, 0]])
    const [q, r] = x.qr({mode: 'reduced', stable: true})
    const only = x.qr({mode: 'r', stable: true})
    const scale = new Tensor([1e-22, 1e20])
    assertShape(q.shape, [3, 2])
    assertShape(only.shape, [2, 2])
    assertClose(await q.transpose(0, 1).dot(q).toArray(), [1, 0, 0, 1])
    for (const factor of [r, only]) {
      assertClose(await q.dot(factor.div(scale)).toArray(), [3, 4, 4, -3, 0, 0])
    }
  })

  await test('qr matches tinygrad probe', async () => {
    const cases = [
      { arr: [[1, 2], [3, 4]], q: [2, 2], r: [2, 2], flat: [1, 2, 3, 4] },
      { arr: [[1, 2], [3, 4], [5, 6]], q: [3, 3], r: [3, 2], flat: [1, 2, 3, 4, 5, 6] },
      { arr: [[1, 2, 3], [4, 5, 6]], q: [2, 2], r: [2, 3], flat: [1, 2, 3, 4, 5, 6] },
      { arr: [[0, 1], [0, 2]], q: [2, 2], r: [2, 2], flat: [0, 1, 0, 2] },
      {
        arr: [[[1, 2], [3, 4]], [[2, 0], [0, 2]]],
        q: [2, 2, 2], r: [2, 2, 2], flat: [1, 2, 3, 4, 2, 0, 0, 2]
      },
      {
        arr: [[[1, 2], [3, 4], [5, 6]], [[2, 1], [0, 3], [4, 5]]],
        q: [2, 3, 3], r: [2, 3, 2], flat: [1, 2, 3, 4, 5, 6, 2, 1, 0, 3, 4, 5]
      },
      {
        arr: [[[1, 2, 3], [4, 5, 6]], [[2, 1, 0], [0, 3, 4]]],
        q: [2, 2, 2], r: [2, 2, 3], flat: [1, 2, 3, 4, 5, 6, 2, 1, 0, 0, 3, 4]
      },
    ]
    for (const c of cases) {
      const pair = new Tensor(c.arr).qr()
      assertShape(pair[0].shape, c.q)
      assertShape(pair[1].shape, c.r)
      assertClose(await pair[0].dot(pair[1]).toArray(), c.flat, 2e-3)
      const qVals = Array.from(await pair[0].toArray())
      const rVals = Array.from(await pair[1].toArray())
      const vals = qVals.concat(rVals)
      for (const v of vals) assert(Number.isFinite(v), `expected finite QR value, got ${v}`)
    }
  })

  await test('qr reduced and r modes match reference shapes', async () => {
    const cases = [
      { arr: [[1, 2], [3, 4], [5, 6]], q: [3, 2], r: [2, 2], flat: [1, 2, 3, 4, 5, 6] },
      { arr: [[1, 2, 3], [4, 5, 6]], q: [2, 2], r: [2, 3], flat: [1, 2, 3, 4, 5, 6] },
      {
        arr: [[[1, 2], [3, 4], [5, 6]], [[2, 1], [0, 3], [4, 5]]],
        q: [2, 3, 2], r: [2, 2, 2], flat: [1, 2, 3, 4, 5, 6, 2, 1, 0, 3, 4, 5]
      },
    ]
    for (const c of cases) {
      const pair = new Tensor(c.arr).qr('reduced')
      assertShape(pair[0].shape, c.q)
      assertShape(pair[1].shape, c.r)
      assertClose(await pair[0].dot(pair[1]).toArray(), c.flat, 2e-3)
      const rOnly = new Tensor(c.arr).qr('r')
      assertShape(rOnly.shape, c.r)
    }
    let ok = false
    try { new Tensor([[1, 2], [3, 4]]).qr('raw') } catch (e) { ok = true }
    assert(ok, 'expected invalid QR mode to fail')
  })

  await test('triangularSolve matches numpy torch probe', async () => {
    const lower = [[2, 0, 0], [1, 3, 0], [-2, 0.5, 4]]
    const upper = [[2, -1, 0.5], [0, 3, 2], [0, 0, 4]]
    const lowerUnit = [[5, 0, 0], [1, 7, 0], [-2, 0.5, 9]]
    const bVec = [2, 7, 9]
    const bMat = [[2, 1], [7, 2], [9, 3]]
    const lowerBatch = [
      [[2, 0, 0], [1, 3, 0], [-2, 0.5, 4]],
      [[3, 0, 0], [1, 4, 0], [-2, 0.5, 5]]
    ]
    const bBatch = [
      [[2, 1], [7, 2], [9, 3]],
      [[3, 2], [8, 3], [10, 4]]
    ]
    const cases = [
      { a: lower, b: bVec, opts: {}, shape: [3], out: [1, 2, 2.5] },
      { a: lower, b: bMat, opts: {}, shape: [3, 2], out: [1, 0.5, 2, 0.5, 2.5, 0.9375] },
      {
        a: upper, b: bMat, opts: { upper: true }, shape: [3, 2],
        out: [0.8541666865, 0.3958333433, 0.8333333135, 0.1666666716, 2.25, 0.75]
      },
      {
        a: lower, b: bMat, opts: { transposeA: true }, shape: [3, 2],
        out: [2.2708332539, 0.9791666865, 1.9583333731, 0.5416666865, 2.25, 0.75]
      },
      {
        a: upper, b: bMat, opts: { upper: true, transposeA: true }, shape: [3, 2],
        out: [1, 0.5, 2.6666667461, 0.8333333135, 0.7916666865, 0.2708333433]
      },
      {
        a: lowerUnit, b: bMat, opts: { unitDiagonal: true }, shape: [3, 2],
        out: [2, 1, 5, 1, 10.5, 4.5]
      },
      {
        a: lowerBatch, b: bBatch, opts: {}, shape: [2, 3, 2],
        out: [1, 0.5, 2, 0.5, 2.5, 0.9375, 1, 0.6666666865, 1.75, 0.5833333135, 2.2249999046, 1.0083333254]
      },
      {
        a: lowerBatch, b: bVec, opts: {}, shape: [2, 3],
        out: [1, 2, 2.5, 0.6666666865, 1.5833333731, 1.9083333015]
      },
    ]
    for (const c of cases) {
      const x = new Tensor(c.a).triangularSolve(new Tensor(c.b), c.opts)
      assertShape(x.shape, c.shape)
      assertClose(await x.toArray(), c.out, 2e-4)
    }
  })

  await test('cholesky matches numpy torch probe', async () => {
    const cases = [
      { a: [[4]], shape: [1, 1], out: [2] },
      { a: [[4, 2], [2, 5]], shape: [2, 2], out: [2, 0, 1, 2] },
      {
        a: [[6, 2, 1], [2, 5, 2], [1, 2, 4]],
        shape: [3, 3],
        out: [2.4494898319, 0, 0, 0.8164966106, 2.0816659927, 0, 0.4082483053, 0.8006407619, 1.7867029905]
      },
      {
        a: [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]],
        shape: [4, 4],
        out: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2]
      },
      {
        a: [[[4, 2], [2, 5]], [[9, 3], [3, 2]]],
        shape: [2, 2, 2],
        out: [2, 0, 1, 2, 3, 0, 1, 1]
      },
    ]
    for (const c of cases) {
      const l = new Tensor(c.a).cholesky()
      assertShape(l.shape, c.shape)
      assertClose(await l.toArray(), c.out, 2e-4)
    }
    const u = new Tensor([[4, 2], [2, 5]]).cholesky({ upper: true })
    assertShape(u.shape, [2, 2])
    assertClose(await u.toArray(), [2, 1, 0, 2], 2e-4)
  })

  await test('cholesky ignores upper NaNs and differentiates scale twice', async () => {
    const a = new Tensor([[4, NaN], [1, 3]])
    const l = a.cholesky()
    const [gradient] = l.sum().gradient(a)
    assertClose(await l.toArray(), [2, 0, .5, Math.sqrt(2.75)], 2e-6)
    const g = await gradient.toArray()
    assert(g.every(Number.isFinite), 'unused upper triangle poisoned gradient')
    assert(g[1] === 0, 'unused upper triangle must have zero derivative')
    const t = new Tensor([.3])
    const matrix = new Tensor([[4, 1], [1, 3]]).mul(t.exp())
    const y = matrix.cholesky().sum()
    const [d1] = y.gradient(t)
    const [d2] = d1.sum().gradient(t)
    const expected = (2.5 + Math.sqrt(2.75)) * Math.exp(.15)
    assertClose(await y.toArray(), [expected], 2e-6)
    assertClose(await d1.toArray(), [expected / 2], 2e-6)
    assertClose(await d2.toArray(), [expected / 4], 2e-6)
  })

  await test('choleskySolve matches torch probe', async () => {
    const a = [[4, 2], [2, 5]]
    const b = [[1, 2], [3, 4]]
    for (const upper of [false, true]) {
      const f = new Tensor(a).cholesky({ upper })
      const x = f.choleskySolve(new Tensor(b), { upper })
      assertShape(x.shape, [2, 2])
      assertClose(await x.toArray(), [-0.0625, 0.125, 0.625, 0.75], 2e-4)
    }
    const ab = [a, [[9, 3], [3, 2]]]
    const bbVec = [[1, 3], [2, 4]]
    for (const upper of [false, true]) {
      const f = new Tensor(ab).cholesky({ upper })
      const x = f.choleskySolve(new Tensor(bbVec), { upper })
      assertShape(x.shape, [2, 2])
      assertClose(await x.toArray(), [-0.0625, 0.625, -0.8888889, 3.3333333], 5e-4)

      const xb = f.choleskySolve(new Tensor([1, 4]), { upper })
      assertShape(xb.shape, [2, 2])
      assertClose(await xb.toArray(), [-0.1875, 0.875, -1.1111112, 3.6666667], 6e-4)
    }
  })

  await test('solve matches numpy torch probe', async () => {
    const a = [[2, 1], [1, 3]]
    const bVec = [1, 4]
    const bMat = [[1, 2], [3, 4]]
    const xVec = new Tensor(a).solve(new Tensor(bVec))
    assertShape(xVec.shape, [2])
    assertClose(await xVec.toArray(), [-0.2, 1.4], 3e-4)

    const xMat = new Tensor(a).solve(new Tensor(bMat))
    assertShape(xMat.shape, [2, 2])
    assertClose(await xMat.toArray(), [0, 0.4, 1, 1.2], 3e-4)

    const pivotA = [[0, 2], [1, 3]]
    const pivotBVec = [4, 5]
    const pivotBMat = [[4, 1], [5, 2]]
    const xpVec = new Tensor(pivotA).solve(new Tensor(pivotBVec))
    assertShape(xpVec.shape, [2])
    assertClose(await xpVec.toArray(), [-1, 2], 3e-4)

    const xpMat = new Tensor(pivotA).solve(new Tensor(pivotBMat))
    assertShape(xpMat.shape, [2, 2])
    assertClose(await xpMat.toArray(), [-1, 0.5, 2, 0.5], 3e-4)

    const ab = [a, [[3, 1], [1, 4]]]
    const bb = [bMat, [[2, 3], [4, 5]]]
    const xb = new Tensor(ab).solve(new Tensor(bb))
    assertShape(xb.shape, [2, 2, 2])
    assertClose(await xb.toArray(), [0, 0.4, 1, 1.2, 0.3636363745, 0.6363636255, 0.9090909362, 1.0909091234], 3e-4)

    const bbVec = [bVec, [2, 5]]
    const xbVec = new Tensor(ab).solve(new Tensor(bbVec))
    assertShape(xbVec.shape, [2, 2])
    assertClose(await xbVec.toArray(), [-0.2, 1.4, 0.27272728, 1.1818182], 4e-4)

    const pivotAB = [pivotA, [[3, 1], [0, 2]]]
    const pivotBBVec = [pivotBVec, [7, 4]]
    const xpbVec = new Tensor(pivotAB).solve(new Tensor(pivotBBVec))
    assertShape(xpbVec.shape, [2, 2])
    assertClose(await xpbVec.toArray(), [-1, 2, 1.6666667, 2], 4e-4)

    const xbBroadcastVec = new Tensor(ab).solve(new Tensor(bVec))
    assertShape(xbBroadcastVec.shape, [2, 2])
    assertClose(await xbBroadcastVec.toArray(), [-0.2, 1.4, 0, 1], 4e-4)

    const xbSingletonMatrix = new Tensor(ab).solve(new Tensor([bMat]))
    assertShape(xbSingletonMatrix.shape, [2, 2, 2])
    assertClose(await xbSingletonMatrix.toArray(), [0, 0.4, 1, 1.2, 0.09090909, 0.36363637, 0.7272727, 0.9090909], 5e-4)

    let ok = false
    try {
      new Tensor([[1, 1, 1], [1, 1, 1]]).solve(new Tensor([1, 1]))
    } catch (e) { ok = true }
    assert(ok, 'expected solve to reject non-square A')
  })

  await test('spectral signed eigenpairs and triangle selection', async () => {
    const x = new Tensor([[[0, 100], [2, 0]], [[4, 100], [0, -1]]])
    const [w, v] = x.eigh()
    assertShape(w.shape, [2, 2])
    assertShape(v.shape, [2, 2, 2])
    const vt = v.transpose(-2, -1)
    assertClose(await v.mul(w.unsqueeze(-2)).matmul(vt).toArray(), [0, 2, 2, 0, 4, 0, 0, -1], 1e-5)
    assertClose(await vt.matmul(v).toArray(), [1, 0, 0, 1, 1, 0, 0, 1], 1e-5)
    assertClose(await w.toArray(), [-2, 2, -1, 4], 1e-5)
    const upper = await x.eigh('U')[0].toArray()
    assertClose(upper.slice(0, 2), [-100, 100], 2e-5)
    // A scaled reflection with a repeated eigenvalue. Check the equation
    // without prescribing a particular basis in the two-dimensional space.
    const a = new Tensor([[2, -2, 1], [-2, -1, 2], [1, 2, 2]])
    const [values, basis] = a.eigh()
    const residual = a.matmul(basis).sub(basis.mul(values.unsqueeze(-2)))
    assertClose(await residual.toArray(), Array(9).fill(0), 1e-5)
    assertClose(await values.toArray(), [-3, 3, 3], 1e-5)
    assertClose(await basis.transpose(-2, -1).matmul(basis).toArray(),
      [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-5)
    let invalid = false
    try { x.eigh('both') } catch (e) { invalid = e instanceof RangeError }
    assert(invalid, 'invalid triangle selector')
  })

  await test('spectral pseudoinverse and rank cutoff', async () => {
    const a = new Tensor([[4, 0], [0, 1], [0, 0]])
    const b = new Tensor([2, -3, 10])
    assertClose(await a.pinv().toArray(), [.25, 0, 0, 0, 1, 0])
    assertClose(await a.pinv(.25).toArray(), [.25, 0, 0, 0, 0, 0])
    assertClose(await a.lstsq(b, .25).toArray(), [.5, 0])
    assertClose(await a.lstsq(b, 0).toArray(), [.5, -3])
    const wide = new Tensor([[1, 1, 0], [2, 2, 0]])
    assertClose(await wide.pinv().toArray(), [.1, .2, .1, .2, 0, 0], 1e-5)
    for (const cutoff of [NaN, Infinity, -1]) {
      for (const run of [() => a.pinv(cutoff), () => a.lstsq(b, cutoff)]) {
        let invalid = false
        try { run() } catch (e) { invalid = e instanceof RangeError }
        assert(invalid, 'invalid relative cutoff')
      }
    }
  })

  await test('spectral gradients at repeated singular values', async () => {
    const x = new Tensor([[1, 0], [0, 1]], {dtype: 'float32'})
    const loss = x.pinv().mul(new Tensor([[0, 1], [0, 0]])).sum()
    assertClose(await loss.gradient(x)[0].toArray(), [0, -1, 0, 0], 1e-5)
    const a = new Tensor([[2, 0], [1, 2]], {dtype: 'float32'})
    const [w] = a.eigh()
    assertClose(await w.square().sum().gradient(a)[0].toArray(), [4, 0, 4, 4], 1e-5)
  })

  await test('lstsq retains weak singular directions in tall and wide systems', async () => {
    const a = new Tensor([[1, 0], [0, 0.001], [0, 0]])
    const x = a.lstsq(new Tensor([2, 0.003, 1]))
    assertClose(await x.toArray(), [2, 3], 1e-5)
    const y = a.transpose(-2, -1).lstsq(new Tensor([2, 0.003]))
    assertClose(await y.toArray(), [2, 3, 0], 1e-5)
  })

  await test('lstsq matches numpy torch probe', async () => {
    const a = [[1, 0], [1, 1], [1, 2]]
    const bVec = [1, 2, 2.5]
    const bMat = [[1, 0.5], [2, 1], [2.5, 1.5]]
    const xVec = new Tensor(a).lstsq(new Tensor(bVec))
    assertShape(xVec.shape, [2])
    assertClose(await xVec.toArray(), [1.0833334, 0.75], 5e-4)

    const xMat = new Tensor(a).lstsq(new Tensor(bMat))
    assertShape(xMat.shape, [2, 2])
    assertClose(await xMat.toArray(), [1.0833334, 0.5, 0.75, 0.5], 5e-4)

    const ab = [a, [[1, 0], [1, 1.5], [1, 3]]]
    const bb = [bMat, [[1.25, 0.75], [2.25, 1.25], [2.75, 1.75]]]
    const xb = new Tensor(ab).lstsq(new Tensor(bb))
    assertShape(xb.shape, [2, 2, 2])
    assertClose(await xb.toArray(), [1.0833334, 0.5, 0.75, 0.5, 1.3333334, 0.75, 0.5, 0.33333334], 6e-4)

    const bbVec = [bVec, [1.25, 2.25, 2.75]]
    const xbVec = new Tensor(ab).lstsq(new Tensor(bbVec))
    assertShape(xbVec.shape, [2, 2])
    assertClose(await xbVec.toArray(), [1.0833334, 0.75, 1.3333334, 0.5], 6e-4)

    const xbBroadcastVec = new Tensor(ab).lstsq(new Tensor(bVec))
    assertShape(xbBroadcastVec.shape, [2, 2])
    assertClose(await xbBroadcastVec.toArray(), [1.0833334, 0.75, 1.0833334, 0.5], 6e-4)

    const wide = [[1, 2, 0], [0, 1, 1]]
    const wideVec = new Tensor(wide).lstsq(new Tensor([1, 2]))
    assertShape(wideVec.shape, [3])
    assertClose(await wideVec.toArray(), [-0.33333334, 0.6666667, 1.3333334], 8e-4)

    const wideMat = new Tensor(wide).lstsq(new Tensor([[1, 3], [2, 4]]))
    assertShape(wideMat.shape, [3, 2])
    assertClose(
      await wideMat.toArray(),
      [-0.33333334, -0.33333334, 0.6666667, 1.6666666, 1.3333334, 2.3333333],
      1e-3
    )

    const rankSquareVec = new Tensor([[1, 1], [2, 2]]).lstsq(new Tensor([3, 6]))
    assertShape(rankSquareVec.shape, [2])
    assertClose(await rankSquareVec.toArray(), [1.5, 1.5], 2e-3)

    const rankSquareMat = new Tensor([[1, 1], [2, 2]]).lstsq(new Tensor([[3, 1], [6, 2]]))
    assertShape(rankSquareMat.shape, [2, 2])
    assertClose(await rankSquareMat.toArray(), [1.5, 0.5, 1.5, 0.5], 2e-3)

    const rankTall = new Tensor([[1, 1], [2, 2], [3, 3]]).lstsq(new Tensor([1, 2, 3]))
    assertShape(rankTall.shape, [2])
    assertClose(await rankTall.toArray(), [0.5, 0.5], 2e-3)

    const rankWide = new Tensor([[1, 1, 0], [2, 2, 0]]).lstsq(new Tensor([3, 6]))
    assertShape(rankWide.shape, [3])
    assertClose(await rankWide.toArray(), [1.5, 1.5, 0], 2e-3)

    let ok = false
    try {
      new Tensor([[1, 1, 1], [1, 1, 1]]).lstsq(new Tensor([1, 1, 1]))
    } catch (e) { ok = true }
    assert(ok, 'expected lstsq to reject incompatible RHS rows')
  })

  await test('crossEntropy with sparse targets', async () => {
    const logits = new Tensor([[0, 0, 0], [0, 0, 0]])
    const target = new Tensor([0, 2], { dtype: 'int32' })
    const loss = await logits.crossEntropy(target)
    assertShape(loss.shape, [])
    assertClose(await loss.toArray(), [Math.log(3)])
  })

  await test('crossEntropy with dense targets', async () => {
    const logits = new Tensor([[0, 0, 0], [0, 0, 0]])
    const target = new Tensor([[1, 0, 0], [0, 0, 1]])
    const loss = await logits.crossEntropy(target)
    assertShape(loss.shape, [])
    assertClose(await loss.toArray(), [Math.log(3)])
  })

  await test('crossEntropy matches pinned expression without substitution', async () => {
    assert(Tensor.prototype._physicalizeResult === undefined,
      'legacy frontend substitution helper must stay deleted')
      const logits = new Tensor([[-1, 2, -3], [1, -2, 3]])
      const sparse = new Tensor([1, 2], { dtype: 'int32' })
      const dense = new Tensor([[0, 1, 0], [0, 0, 1]])
      const pinnedExpression = (target, reduction = 'mean', labelSmoothing = 0) => {
        const classesDim = 1
        if (JSON.stringify(logits.shape) !== JSON.stringify(target.shape)) {
          target = target.unsqueeze(classesDim)._oneHotAlongDim(
            logits.shape[classesDim], classesDim
          )
        }
        if (labelSmoothing > 0) {
          target = new Tensor(1 - labelSmoothing, { dtype: 'weakfloat' }).mul(target).add(
            new Tensor(labelSmoothing / target.shape[classesDim], { dtype: 'weakfloat' })
          )
        }
        const reduced = logits.logSoftmax(classesDim).mul(target).sum(classesDim)
        if (reduction === 'none') return reduced.neg()
        if (reduction === 'sum') return reduced.sum().neg()
        if (reduction === 'mean') return reduced.mean().neg()
        throw new Error(`invalid reduction ${reduction}`)
      }
      const pairs = []
      for (const [target, reduction, labelSmoothing] of [
        [sparse, 'mean', 0],
        [dense, 'mean', 0],
        [dense, 'none', 0],
        [dense, 'sum', 0],
        [dense, 'mean', 0.2]
      ]) {
        const actual = logits.crossEntropy(target, reduction, labelSmoothing)
        const expected = pinnedExpression(target, reduction, labelSmoothing)
        assert(actual.uop.key === expected.uop.key, 'crossEntropy physical graph differs')
        assert(actual.uopLogical.key === expected.uopLogical.key, 'crossEntropy logical graph differs')
        pairs.push([actual, expected])
      }
      for (const [actual, expected] of pairs) {
        assertClose(await actual.toArray(), await expected.toArray())
      }
  })

  await test('crossEntropy with sparse targets on non-last axis', async () => {
    const logits = new Tensor([
      [[0, 0], [0, 0], [0, 0]],
      [[0, 0], [0, 0], [0, 0]]
    ])
    const target = new Tensor([
      [0, 2],
      [1, 0]
    ], { dtype: 'int32' })
    const loss = await logits.crossEntropy(target, 'mean', 0, -2)
    assertShape(loss.shape, [])
    assertClose(await loss.toArray(), [Math.log(3)])
  })

  await test('crossEntropy default matches tinygrad class axis', async () => {
    const logits = new Tensor([
      [[0, 0], [0, 0], [0, 0]],
      [[0, 0], [0, 0], [0, 0]]
    ])
    const target = new Tensor([
      [0, 2],
      [1, 0]
    ], { dtype: 'int32' })
    const loss = await logits.crossEntropy(target)
    assertShape(loss.shape, [])
    assertClose(await loss.toArray(), [Math.log(3)])
  })

  await test('crossEntropy with dense targets on non-last axis', async () => {
    const logits = new Tensor([
      [[0, 0], [0, 0], [0, 0]],
      [[0, 0], [0, 0], [0, 0]]
    ])
    const target = new Tensor([
      [[1, 0], [0, 0], [0, 1]],
      [[0, 1], [1, 0], [0, 0]]
    ])
    const loss = await logits.crossEntropy(target, 'mean', 0, 1)
    assertShape(loss.shape, [])
    assertClose(await loss.toArray(), [Math.log(3)])
  })

  await test('crossEntropy rejects empty class dimension', async () => {
    const logits = Tensor.empty([2, 0])
    const target = Tensor.empty([2, 0])
    let rejected = false
    try { logits.crossEntropy(target) } catch (_) { rejected = true }
    assert(rejected, 'zero classes must fail before constructing a NaN loss')
    logits.dispose()
    target.dispose()
  })

  await test('crossEntropy shape mismatch throws', async () => {
    const logits = new Tensor([[0, 0, 0], [0, 0, 0]])
    const target = new Tensor([[1, 0], [0, 1]])
    let ok = false
    try {
      const loss = await logits.crossEntropy(target)
      ok = loss.shape.length === 0
    } catch (e) { ok = true }
    assert(ok, 'expected crossEntropy to fail on shape mismatch')
  })

  // -- Autograd --
  console.log('\n-- Autograd --')

  await test('current autograd API has no requiresGrad constructor flag', async () => {
    let rejected = false
    try {
      new Tensor([1], { dtype: 'float32', requiresGrad: true })
    } catch (e) {
      rejected = e instanceof TypeError && e.message.includes('requiresGrad')
    }
    assert(rejected, 'requiresGrad must be rejected like current tinygrad requires_grad')
  })

  await test('backward targets every live reachable floating Tensor', async () => {
    const x = new Tensor([2], { dtype: 'float32' })
    const y = x.square()
    const alias = x.square(), unused = new Tensor([2], {dtype:'float32'})
    const loss = y.sum()
    await loss.backward()
    assertClose(await x.grad.toArray(), [4])
    assertClose(await y.grad.toArray(), [1])
    assertClose(await alias.grad.toArray(), [1])
    assert(!unused.grad, 'unrelated tensor received a gradient')
    assertClose(await loss.grad.toArray(), [1])
  })

  await test('grad: mul sum', async () => {
    const a = new Tensor([1, 2, 3], { dtype: 'float32' })
    const b = new Tensor([4, 5, 6])
    const loss = a.mul(b).sum()
    await loss.backward()
    assert(a.grad, 'grad is null')
    assertClose(await a.grad.toArray(), [4, 5, 6])
  })

  await test('grad: neg sum', async () => {
    const a = new Tensor([1, 2, 3], { dtype: 'float32' })
    const loss = a.neg().sum()
    await loss.backward()
    assert(a.grad, 'grad is null')
    assertClose(await a.grad.toArray(), [-1, -1, -1])
  })

  await test('grad: matmul backward', async () => {
    const W = new Tensor([[1, 2], [3, 4]], { dtype: 'float32' })
    const x = new Tensor([[1, 0]])
    const loss = x.dot(W).sum()
    await loss.backward()
    assert(W.grad, 'W.grad is null')
    // dL/dW = x^T @ ones = [[1,1],[0,0]]
    assertClose(await W.grad.toArray(), [1, 1, 0, 0])
  })

  await test('grad: relu backward', async () => {
    const a = new Tensor([-1, 2, -3, 4], { dtype: 'float32' })
    const loss = a.relu().sum()
    await loss.backward()
    assert(a.grad, 'grad is null')
    // relu grad: 0 where input<=0, 1 where input>0
    assertClose(await a.grad.toArray(), [0, 1, 0, 1])
  })

  await test('grad: chain backward', async () => {
    const a = new Tensor([1, 2, 3], { dtype: 'float32' })
    const loss = a.mul(a).sum()  // d/da(a^2) = 2a
    await loss.backward()
    assert(a.grad, 'grad is null')
    assert(a.grad.uopPhysical, 'gradient must store its exact physical root')
    assert(a.grad.uopPhysical.op === pg._core.ops.ADD, 'square gradient physical root must be ADD')
    assert(a.grad.uopPhysical.key === a.grad.uop.key, 'gradient current root must be physical')
    assertClose(await a.grad.toArray(), [2, 4, 6])
  })

  await test('grad: backward uses current physical value after copyFrom', async () => {
    const weight = new Tensor([1], { dtype: 'float32' }).mul(2)
    await weight.realize()
    const physicalBuffer = weight.uopPhysical.buffer.raw
    pg._core.ffi.poly_buffer_ensure_device_allocated(
      weight._ctx, physicalBuffer, pg._core.deviceIds[weight.device.toLowerCase()]
    )
    pg._core.ffi.poly_buffer_write(weight._ctx, physicalBuffer, new Float32Array([3]))
    const loss = weight.square().sum()
    await loss.backward()
    assert(weight.grad, 'weight.grad is null')
    assertClose(await weight.grad.toArray(), [6])
  })

  // -- Assign --
  console.log('\n-- Assign --')

  await test('assign basic', async () => {
    const a = new Tensor([1, 2, 3])
    a.assign(a.add(10))
    await a.realize()
    assertClose(await a.toArray(), [11, 12, 13])
  })

  await test('joint realization stages a read that precedes a dependent write', async () => {
    const x = new Tensor([1], {dtype: 'float32'})
    const y = new Tensor([2], {dtype: 'float32'})
    await x.realizeAsync(y)
    const old = x.add(10)
    x.assign(x.mul(2))
    y.assign(y.add(x))
    const z = y.add(old)
    try {
      await z.realizeAsync(x, y)
      assertClose(await z.toArrayAsync(), [15], 0)
      assertClose(await y.toArrayAsync(), [4], 0)
      assertClose(await x.toArrayAsync(), [2], 0)
    } finally { z.dispose(); old.dispose(); y.dispose(); x.dispose() }
  })

  await test('coupled reductions read both inputs before writing', async () => {
    const x = new Tensor([1, 3], {dtype: 'float32'})
    const y = new Tensor([2, 6], {dtype: 'float32'})
    await x.realizeAsync(y)
    const nx = x.add(y.mean()), ny = y.add(x.mean())
    try {
      x.assign(nx)
      y.assign(ny)
      await x.realizeAsync(y)
      assertClose(await x.toArrayAsync(), [5, 7], 0)
      assertClose(await y.toArrayAsync(), [4, 8], 0)
    } finally { nx.dispose(); ny.dispose(); y.dispose(); x.dispose() }
  })

  await test('assign broadcasts rhs in core', async () => {
    const target = Tensor.zeros([2, 3])
    target.assign(new Tensor([4, 5, 6], { dtype: 'float32' }))
    await target.realize()
    assertClose(await target.toArray(), [4, 5, 6, 4, 5, 6])
  })

  await test('assign moves values to the exact destination', async () => {
    const a = new Tensor([1], { device: 'cpu' })
    const v = new Tensor([5], { device: 'cpu' }).to('cuda')
    try {
      a.assign(v)
      assert(a.device === 'CPU' && v.device === 'CUDA', 'lost assign device')
    } finally { a.dispose(); v.dispose() }
  })

  await test('asParam keeps the source shape and device', async () => {
    const x = Tensor.empty(2, 3)
    const p = x.asParam(3)
    try {
      assertShape(p.shape, [2, 3])
      assert(p.device === x.device && p.dtype === x.dtype, 'parameter metadata')
    } finally { x.dispose(); p.dispose() }
  })

  await test('CPU uploads and transfers use the runtime CPU backend', async () => {
    for (const device of ['cpu', 'CPU:0']) {
      const x = Tensor.empty(2, 2, {device, dtype: 'float32'})
      const host = new Tensor([1, 2], {device: 'interp'})
      const y = host.to(device)
      const z = y.clone()
      try {
        const backend = pg.core === 'native' ? 'CPU' : 'WASM'
        assert([x, y, z].every(t => t.device === 'CPU' && t.uop.device === backend), 'wrong CPU device')
        await x.copyFromAsync(Float32Array.of(1, 2, 3, 4))
        assertClose(Array.from(await x.toArrayAsync()).flat(), [1, 2, 3, 4], 0)
        assertClose(await z.toArrayAsync(), [1, 2], 0)
      } finally { x.dispose(); host.dispose(); y.dispose(); z.dispose() }
    }
  })

  await test('to_ preserves exposed gradient identity across devices', async () => {
    const x = new Tensor([1, 2], {device: 'cpu'}).is_param_(false)
    const g = new Tensor([3, 4], {device: 'cpu'}).is_param_(false)
    x.grad = g
    const y = x.to('interp')
    const copy = y.grad
    try {
      assert(!y.isParam && !copy.isParam && g !== copy)
      assert(x.to_('interp') === x && x.grad === g)
      assert(g.device === 'INTERP' && copy.device === 'INTERP')
      assertClose(await g.toArrayAsync(), [3, 4], 0)
      assertClose(await copy.toArrayAsync(), [3, 4], 0)
    } finally { x.dispose(); y.dispose(); copy.dispose(); g.dispose() }
  })

  await test('clone and assign preserve CPU ordinals', async () => {
    if (pg.core !== 'native') {
      let error
      try { Tensor.empty(2, {device: 'cpu:1'}).dispose() } catch (e) { error = e }
      assert(error && /Unsupported device/.test(error.message), 'Wasm accepted a native-only ordinal')
      return
    }
    const a = new Tensor([1, 2], {device: 'cpu:1'})
    const b = a.clone()
    const c = Tensor.empty(2, {device: 'cpu:1', dtype: a.dtype})
    const d = new Tensor([4, 5], {device: 'cpu'})
    try {
      assert([a, b, c].every(t => t.device === 'CPU:1'), 'lost CPU ordinal')
      assertClose(await c.assign(d).toArray(), [4, 5], 0)
      assertClose(await b.toArray(), [1, 2], 0)
    } finally { a.dispose(); b.dispose(); c.dispose(); d.dispose() }
  })

  await test('assign rejects dtype mismatch', async () => {
    const a = new Tensor([1], { dtype: 'float32' })
    const mismatchDtype = supportsF64 ? 'float64' : 'int32'
    const v = new Tensor([5], { dtype: mismatchDtype })
    let ok = false
    try {
      a.assign(v)
    } catch (e) {
      ok = new RegExp(`assign dtype mismatch float32 != ${mismatchDtype}`).test(
        String(e && e.message ? e.message : e)
      )
    }
    assert(ok, `expected assign dtype mismatch float32 != ${mismatchDtype}`)
  })

  await test('assign to same-device place keeps place target', async () => {
    const a = new Tensor([1], { device: 'cpu' }).to('cuda')
    const v = new Tensor([5], { device: 'cpu' }).to('cuda')
    assert(a.assign(v) === a, 'assign should return self')
    assert(a.device === 'CUDA', 'assign should keep CUDA placement')
    assert(!a.uop.hasBufferIdentity(), 'assign before realize should be an effect graph')
  })

  await test('cat equal widths uses the shared stack graph', async () => {
    const x = await Tensor.arange(12).cast('float32').reshape([2, 2, 3]).realize()
    const y = x.add(1)
    for (const dim of [0, 1, -1]) {
      const axis = (dim + 3) % 3
      const got = x.cat(y, {dim})
      const expected = x.stack(y, {dim: axis}).flatten(axis, axis + 1)
      assert(got.uop.key === expected.uop.key, 'cat bypassed the shared stack lowering')
      assertClose(await got.toArray(), await expected.toArray())
      got.dispose(); expected.dispose()
    }
    x.dispose(); y.dispose()
  })

  await test('shared C composites preserve scalar promotion and graphs', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const programs = {
      relu: x => x.gt(0).where(x, 0),
      ceil: x => x.gt(x.trunc()).where(x.trunc().add(1), x.trunc()),
      floor: x => x.lt(x.trunc()).where(x.trunc().sub(1), x.trunc()),
      leakyRelu: x => x.lt(0).where(x.mul(.01, true), x),
      // Preserve Python's floating beta=1.0 and specialized zero-operand softplus,
      // which JS Number cannot distinguish from integer literals in the old wrapper.
      mish: x => {
        const one = new Tensor(1, {dtype: 'weakfloat', _ctx: x._ctx, device: x.device})
        const zero = new Tensor(0, {dtype: 'weakfloat', _ctx: x._ctx, device: x.device})
        const z = x.mul(one), positive = z.gt(zero)
        const sp = positive.where(z, zero).add(positive.where(z.neg(), z).exp().log1p())
        return x.mul(sp.mul(one, true).tanh())
      },
      hardswish: x => {
        const z = /^(u?int|bool)/.test(x.dtype) ? x.cast('float32') : x
        return z.mul(z.add(3).relu6()).mul(1 / 6)
      },
      sigmoid: x => x.mul(-1 / Math.log(2)).exp2().add(1, true).reciprocal(),
      abs: x => x.mul(x.sign()),
      sign: x => x.ne(0).where(x.lt(0).where(x.constLike(-1), x.constLike(1)), x.constLike(0)),
      square: x => x.mul(x),
      rsqrt: x => x.sqrt().reciprocal(),
      round: x => {
        if (x.dtype.startsWith('int')) return x
        const two = new Tensor(2, {dtype: 'weakfloat', _ctx: x._ctx, device: x.device})
        const b = x.trunc().div(two)
        return x.gt(0).eq(b.trunc().eq(b)).where(x.sub(.5).ceil(), x.add(.5).floor())
      },
      isnan: x => x.ne(x),
      silu: x => x.mul(x.sigmoid()),
      relu6: x => x.relu().lt(6).where(x.relu(), 6),
      logicalNot: x => x.cast('bool').eq(false),
      neg: x => x.mul(-1)
    }
    for (const dtype of ['int32', 'int64', 'float32', ...(supportsF64 ? ['float64'] : [])]) {
      const values = dtype === 'int64'
        ? new BigInt64Array([-9007199254740993n, -16777217n, -1n, 0n, 1n, 16777217n, 9007199254740993n])
        : dtype === 'int32' ? new Int32Array([-16777217, -1, 0, 1, 16777217]) : [-3.5, -1.25, 0, .25, 3.5]
      const x = await new Tensor(values, {dtype}).realize()
      const softplus = x.softplus()
      const softplusRoot = runtime._core.ffi.poly_uop_softplus(x._ctx, x.uop.raw, 1.0)
      assert(softplus.uop.key === String(runtime._core.ffi.poly_uop_key(softplusRoot)), `softplus/${dtype}: default scalar provenance`)
      softplus.dispose()
      for (const [name, program] of Object.entries(programs)) {
        const got = x[name](), expected = program(x)
        const cname = name === 'leakyRelu' ? 'leaky_relu_tensor' : name === 'logicalNot' ? 'logical_not' : name
        const slope = name === 'leakyRelu' ? x._ensureTensor(.01) : null
        const direct = x._makeResultFromCore(x._rt._core.ffi[`poly_tensor_${cname}`](x._ctx, x._tensor, ...(slope ? [slope._tensor] : [])))
        assert(got.uop.key === direct.uop.key, `${name}/${dtype}: frontend/C graph differs`)
        direct.dispose(); if (slope) slope.dispose()
        assert(got.uop.key === expected.uop.key, `${name}/${dtype}: scalar-program graph differs`)
        const a = Array.from(await got.toArray()), b = Array.from(await expected.toArray())
        if (typeof a[0] === 'bigint') assert(a.every((v, i) => v === b[i]), `${name}: int64 mismatch`)
        else a.forEach((v, i) => { if (v !== b[i]) assertClose([v], [b[i]], 1e-6) })
        if (['relu', 'floor', 'ceil', 'round'].includes(name) && dtype.startsWith('int')) {
          assert(a.every((v, i) => v === (name === 'relu' && values[i] < 0 ? (dtype === 'int64' ? 0n : 0) : values[i])), `${name}: lost integer precision`)
        }
        got.dispose()
        if (expected !== x) expected.dispose()
      }
      for (const slope of [0, 1, .01]) {
        const got = x.leakyRelu(slope), expected = x.lt(0).where(x.mul(slope, true), x)
        assert(got.uop.key === expected.uop.key, `leakyRelu slope ${slope}/${dtype}`)
        got.dispose(); expected.dispose()
      }
      x.dispose()
    }
  }))

  await test('shared C parameterized composites and movement graphs', isolatedRuntime(async runtime => {
    const Tensor = runtime.Tensor
    const x = await new Tensor([[-3., -1., 0.], [1., 3., 5.]], {dtype: 'float32'}).realize()
    const alpha = new Tensor([[.25], [.5]], {dtype: 'float32'})
    const z = x.mul(alpha), zero = new Tensor(0, {dtype: 'weakfloat', _ctx: x._ctx, device: x.device})
    const positive = z.gt(zero)
    const softplus = positive.where(z, zero).add(positive.where(z.neg(), z).exp().log1p())
    const cases = [
      [x.elu(alpha), x.gt(0).where(x, alpha.mul(x.sub(x.relu()).exp().sub(1)))],
      [x.hardsigmoid(alpha, .5), alpha.mul(x).add(.5).relu().lt(1).where(alpha.mul(x).add(.5).relu(), 1)],
      [x.softplus(alpha), alpha.div(1, undefined, true).mul(softplus)],
      [x.clamp(alpha, undefined), x.lt(alpha).where(alpha, x)],
      [x.clamp(undefined, alpha), x.gt(alpha).where(alpha, x)],
      [x.repeat(1, 2), x.reshape([2, 1, 3]).expand([2, 2, 3]).reshape([2, 6])],
      [x.repeat(2), x.repeat(1, 2)],
      [x.repeatInterleave(1, 1), x.reshape([2, 3, 1]).expand([2, 3, 1]).reshape([2, 3])],
      [x.triu(1), Tensor._tri(2, 3, 1, x.device).where(x, x.constLike(0))],
      [x.tril(-1), Tensor._tri(2, 3, 0, x.device).where(x.constLike(0), x)]
    ]
    for (const [got, expected] of cases) {
      assert(got.uop.key === expected.uop.key, 'parameterized physical graph differs')
      const ffi = runtime._core.ffi
      assert(String(ffi.poly_uop_key(ffi.poly_tensor_uop_logical(got._tensor))) ===
        String(ffi.poly_uop_key(ffi.poly_tensor_uop_logical(expected._tensor))), 'parameterized logical graph differs')
      assertClose(await got.toArray(), await expected.toArray(), 1e-6)
    }
    const special = new Tensor([-Infinity, 0, Infinity, NaN])
    for (const diagonal of [4294967296, 2147483647, -4294967296]) {
      assertClose(await x.tril(diagonal).toArray(), diagonal > 0 ? [-3, -1, 0, 1, 3, 5] : [0, 0, 0, 0, 0, 0])
      assertClose(await x.triu(diagonal).toArray(), diagonal < 0 ? [-3, -1, 0, 1, 3, 5] : [0, 0, 0, 0, 0, 0])
    }
    for (const positive of [false, true]) for (const negative of [false, true]) {
      const got = special.isinf(positive, negative), expected = special.eq(Infinity).mul(positive).add(special.eq(-Infinity).mul(negative))
      assert(got.uop.key === expected.uop.key, 'isinf flags graph differs')
      assertClose(await got.toArray(), await expected.toArray())
    }
  }))

  await test('assign realized source to unrealized target preserves independent storage', async () => {
    const source = await new Tensor(new Float32Array([3, 4, 5, 6])).realize()
    const target = Tensor.zeros([4]).add(1)
    const alias = target.reshape([1, 4])
    target.assign(source)
    await target.realize()
    assertClose(await target.toArray(), [3, 4, 5, 6])
    assertClose(await alias.toArray(), [1, 1, 1, 1])
    target.assign(target.add(10))
    await target.realize()
    assertClose(await source.toArray(), [3, 4, 5, 6])
    source.assign(source.mul(0))
    await source.realize()
    assertClose(await target.toArray(), [13, 14, 15, 16])
    source.dispose(); target.dispose(); alias.dispose()
  })

  await test('assign realized targets reuse current buffer', async () => {
    const a = new Tensor([1])
    await a.realize()
    const aBuffer = a.uop.buffer.key

    // assign() creates an effect graph first. Realizing that effect writes the
    // existing target storage and returns to the same current buffer root.
    a.assign(new Tensor([5]))
    assert(!a.uop.hasBufferIdentity(), 'assign before realize should be an effect graph')
    await a.realize()
    assert(a.uop.buffer.key === aBuffer, 'realized assign should reuse target buffer')
    assertClose(await a.toArray(), [5])

    const x = await new Tensor([1]).add(1).realize()
    const xBuffer = x.uop.buffer.key
    x.assign(new Tensor([9]))
    await x.realize()
    assert(x.uop.buffer.key === xBuffer, 'realized expression assign should reuse target buffer')
    assertClose(await x.toArray(), [9])
  })

  await test('shared-storage to copies and preserves source across assign', async () => {
    const source = await new Tensor([1, 2, 3], { device: 'cpu' }).realize()
    const sourceBuffer = source.uop.buffer.key
    const target = await source.to('interp').realize()
    const targetBuffer = target.uop.buffer.key

    assert(targetBuffer !== sourceBuffer, 'cross-device to should allocate a distinct target buffer')
    assertClose(await source.toArray(), [1, 2, 3])
    assertClose(await target.toArray(), [1, 2, 3])

    for (const values of [[9, 8, 7], [4, 5, 6]]) {
      target.assign(new Tensor(values, { device: 'interp' }))
      await target.realize()
      assert(target.uop.buffer.key === targetBuffer, 'assign should retain the copied target buffer')
      assertClose(await source.toArray(), [1, 2, 3])
      assertClose(await target.toArray(), values)
    }
  })

  await test('copyFrom preserves buffer identity and updates JIT replay input', async () => {
    const x = Tensor.empty([3], { dtype: 'float32' })
    const bufferKey = x.uop.buffer.key
    x.copyFrom(new Float32Array([1, 2, 3]))
    assert(x.uop.buffer.key === bufferKey, 'copyFrom should preserve input buffer identity')
    assertClose(await x.toArray(), [1, 2, 3])

    const f = pg.jit((a) => a.add(1).realize())
    assertClose(await (await f(x)).toArray(), [2, 3, 4])
    pg.resetCounters()
    const captured = await f(x)
    let counterStats = pg.stats().coreStats
    const expectedOps = pg.device === 'x86' ? 0 : 3
    const expectedMem = pg.device === 'x86' ? 0 : 24
    assert(counterStats.globalOps === expectedOps && counterStats.globalMem === expectedMem && counterStats.kernelCount === 1,
      'JIT capture execution should update counters exactly once')
    assertClose(await captured.toArray(), [2, 3, 4])
    assert(f.scheduleCount === 1, `expected one captured schedule, got ${f.scheduleCount}`)

    const replayBufferKey = x.uop.buffer.key
    x.updateFrom(new Float32Array([10, 20, 30]))
    assert(x.uop.buffer.key === replayBufferKey, 'updateFrom should preserve captured input buffer identity')
    pg.resetCounters()
    const replayed = await f(x)
    counterStats = pg.stats().coreStats
    assert(counterStats.globalOps === expectedOps && counterStats.globalMem === expectedMem && counterStats.kernelCount === 1,
      'JIT replay should update counters exactly once')
    assertClose(await replayed.toArray(), [11, 21, 31])
    f.dispose()
  })

  await test('pure movement view realize is zero call', async () => {
    const x = await Tensor.arange(8, { dtype: 'float32' }).realize()
    const out = x.reshape(2, 4).permute(1, 0)
    const memBefore = pg.stats().coreStats.memUsed

    pg.resetCounters()
    await out.realize()
    const stats = pg.stats().coreStats
    assert(
      stats.globalOps === 0 && stats.globalMem === 0 && stats.kernelCount === 0,
      `pure view realize should execute zero calls, got ${stats.globalOps}/${stats.globalMem}/${stats.kernelCount}`
    )
    assert(stats.memUsed === memBefore, 'pure view realize should not allocate storage')
    assertClose(await out.toArray(), [0, 4, 1, 5, 2, 6, 3, 7])
  })

  await test('realized contiguous and readback reuse current buffer identity', async () => {
    // Pinned arange is device-free and realize() is a no-op. Use host-backed
    // input so this case exercises a realized ADD and its zero-copy views.
    const source = await new Tensor([0, 1, 2, 3, 4, 5, 6, 7], { dtype: 'float32' })
      .add(1).preserveLogical().realize()
    const sourceCurrent = source.uop.key
    const sourceLogical = source.uopLogical.key
    assert(source.uopLogical.op === pg._core.ops.ADD, 'source logical root should retain ADD provenance')
    assert(source.uop.hasBufferIdentity(), 'realized source should have buffer identity')

    const out = source.contiguous()
    assert(out === source, 'contiguous must reuse an already materialized Tensor')
    assert(out.uopLogical.key === sourceLogical, 'realized contiguous must preserve logical provenance')
    assert(out.uopPhysical && out.uopPhysical.key === sourceCurrent,
      'physical result should reuse the exact current buffer')
    assert(out.uop.key === sourceCurrent, 'current result should reuse the exact current buffer')
    assert(source.uopLogical.key === sourceLogical, 'source logical provenance should be unchanged')

    pg.resetCounters()
    await out.realize()
    let stats = pg.stats().coreStats
    assert(stats.globalOps === 0 && stats.globalMem === 0 && stats.kernelCount === 0,
      `realized contiguous should execute zero calls, got ${stats.globalOps}/${stats.globalMem}/${stats.kernelCount}`)
    pg.resetCounters()
    assertClose(await out.toArray(), [1, 2, 3, 4, 5, 6, 7, 8])
    stats = pg.stats().coreStats
    assert(stats.globalOps === 0 && stats.globalMem === 0 && stats.kernelCount === 0,
      `realized readback should execute zero calls, got ${stats.globalOps}/${stats.globalMem}/${stats.kernelCount}`)

    const reshaped = source.reshape(2, 4)
    assert(reshaped.uop.hasBufferIdentity(), 'reshape of current buffer should retain identity')
    pg.resetCounters()
    assertClose(await reshaped.toArray(), [1, 2, 3, 4, 5, 6, 7, 8])
    stats = pg.stats().coreStats
    assert(stats.globalOps === 0 && stats.globalMem === 0 && stats.kernelCount === 0,
      'reshape readback should execute zero calls')

    const permuted = source.reshape(2, 4).permute(1, 0)
    pg.resetCounters()
    assertClose(await permuted.toArray(), [1, 5, 2, 6, 3, 7, 4, 8])
    assert(pg.stats().coreStats.kernelCount === 1, 'noncontiguous permute should materialize once')

    const casted = source.cast('int32')
    pg.resetCounters()
    assertClose(await casted.toArray(), [1, 2, 3, 4, 5, 6, 7, 8])
    assert(pg.stats().coreStats.kernelCount === 1, 'lazy cast should materialize once')
  })

  // -- Static constructors --
  console.log('\n-- Static constructors --')

  await test('zeros', async () => {
    const t = Tensor.zeros(3)
    assertClose(await t.toArray(), [0, 0, 0])
  })

  await test('ones', async () => {
    const t = Tensor.ones(2, 2)
    assertClose(await t.toArray(), [1, 1, 1, 1])
  })

  await test('full', async () => {
    const t = Tensor.full([3], 7)
    assert(t.dtype === 'int32', `buffered integer full should commit int32 storage, got ${t.dtype}`)
    assert(t.uop.op === pg._core.ops.AFTER, 'buffered full should produce AFTER')
    assert(t.uop.src[0].op === pg._core.ops.ALLOC, 'buffered full should declare ALLOC storage')
    assert(t.uop.src[1].op === pg._core.ops.STORE, 'buffered full should contain STORE')
    assert(t.uop.src[1].src[0].key === t.uop.src[0].key, 'STORE must target the same ALLOC')
    assert(t.uop.src[1].src[1].op === pg._core.ops.EXPAND, 'STORE value should stay EXPAND')
    await t.realize()
    assert(t.uop.op === pg._core.ops.BUFFER, 'realization must bind the allocation')
    assertClose(await t.toArray(), [7, 7, 7])

    const raw = Tensor.full([3], 7, { buffer: false })
    assert(raw.dtype === 'weakint', `unbuffered integer full should stay weakint, got ${raw.dtype}`)
    assert(raw.uop.op === pg._core.ops.EXPAND, 'unbuffered full should stay EXPAND')

    const zeroBroadcast = Tensor.full([0, 3], 1.5, { buffer: false })
      .add(Tensor.full([1, 3], 2.5, { buffer: false }))
    assertShape(zeroBroadcast.shape, [0, 3])
    assert(zeroBroadcast.uop.op === pg._core.ops.ADD, 'weak full add should stay ADD')
    for (const [i, source] of zeroBroadcast.uop.src.entries()) {
      assert(source.op === pg._core.ops.EXPAND)
      assertShape(pg.uop.shape(source), [i, 3])
      assertLiteral(source.src[0], 'weakfloat')
    }
    assertClose(await zeroBroadcast.toArray(), [])
    const nonempty = Tensor.full([2, 3], 1.5, { buffer: false })
      .add(Tensor.full([1, 3], 2.5, { buffer: false }))
    assertClose(await nonempty.toArray(), [4, 4, 4, 4, 4, 4])

    const explicit = Tensor.full([2], 1.0, { dtype: 'weakfloat' })
    assert(explicit.dtype === 'float32', 'an explicit weak fill commits at storage')
    assertClose(await explicit.toArray(), [1, 1])
    const truncated = new Tensor([2.5, -3.5]).cast('weakint').cast('float32')
    assertClose(await truncated.toArray(), [2, -3])
    const wide = new Tensor([2 ** 40])
    assert(wide.dtype === 'int64', 'wide lists require 64-bit storage')
    assertClose(Array.from(await wide.toArray(), Number), [2 ** 40])
    assertClose(Array.from(await new Tensor(2 ** 40).reshape([1]).toArray(), Number), [2 ** 40])
    let weakEmptyRejected = false
    try { Tensor.empty([2], { dtype: 'weakfloat' }) } catch (_) { weakEmptyRejected = true }
    assert(weakEmptyRejected, 'explicit weak empty storage must be rejected')
  })

  await test('arange', async () => {
    const t = Tensor.arange(4)
    assertClose(await t.toArray(), [0, 1, 2, 3])
  })

  await test('eye', async () => {
    const t = Tensor.eye(2)
    assertClose(await t.toArray(), [1, 0, 0, 1])
  })

  await test('pure constructors store the pinned device-free root', async () => {
    const values = [
      Tensor.full([2, 3], 2, { buffer: false }),
      Tensor.arange(4),
      Tensor.linspace(0, 1, 4),
      Tensor.eye(3)
    ]
    for (const value of values) {
      assert(value.uopPhysical, 'pure constructor must store a physical root')
      assert(value.uopLogical, 'pure constructor must store a logical root')
      assert(
        value.uopPhysical.key === value.uopLogical.key,
        'pure constructor roots must be the same UOp'
      )
    }
    const arange = values[1]
    const moved = arange.to('cuda')
    assert(moved.uop.key === arange.uop.key, 'device-free Tensor.to must preserve the root')
  })

  await test('internal scalars store typed current roots', async () => {
    const cases = [
      [Tensor.empty([2], { dtype: 'bool' }), true, 'bool'],
      [Tensor.empty([2], { dtype: 'int32' }), 7, 'weakint'],
      [Tensor.empty([2], { dtype: 'float32' }), 1, 'weakint']
    ]
    for (const [source, value, dtype] of cases) {
      const scalar = source._ensureTensor(value)
      assert(scalar.dtype === dtype, `expected ${dtype}, got ${scalar.dtype}`)
      assert(
        scalar.uopLogical.op === pg._core.ops.CONST,
        'internal scalar logical root must be CONST'
      )
      assert(
        scalar.uopPhysical.op === pg._core.ops.CONST,
        'internal scalar physical root must be CONST'
      )
      assert(
        scalar.uopLogical.key === scalar.uopPhysical.key,
        'internal scalar roots must be the same UOp'
      )
    }
  })

  // -- Lazy RNG --
  console.log('\n-- Lazy RNG --')

  await test('sampleLogits threshold ties and advancing seeded RNG', async () => {
    const logits = new Tensor(Array.from({ length: 512 }, () => [2, 2, 2, -20]), { dtype: 'float32' })
    Tensor.manual_seed(321)
    const firstTensor = logits.sampleLogits({ topK: 2 })
    assertShape(firstTensor.shape, [512])
    const first = Array.from(await firstTensor.toArray())
    Tensor.manual_seed(321)
    const repeat = logits.sampleLogits({ topK: 2 })
    assertClose(Array.from(await repeat.toArray()), first, 0)
    const next = logits.sampleLogits({ topK: 2 })
    const second = Array.from(await next.toArray())
    assert(second.some((value, i) => value !== first[i]), 'RNG must advance')
    const counts = [0, 0, 0, 0]
    for (const value of first) counts[value]++
    assert(counts[3] === 0 && counts.slice(0, 3).every(n => n > 120 && n < 220), `bad counts: ${counts}`)
    for (const topK of [-1, 5, 1.5]) {
      let rejected = false
      try { logits.sampleLogits({ topK }) } catch (_) { rejected = true }
      assert(rejected, `accepted topK=${topK}`)
    }
    for (const tensor of [logits, firstTensor, repeat, next]) tensor.dispose()
  })

  await test('sampleLogits rank and threshold selection match sorting with identical noise', async () => {
    for (const width of [17, 1024, 1025]) {
      const k = Math.min(40, width - 1)
      const logits = new Tensor([Array.from({ length: width }, (_, i) => (i * 13 % 17) - 8)], { dtype: 'float32' })
      Tensor.manual_seed(913)
      const actual = logits.sampleLogits({ temperature: 0.7, topK: k })
      const values = Array.from(await actual.toArray())
      Tensor.manual_seed(913)
      const u = Tensor.rand(1, width).maximum(1e-12)
      const [sorted, indices] = logits.topk(k)
      const threshold = sorted.shrink([[0, 1], [k - 1, k]])
      const scores = logits.div(0.7).sub(u.log().neg().log())
      const expected = logits.ge(threshold).where(scores, -Infinity).argmax(-1)
      assertClose(Array.from(await expected.toArray()), values, 0)
      for (const tensor of [logits, actual, u, sorted, indices, threshold, scores, expected]) tensor.dispose()
    }
  })

  await test('sampleLogits preserves transformer Gumbel formula', async () => {
    const logits = new Tensor(Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => (i * 8 + j) / 16)))
    Tensor.manual_seed(42)
    const actual = logits.sampleLogits({ temperature: 0.7, keepdim: true })
    const values = Array.from(await actual.toArray())
    Tensor.manual_seed(42)
    const u = Tensor.rand(8, 8).maximum(1e-12)
    const expected = logits.div(0.7).sub(u.log().neg().log()).argmax(-1, true)
    assertShape(actual.shape, [8, 1])
    assertClose(Array.from(await expected.toArray()), values, 0)
    for (const tensor of [logits, actual, u, expected]) tensor.dispose()
  })

  await test('sampleLogits Model checkpoint preserves advancing RNG', async () => {
    Tensor.manual_seed(42)
    const x = Tensor.empty([32, 8])
    let model, restored
    try {
      model = await pg.Model.fromCallableAsync(({ x }) => x.sampleLogits({ topK: 3 }), { inputs: { x } })
      const input = new Float32Array(256)
      const first = (await model.forwardAsync({ x: input })).output
      restored = pg.Model.load(await model.saveAsync())
      const second = (await model.forwardAsync({ x: input })).output
      const resumed = (await restored.forwardAsync({ x: input })).output
      assertClose(Array.from(second), Array.from(resumed), 0)
      assert(Array.from(first).some((v, i) => v !== second[i]), 'captured RNG did not advance')
    } finally {
      if (restored) await restored.dispose()
      if (model) await model.dispose()
      x.dispose()
    }
  })

  await test('rand uniform [0,1)', async () => {
    Tensor.manual_seed(42)
    const t = Tensor.rand(100)
    const arr = await t.toArray()
    assert(arr.length === 100, `Expected 100 elements, got ${arr.length}`)
    let min = arr[0], max = arr[0]
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] < min) min = arr[i]
      if (arr[i] > max) max = arr[i]
    }
    assert(min >= 0 && max < 1, `Out of range: min=${min}, max=${max}`)
  })

  await test('uniform supports bounds and rejects empty intervals', async () => {
    Tensor.manual_seed(42)
    const arr = await Tensor.uniform(100, { low: -2, high: 3 }).toArray()
    assert(arr.every(value => value >= -2 && value < 3), 'uniform value outside requested range')
    let rejected = false
    try {
      Tensor.uniform(2, { low: 1, high: 1 })
    } catch (error) {
      rejected = String(error && error.message).includes('low < high')
    }
    assert(rejected, 'uniform should reject an empty interval')
  })

  await test('scaled_uniform matches the pinned initializer expression', async () => {
    Tensor.manual_seed(42)
    const actual = Tensor.scaled_uniform(2, 3)
    Tensor.manual_seed(42)
    const expected = Tensor.uniform(2, 3, { low: -1, high: 1 }).mul(6 ** -0.5)
    const [a, b] = await Promise.all([actual.toArray(), expected.toArray()])
    assert(a.length === b.length && a.every((value, i) => value === b[i]),
      'scaled_uniform values must match the pinned expression')
  })

  await test('glorot_uniform matches the pinned initializer expression', async () => {
    const bound = Math.sqrt(6 / (2 + 3))
    Tensor.manual_seed(42)
    const actual = Tensor.glorot_uniform(2, 3)
    Tensor.manual_seed(42)
    const expected = Tensor.uniform(2, 3, { low: -bound, high: bound })
    const [a, b] = await Promise.all([actual.toArray(), expected.toArray()])
    assert(a.length === b.length && a.every((value, i) => value === b[i]),
      'glorot_uniform values must match the pinned expression')
  })

  await test('randn gaussian', async () => {
    Tensor.manual_seed(99)
    const t = Tensor.randn(1000)
    const arr = await t.toArray()
    let sum = 0
    for (let i = 0; i < arr.length; i++) sum += arr[i]
    const mean = sum / arr.length
    assert(Math.abs(mean) < 0.3, `Mean too far from 0: ${mean}`)
  })

  await test('rand deterministic with seed', async () => {
    Tensor.manual_seed(1337)
    const a = await Tensor.rand(8).toArray()
    Tensor.manual_seed(1337)
    const b = await Tensor.rand(8).toArray()
    for (let i = 0; i < 8; i++) {
      assert(a[i] === b[i], `Not deterministic at [${i}]: ${a[i]} vs ${b[i]}`)
    }
    const expected = [
      0.4886598587036133, 0.3479880094528198, 0.6593245267868042,
      0.6364744901657104, 0.4711652994155884, 0.14146876335144043,
      0.27809083461761475, 0.049955129623413086
    ]
    for (let i = 0; i < expected.length; i++) {
      assert(a[i] === expected[i], `Pinned RNG mismatch at [${i}]: ${a[i]} vs ${expected[i]}`)
    }
  })

  await test('rand concatenation keeps vector gated-load alternatives executable', async () => {
    Tensor.manual_seed(201)
    const first = Tensor.rand(8), second = Tensor.rand(8)
    const joined = await first.cat(second).toArrayAsync()
    const expected = [...await first.toArrayAsync(), ...await second.toArrayAsync()]
    assertClose(joined, expected, 0)
  })

  // -- Float64 --
  console.log('\n-- Float64 --')

  // tinygrad gates backend dtype tests through is_dtype_supported. Polygrad's
  // WebGPU caps likewise advertise no f64 because WGSL has no f64 shader type.
  await testIf(supportsF64, 'f64: creation', async () => {
    const t = new Tensor([1.5, 2.5, 3.5], { dtype: 'float64' })
    assertClose(await t.toArray(), [1.5, 2.5, 3.5])
  })

  await testIf(supportsF64, 'f64: zeros', async () => {
    const t = Tensor.zeros(3, { dtype: 'float64' })
    assertClose(await t.toArray(), [0, 0, 0])
  })

  await testIf(supportsF64, 'f64: ones', async () => {
    const t = Tensor.ones(2, { dtype: 'float64' })
    assertClose(await t.toArray(), [1, 1])
  })

  await testIf(supportsF64, 'f64: add', async () => {
    const a = new Tensor([1, 2, 3], { dtype: 'float64' })
    const b = new Tensor([4, 5, 6], { dtype: 'float64' })
    const arr = await a.add(b).toArray()
    console.log('DEBUG f64 add', Array.from(arr))
    assertClose(arr, [5, 7, 9])
  })

  await testIf(supportsF64, 'f64: mul', async () => {
    const a = new Tensor([2, 3], { dtype: 'float64' })
    const b = new Tensor([4, 5], { dtype: 'float64' })
    const arr = await a.mul(b).toArray()
    console.log('DEBUG f64 mul', Array.from(arr))
    assertClose(arr, [8, 15])
  })

  await testIf(supportsF64, 'f64: sum', async () => {
    const t = new Tensor([1, 2, 3], { dtype: 'float64' })
    const v = await t.sum().item()
    console.log('DEBUG f64 sum', v)
    assert(Math.abs(v - 6) < 1e-10, `Expected 6, got ${v}`)
  })

  await testIf(supportsF64, 'f64: backward', async () => {
    const a = new Tensor([1, 2, 3], { dtype: 'float64' })
    const b = new Tensor([4, 5, 6], { dtype: 'float64' })
    const loss = a.mul(b).sum()
    await loss.backward()
    assert(a.grad, 'grad is null')
    assertClose(await a.grad.toArray(), [4, 5, 6])
  })

  await test('f64: integer list still infers int32', async () => {
    const a = new Tensor([1, 2, 3])
    assert(a.dtype === 'int32', `expected int32, got ${a.dtype}`)
  })

  // -- Kernel cache consistency --
  console.log('\n-- Cache consistency --')

  await test('repeated realize produces identical results', async () => {
    // Exercises the in-memory schedule cache + disk cache (native) or
    // WASM step plan cache. Same graph structure, same data = same result.
    const a = new Tensor([1, 2, 3, 4])
    const b = new Tensor([10, 20, 30, 40])
    const r1 = await a.add(b).toArray()
    const r2 = await (new Tensor([1, 2, 3, 4])).add(new Tensor([10, 20, 30, 40])).toArray()
    const r3 = await (new Tensor([1, 2, 3, 4])).add(new Tensor([10, 20, 30, 40])).toArray()
    assertClose(r1, [11, 22, 33, 44])
    assertClose(r2, [11, 22, 33, 44])
    assertClose(r3, [11, 22, 33, 44])
  })

  await test('realize retargets live tensors sharing lazy root', async () => {
    const a = new Tensor([1])
    await a.realize()
    const x1 = a.add(1)
    const x2 = a.add(1)
    assert(x1.uop.key === x2.uop.key, 'lazy roots should be hash-consed together')

    await x1.realize()

    assert(x1.uop.key !== x2.uop.key, 'distinct results need separate destinations')
    assert(x1.uop.buffer.key !== x2.uop.buffer.key, 'distinct results must isolate writes')
    await x1.assign(x1.add(10)).realize()
    assertClose(await x1.toArray(), [12])
    assertClose(await x2.toArray(), [2])
  })

  await test('realize rewrites downstream live graph', async () => {
    const a = new Tensor([1])
    await a.realize()
    const x = a.add(1)
    const y = x.add(2)
    const oldYKey = y.uop.key

    await x.realize()

    assert(y.uop.key !== oldYKey, 'downstream graph should be rewritten through realized x')
    assertClose(await y.toArray(), [4])
  })

  await test('separate realizes do not alias buffers', async () => {
    const a = new Tensor([1])
    await a.realize()
    const y1 = await a.add(1).realize()
    const y2 = await a.add(1).realize()

    assert(y1.uop.buffer.key !== y2.uop.buffer.key, 'separate materializations should get separate buffers')
    assertClose(await y1.toArray(), [2])
    assertClose(await y2.toArray(), [2])
  })

  await test('to keeps separate realized same-logical occurrences', async () => {
    // Keep this cross-device under every suite default. Pinned Tensor.to
    // returns self for a same-device request (tensor.py:327-335).
    const a = new Tensor([1], { device: 'cpu' })
    await a.realize()
    const x1 = await a.add(1).realize()
    const x2 = await a.add(1).realize()
    assert(x1.uop.buffer.key !== x2.uop.buffer.key, 'separate materializations should stay distinct')

    // The preserved logical expression can be shared, but placement must see
    // the occurrence-specific realized source when .to(device) creates a fact.
    const x1Cuda = x1.to('cuda')
    const x2Cuda = x2.to('cuda')
    assert(x1Cuda.uop.op === pg._core.ops.COPY, 'x1.to(cuda) should be an eager COPY')
    assert(x2Cuda.uop.op === pg._core.ops.COPY, 'x2.to(cuda) should be an eager COPY')
    assert(x1Cuda.uop.buffer === null, 'an unrealized COPY should not claim buffer identity')
    assert(x2Cuda.uop.buffer === null, 'an unrealized COPY should not claim buffer identity')
    assert(
      x1Cuda.uop.src[0].buffer.key === x1.uop.buffer.key,
      'x1.to(cuda) COPY should point at x1 buffer'
    )
    assert(
      x2Cuda.uop.src[0].buffer.key === x2.uop.buffer.key,
      'x2.to(cuda) COPY should point at x2 buffer'
    )
    assert(
      x1Cuda.uop.src[0].buffer.key !== x2Cuda.uop.src[0].buffer.key,
      'to(cuda) COPY sources should not alias'
    )

    const y1 = x1Cuda.add(1)
    const y2 = x2Cuda.add(1)
    assert(y1.uop.key !== y2.uop.key, 'downstream graphs should use distinct occurrence sources')
  })

  await test('nested to keeps realized current and export logical separate', async () => {
    const x = await new Tensor([1]).add(1).realize()
    const xBase = x.to('cpu')
    const xCuda = xBase.to('cuda')
    const xCpu = xCuda.to('cpu')

    // Pinned Tensor.to (tensor.py:327-335) keeps both device moves as exact
    // current COPY occurrences. Polygrad additionally preserves the approved
    // portable logical twin.
    assert(xCuda.uop.op === pg._core.ops.COPY, 'CUDA move should be an eager COPY')
    assert(xCuda.uop.src[0].key === xBase.uop.key, 'CUDA COPY should use the CPU occurrence')
    assert(xCpu.uop.op === pg._core.ops.COPY, 'CPU roundtrip should be an eager COPY')
    assert(xCpu.uop.src[0].key === xCuda.uop.key, 'CPU COPY should use the CUDA occurrence')
    assert(xCpu.uop.key !== x.uop.key, 'roundtrip COPY should stay occurrence-distinct')
    assert(xCpu.uopPhysical.key === xCpu.uop.key, 'physical root should be the current COPY')
    assert(xCpu.uopLogical.key === x.uopLogical.key, 'nested to should preserve export logical root')

    const y = xCpu.add(1)
    assert(y.device === 'CPU', 'downstream value should keep selected CPU placement')
    assert(y.uop.key !== xCpu.uop.key, 'downstream value should build a new current graph')

    // Pinned Tensor.alu consumes ordered current roots (tensor.py:128-140).
    // Sharing one portable logical X must not collapse the second occurrence.
    const mixed = xBase.add(xCpu)
    assert(mixed.uop.op === pg._core.ops.ADD, 'mixed result should be ADD')
    assert(mixed.uop.src[0].key === xBase.uop.key, 'first ADD input should be CPU occurrence')
    assert(mixed.uop.src[1].key === xCpu.uop.key, 'second ADD input should be CPU COPY')
    assert(mixed.uop.src[1].src[0].key === xCuda.uop.key, 'CPU COPY should contain CUDA COPY')
    assert(
      mixed.uop.src[1].src[0].src[0].key === xBase.uop.key,
      'CUDA COPY should contain CPU occurrence'
    )
    assert(mixed.uopLogical.src[0].key === x.uopLogical.key, 'logical lhs should be X')
    assert(mixed.uopLogical.src[1].key === x.uopLogical.key, 'logical rhs should be X')
  })

  await test('composite ops preserve repeated logical physical occurrences', async () => {
    // Pinned composite methods consume ordered Tensor.uop occurrences. Two
    // logical aliases must not become one substitution key.
    const x = await new Tensor([0, 0, 0, 0], { device: 'cpu', dtype: 'float32' })
      .reshape(1, 1, 2, 2).realize()
    const movedWeight = x.to('cuda').to('cpu')
    const conv = x.conv2d(movedWeight)
    assert(
      countGraphOp(conv.uop, pg._core.ops.COPY) === 2,
      'conv2d should retain the nested COPY weight occurrence'
    )
    assert(
      countGraphOp(conv.uop, pg._core.ops.EXPAND) === 1,
      'single-output conv2d should elide the no-op channel EXPAND'
    )

    const bnX = await new Tensor([0, 0, 0], { device: 'cpu', dtype: 'float32' })
      .reshape(1, 3, 1, 1).realize()
    const stat = await new Tensor([0, 0, 0], { device: 'cpu', dtype: 'float32' }).realize()
    const movedInvstd = stat.to('cuda').to('cpu')
    const bn = bnX.batchnorm(null, null, stat, movedInvstd, 1)
    assert(
      countGraphOp(bn.uop, pg._core.ops.COPY) === 2,
      'batchnorm should retain the nested COPY invstd occurrence'
    )

    const minX = await new Tensor([1], { device: 'cpu', dtype: 'float32' }).realize()
    const minMoved = minX.to('cuda').to('cpu')
    const minimum = minX.minimum(minMoved)
    assert(
      countGraphOp(minimum.uop, pg._core.ops.COPY) === 2,
      'minimum should retain the nested COPY right occurrence'
    )
    assert(minimum.uop.op === pg._core.ops.MUL, 'minimum should end with inverse MUL')
    const maximum = minimum.uop.src[0]
    assert(maximum.op === pg._core.ops.MAX, 'minimum should contain ordered MAX')
    assert(maximum.src[0].src[0].key === minX.uop.key, 'minimum lhs occurrence mismatch')
    assert(maximum.src[1].src[0].key === minMoved.uop.key, 'minimum rhs occurrence mismatch')

  })

  await test('repeated fused chain produces identical results', async () => {
    // Fused multi-op chain through cache: (a+b)*a-b
    const a = [2, 3, 4]
    const b = [1, 1, 1]
    const expected = [(2+1)*2-1, (3+1)*3-1, (4+1)*4-1]
    for (let i = 0; i < 3; i++) {
      const ta = new Tensor(a), tb = new Tensor(b)
      const r = await ta.add(tb).mul(ta).sub(tb).toArray()
      assertClose(r, expected)
    }
  })

  // -- Missing math ops --
  console.log('\n-- Missing math ops --')

  await test('pow integer', async () => {
    const t = new Tensor([2, 3, 4])
    const r = t.pow(2)
    assertClose(await r.toArray(), [4, 9, 16])
  })

  await test('pow float', async () => {
    const t = new Tensor([4, 9, 16])
    const r = t.pow(0.5)
    assertClose(await r.toArray(), [2, 3, 4])
  })

  await test('movement minimum owners: shrink bounds', async () => {
    const x = new Tensor([1, 2, 3, 4])
    for (const bounds of [[2, 5], [0, 5], [5, 5], [-1, 3], [2, 1]]) {
      let rejected = false
      try { x.shrink([bounds]) } catch (_) { rejected = true }
      assert(rejected, `shrink must reject ${bounds}`)
    }
    assertClose(await x.shrink([[1, 3]]).toArray(), [2, 3], 0)
    assertShape(x.shrink([[4, 4]]).shape, [0])
    assertClose(await x.pad([[2, 1]]).toArray(), [0, 0, 1, 2, 3, 4, 0], 0)
  })

  await test('movement minimum owners: boolean binary XOR and unary CMPEQ', async () => {
    const x = new Tensor([false, false, true, true], {dtype: 'bool'})
    const y = new Tensor([false, true, false, true], {dtype: 'bool'})
    const out = x.minimum(y)
    for (const root of [out.uopLogical, out.uopPhysical]) {
      assert(root.op === pg._core.ops.XOR, 'minimum inverse must use XOR')
      const maximum = root.src[0]
      assert(maximum.op === pg._core.ops.MAX)
      assert(maximum.src.every(s => s.op === pg._core.ops.XOR))
    }
    assertClose(await out.toArray(), [0, 0, 0, 1], 0)
    assert(x.min().uopPhysical.op === pg._core.ops.CMPEQ)
    assertClose(await x.minimum(true).toArray(), [0, 0, 1, 1], 0)
  })

  await test('padded integer scan keeps valid divisors', async () => {
    for (const n of [3, 5, 7, 10]) {
      const a = Array.from({length: n}, (_, i) => i - n)
      const b = a.map((_, i) => 2 + i % 3)
      const x = new Tensor(a), y = new Tensor(b)
      const mod = x.mod(y), div = x.div(y, 'trunc')
      try {
        for (const [out, terms] of [[mod, a.map((v, i) => ((v % b[i]) + b[i]) % b[i])],
                                    [div, a.map((v, i) => Math.trunc(v / b[i]))]]) {
          const scan = out.cumsum()
          try { assertClose(await scan.toArray(), terms.map((_, i) => terms.slice(0, i + 1).reduce((s, v) => s + v, 0)), 0) }
          finally { scan.dispose() }
        }
      } finally { div.dispose(); mod.dispose(); y.dispose(); x.dispose() }
    }
  })

  await test('signed arithmetic preserves wrapping before consumers', isolatedRuntime(async rt => {
    const T = rt.Tensor
    for (const bits of [8, 16, 32]) {
      const half = 2 ** (bits - 1), modulus = 2 ** bits
      const values = [-half, -half + 1, -11, -1, 0, 1, half - 10, half - 1]
      const wrap = value => ((value + half) % modulus + modulus) % modulus - half
      const x = new T(values, {dtype: `int${bits}`})
      for (const [operation, oracle] of [
        [v => v.add(10), v => v + 10], [v => v.sub(10), v => v - 10],
        [v => v.mul(2), v => v * 2], [v => v.neg(), v => -v],
        [v => v.lshift(1), v => v * 2],
      ]) {
        const expected = values.map(v => wrap(oracle(v)))
        const fused = operation(x).lt(0)
        const widened = operation(x).cast('int32')
        const stored = operation(x)
        try {
          assertClose(await fused.toArray(), expected.map(v => Number(v < 0)), 0)
          assertClose(await widened.toArray(), expected, 0)
          await stored.realize()
          const materialized = stored.lt(0)
          try { assertClose(await materialized.toArray(), expected.map(v => Number(v < 0)), 0) }
          finally { materialized.dispose() }
        } finally { fused.dispose(); widened.dispose(); stored.dispose() }
      }
      x.dispose()
    }
  }))

  const integerDivisionOps = [
    ['trunc', (x, y) => x.div(y, 'trunc')], ['floor', (x, y) => x.floorDiv(y)],
    ['mod', (x, y) => x.mod(y)], ['fmod', (x, y) => x.fmod(y)],
  ]
  const remainderOp = name => name === 'mod' || name === 'fmod'

  await test('large gather skips unselected divisions', isolatedRuntime(async rt => {
    const data = Int32Array.from({length: 38178}, (_, i) => i)
    const denominators = new Int32Array(data.length)
    denominators[2] = denominators[7] = 1
    const source = await new rt.Tensor(data).realizeAsync()
    const divisor = await new rt.Tensor(denominators).realizeAsync()
    const index = await new rt.Tensor(new Int32Array([2, 7])).realizeAsync()
    try {
      for (const [name, op] of integerDivisionOps) {
        const computed = op(source, divisor)
        const out = computed.gather(0, index)
        try {
          assertClose(await out.toArrayAsync(), remainderOp(name) ? [0, 0] : [2, 7], 0)
        } finally { out.dispose(); computed.dispose() }
      }
      assertClose(await source.toArrayAsync(), Array.from(data), 0)
    } finally { index.dispose(); divisor.dispose(); source.dispose() }
  }))

  await testIf(backend === 'interp', 'diagnostics: failed mutation poisons aliases', isolatedRuntime(async rt => {
    const x = await new rt.Tensor(new Int32Array([5, 6])).realizeAsync()
    const view = x.detach()
    const src = await new rt.Tensor(new Float32Array([1, Infinity])).realizeAsync()
    const update = src.cast('int32')
    try {
      let failure
      try { await x.assign(update).realizeAsync() } catch (e) { failure = e }
      assert(failure && failure.diagnostic.outcome === 2, 'missing mutation diagnostic')
      const snapshot = JSON.stringify(failure.diagnostic)
      for (const t of [x, view]) {
        let rejected = false
        try { await t.toArrayAsync() } catch (_) { rejected = true }
        assert(rejected, 'failed output remains unreadable')
      }
      const control = new rt.Tensor(new Int32Array([5]))
      try { assertClose(await control.toArrayAsync(), [5], 0) } finally { control.dispose() }
      assert(JSON.stringify(failure.diagnostic) === snapshot)
    } finally { update.dispose(); src.dispose(); view.dispose(); x.dispose() }
  }))

  await testIf(backend === 'wasm', 'diagnostics: Wasm memory trap is not mislabeled arithmetic', isolatedRuntime(async rt => {
    const x = await new rt.Tensor(new Float32Array([1, 2])).realize()
    const warm = x.add(9)
    await warm.realize()
    const cache = rt._core.Module._polyKernelCache
    const entries = cache.filter(entry => entry && entry.launch)
    const saved = entries.map(entry => entry.launch)
    let value, error
    try {
      for (const entry of entries) entry.launch = () => { throw new WebAssembly.RuntimeError('injected memory access out of bounds') }
      value = x.add(9)
      try { await value.toArray() } catch (e) { error = e }
      assert(error && error.code === 'WASM_EXECUTION_TRAP', 'typed runtime trap')
      assert(error.diagnostic.message === 'injected memory access out of bounds', 'original trap message')
      assert(error.diagnostic.native_domain === 'wasm.trap', 'do not invent an arithmetic cause')
      assert(!(error.diagnostic.flags & 2), 'no invented numeric trap code')
    } finally {
      entries.forEach((entry, i) => { entry.launch = saved[i] })
      if (value) value.dispose()
      warm.dispose(); x.dispose()
    }
  }))

  await testIf(backend === 'cpu', 'diagnostics: compiler launch errno reaches Node', isolatedRuntime(async rt => {
    const x = await new rt.Tensor(new Float32Array([1, 2])).realize()
    const cc = process.env.CC, cache = process.env.POLY_CACHE
    let value, error
    try {
      process.env.CC = '/polygrad-missing-compiler/cc'
      process.env.POLY_CACHE = '0'
      value = x.add(3)
      try { await value.toArray() } catch (e) { error = e }
      assert(error && error.code === 'COMPILER_LAUNCH_FAILED', 'missing executable retains its cause')
      assert(error.diagnostic.native_domain === 'errno' && error.diagnostic.native_code === 2, 'ENOENT survives')
      assert(error.diagnostic.outcome === 1, 'compile failure has not executed the kernel')
    } finally {
      if (cc === undefined) delete process.env.CC; else process.env.CC = cc
      if (cache === undefined) delete process.env.POLY_CACHE; else process.env.POLY_CACHE = cache
      if (value) value.dispose()
    }
    const valid = x.add(4)
    try { assertClose(await valid.toArray(), [5, 6], 0) }
    finally { valid.dispose(); x.dispose() }
  }))

  await testIf(backend === 'cpu', 'diagnostics: Model preserves compiler cause and owner', isolatedRuntime(async rt => {
    const model = rt.models.MLP({layers:[2, 1]})
    const peer = rt.models.MLP({layers:[2, 1]})
    const cc = process.env.CC, cache = process.env.POLY_CACHE
    let error
    try {
      process.env.CC = '/polygrad-missing-compiler/cc'
      process.env.POLY_CACHE = '0'
      try { model.call('forward', {x:new Float32Array([1, 2])}) } catch (failure) { error = failure }
    } finally {
      if (cc === undefined) delete process.env.CC; else process.env.CC = cc
      if (cache === undefined) delete process.env.POLY_CACHE; else process.env.POLY_CACHE = cache
    }
    try {
      assert(error && error.code === 'COMPILER_LAUNCH_FAILED', 'Model lost compiler cause: ' + error)
      assert(error.diagnostic.native_domain === 'errno' && error.diagnostic.native_code === 2)
      const snapshot = JSON.stringify(error.diagnostic)
      assert(rt._core.model.lastError(peer._handle).severity === 0, 'peer was contaminated')
      model.call('forward', {x:new Float32Array([1, 2])})
      assert(rt._core.model.lastError(model._handle).severity === 0, 'successful retry retained failure')
      assert(JSON.stringify(error.diagnostic) === snapshot)
    } finally { model.dispose(); peer.dispose() }
  }))

  await testIf(pg.device === 'webgpu', 'diagnostics: readback cause survives mapping and recovery', isolatedRuntime(async rt => {
    const x = await new rt.Tensor(new Float32Array([1, 2])).realizeAsync()
    const state = rt._core.Module.__polygradWebGpuState
    const proto = Object.getPrototypeOf(state.buffers.values().next().value)
    const original = proto.mapAsync
    let error
    try {
      proto.mapAsync = async function() { throw new DOMException('diagnostic map failure', 'OperationError') }
      try { await x.toArrayAsync() } catch (failure) { error = failure }
    } finally { proto.mapAsync = original }
    try {
      assert(error && error.code === 'WEBGPU_VALIDATION_FAILED', 'readback cause missing: ' + error)
      assert(error.diagnostic.phase === 'buffer.webgpu.read')
      assert(error.diagnostic.native_domain === 'OperationError')
      assert(error.message === 'diagnostic map failure')
      const snapshot = JSON.stringify(error.diagnostic)
      assertClose(await x.toArrayAsync(), [1, 2])
      assert(JSON.stringify(error.diagnostic) === snapshot)
    } finally { x.dispose() }
  }))

  await test('integer division: zero divisors and continued Runtime use', isolatedRuntime(async rt => {
    const T = rt.Tensor
    for (const [name, op] of integerDivisionOps) {
      for (const kind of ['tensor', 'literal', 'full', 'computed']) {
        const x = new T(new Int32Array([7, -7]))
        const source = new T(new Int32Array([2, 2]))
        const zero = kind === 'literal' ? 0 : kind === 'full' ? T.full([2], 0, {dtype:'int32'})
          : kind === 'computed' ? source.sub(source) : new T(new Int32Array([0, 0]))
        const out = op(x, zero)
        try {
          assertClose(await out.toArray(), remainderOp(name) ? [7, -7] : [0, 0], 0)
          assertClose(await x.add(1).toArray(), [8, -6], 0)
        } finally {
          out.dispose(); if (zero && typeof zero !== 'number') zero.dispose()
          source.dispose(); x.dispose()
        }
      }
    }
  }))

  await test('integer division: unsigned high bits and zero divisors', isolatedRuntime(async rt => {
    const x = new rt.Tensor(new Uint32Array([0xffffffff, 0x80000000, 0, 7]))
    const y = new rt.Tensor(new Uint32Array([0, 2, 0, 3]))
    for (const [name, op] of integerDivisionOps) {
      const out = op(x, y)
      try {
        assertClose(await out.toArrayAsync(), remainderOp(name) ? [0xffffffff, 0, 0, 1] : [0, 0x40000000, 0, 2], 0)
      } finally { out.dispose() }
    }
    x.dispose(); y.dispose()
  }))

  await test('integer division: signed minimum overflow and nearby controls', isolatedRuntime(async rt => {
    const T = rt.Tensor
    for (const dtype of ['int8', 'int16', 'int32']) {
      const bits = Number(dtype.slice(3)), minimum = -(2 ** (bits - 1))
      for (const [name, op] of integerDivisionOps) {
        const x = new T([minimum], {dtype}), y = new T([-1], {dtype})
        const out = op(x, y)
        try {
          assertClose(await out.toArray(), [remainderOp(name) ? 0 : minimum], 0)
          const valid = new T([minimum + 1], {dtype}), divisor = new T([-1], {dtype})
          const control = op(valid, divisor)
          try { assertClose(await control.toArray(), [name === 'mod' || name === 'fmod' ? 0 : -minimum - 1], 0) }
          finally { control.dispose(); divisor.dispose(); valid.dispose() }
        } finally { out.dispose(); y.dispose(); x.dispose() }
      }
    }
  }))

  await test('integer division: JIT replay with zero divisors', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const x = new T(new Int32Array([7, -7])), y = new T(new Int32Array([2, 2]))
    const fn = rt.jit((a, b) => a.div(b, 'trunc'))
    try {
      for (let i = 0; i < 3; i++) assertClose(await (await fn(x, y)).toArray(), [3, -3], 0)
      await y.copyFrom(new Int32Array([0, 0]))
      assertClose(await (await fn(x, y)).toArray(), [0, 0], 0)
      await y.copyFrom(new Int32Array([-1, 2]))
      assertClose(await (await fn(x, y)).toArray(), [-7, -3], 0)
      assertClose(await x.add(1).toArray(), [8, -6], 0)
    } finally { fn.dispose(); y.dispose(); x.dispose() }
  }))

  await test('integer division: mutation updates aliases', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const x = new T(new Int32Array([7, -7, 7, -7, 7]))
    const y = new T(new Int32Array([2, 2, 2, 2, 0]))
    const target = new T(new Int32Array([99, 99, 99, 99, 99]))
    await target.realize()
    const alias = target.detach(); await alias.realize()
    const quotient = x.div(y, 'trunc')
    try {
      target.assign(quotient)
      await target.realize()
      for (const t of [target, alias]) assertClose(await t.toArray(), [3, -3, 3, -3, 0], 0)
      assertClose(await x.add(1).toArray(), [8, -6, 8, -6, 8], 0)
    } finally { quotient.dispose(); alias.dispose(); target.dispose(); y.dispose(); x.dispose() }
  }))

  await test('integer division: masked lanes and signed minimum on JIT replay', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const a = new T(new Int32Array([-2147483648, -7, 7, 10]))
    const good = new T(new Int32Array([2, 2, 2, 2]))
    const edge = new T(new Int32Array([-1, 0, 0, 3]))
    for (const [name, op] of integerDivisionOps) {
      const fn = rt.jitAsync((x, d) => op(x, d))
      try {
        await fn(a, good)
        await fn(a, good)
        const got = await fn(a, edge)
        assertClose(await got.toArrayAsync(), remainderOp(name) ? [0, -7, 7, 1] : [-2147483648, 0, 0, 3], 0)
        const masked = edge.ne(0).where(op(a, edge), 7)
        try { assertClose(await masked.toArrayAsync(), remainderOp(name) ? [0, 7, 7, 1] : [-2147483648, 7, 7, 3], 0) }
        finally { masked.dispose() }
      } finally { await fn.dispose() }
    }
    a.dispose(); good.dispose(); edge.dispose()
  }))

  await test('integer division: live identities and lazy dead values', isolatedRuntime(async rt => {
    const T = rt.Tensor
    for (const kind of ['divide-self', 'mod-self', 'minimum-literal']) {
      const x = new T(new Int32Array([kind === 'minimum-literal' ? -2147483648 : 0]))
      const out = kind === 'divide-self' ? x.floorDiv(x) : kind === 'mod-self' ? x.mod(x) : x.floorDiv(-1)
      try { assertClose(await out.toArray(), [kind === 'minimum-literal' ? -2147483648 : 0], 0) }
      finally { out.dispose(); x.dispose() }
    }
    const x = new T(new Int32Array([7])), y = new T(new Int32Array([0]))
    const dead = x.div(y, 'trunc').mul(0)
    try { assertClose(await dead.toArray(), [0], 0) }
    finally { dead.dispose(); y.dispose(); x.dispose() }
  }))

  await test('clip finite bounds', async () => {
    const x = new Tensor([-2, 0, 0.5, 1, 2], {dtype: 'float32'})
    const out = x.clip(0, 1)
    try { assertClose(await out.toArray(), [0, 0, 0.5, 1, 1], 0) }
    finally { out.dispose(); x.dispose() }
  })

  // Pinned WGSLRenderer emits the same compare/select chain. WGSL finite-math
  // assumptions allow clip(NaN) to lose NaN, as with the truthiness case below.
  await testIf(pg.device !== 'webgpu', 'NaN clip preserves unordered comparison (outside WGSL finite math)', async () => {
    const x = new Tensor([NaN], {dtype: 'float32'})
    const out = x.clip(0, 1)
    try {
      const value = (await out.toArray())[0]
      assert(Number.isNaN(value), `expected NaN, got ${value}`)
    }
    finally { out.dispose(); x.dispose() }
  })

  await test('RNG policy transitions preserve the stream', async () => {
    for (const method of ['rand', 'randn']) {
      for (const initial of ['always', 'until_realize']) {
        Tensor.manual_seed(42)
        const expected = []
        for (let i = 0; i < 3; i++) {
          const t = pg.withLogical(initial, () => Tensor[method]([4]))
          expected.push(Array.from(await t.toArray())); t.dispose()
        }
        Tensor.manual_seed(42)
        for (let i = 0; i < 3; i++) {
          const t = pg.withLogical(i ? 'never' : initial, () => Tensor[method]([4]))
          if (i) assert(t.uopLogical === null)
          assertClose(await t.toArray(), expected[i], 0); t.dispose()
        }
      }
    }
  })

  for (const op of ['all', 'any', 'cumsum', 'cumprod', 'cummax', 'cummin']) {
    await test(`scan owners: ${op} values and dtype`, async () => {
      const x = new Tensor([-3, -1, -2, -1], {dtype: 'int8'})
      const result = x[op](0)
      const expected = {all: [1], any: [1], cumsum: [-3,-4,-6,-7],
        cumprod: [-3,3,-6,6], cummax: [-3,-1,-1,-1], cummin: [-3,-3,-3,-3]}
      const pair = op === 'cummax' || op === 'cummin'
      const values = pair ? result[0] : result
      if (pair) {
        assertClose(await result[1].toArray(), op === 'cummax' ? [0,1,1,3] : [0,0,0,0], 0)
        assert(result[1].dtype === 'int32')
      }
      assertClose(await values.toArray(), expected[op], 0)
      assert(values.dtype === (op === 'all' || op === 'any' ? 'bool' : op === 'cumsum' ? 'int32' : 'int8'))
    })
  }

  await test('scan owners: boolean axes and empty identities', async () => {
    const x = new Tensor([0, 2.5, -2, 1, 0, 3]).reshape(2, 3)
    for (const op of ['all', 'any']) {
      assertClose(await x[op](0).toArray(), op === 'all' ? [0,0,1] : [1,1,1], 0)
      assertClose(await x[op](-1, true).toArray(), op === 'all' ? [0,0] : [1,1], 0)
      assertShape(x[op]({axis: [0,1], keepdim: true}).shape, [1,1])
      assertClose(await x[op]([]).toArray(), [0,1,1,1,0,1], 0)
      for (const shape of [[], [0], [2,0], [0,2]]) {
        const t = Tensor.ones(shape, {dtype: 'int8'})
        for (const axis of [0, -1]) {
          const out = t[op](axis)
          const expected = new Array(out.shape.reduce((a,b) => a*b, 1)).fill(shape.length && shape[axis < 0 ? shape.length-1 : axis] === 0 ? Number(op === 'all') : 1)
          assertClose(await out.toArray(), expected, 0)
        }
      }
    }
  })

  // WGSL permits finite-math assumptions. Pinned WGSLRenderer's float != 0
  // shader also maps NaN to false on the tested WebGPU adapter; CPU/Wasm do not.
  await testIf(pg.device !== 'webgpu', 'scan owners: NaN truthiness (outside WGSL finite math)', async () => {
    const x = new Tensor([0, NaN, -2, 1, 0, 3], {dtype: 'float32'}).reshape(2, 3)
    assertClose(await x.any(0).toArray(), [1, 1, 1], 0)
    assertClose(await x.all([]).toArray(), [0, 1, 1, 1, 0, 1], 0)
  })

  await test('scan owners: empty scalar and invalid axes', async () => {
    for (const op of ['cumsum', 'cumprod', 'cummax', 'cummin']) {
      for (const shape of [[], [0], [2,0], [0,2]]) {
        const x = Tensor.ones(shape, {dtype: 'int8'})
        for (const axis of [0, -1]) {
          const result = x[op](axis)
          const pair = Array.isArray(result)
          const values = pair ? result[0] : result
          assertShape(values.shape, shape)
          assert(values.dtype === (op === 'cumsum' ? 'int32' : 'int8'))
          assertClose(await values.toArray(), shape.length ? [] : [1], 0)
          if (pair) {
            assertShape(result[1].shape, shape)
            assertClose(await result[1].toArray(), shape.length ? [] : [0], 0)
          }
        }
        for (const axis of [Math.max(1, shape.length), -Math.max(1, shape.length)-1]) {
          let threw = false
          try { x[op](axis) } catch { threw = true }
          assert(threw, `${op} admitted axis ${axis}`)
        }
      }
    }
  })

  await test('scan owners: uint8 promotion and boolean indices', async () => {
    const x = new Tensor([250,10,3,2], {dtype: 'uint8'})
    assert(x.cumsum().dtype === 'uint32')
    assertClose(await x.cumsum().toArray(), [250,260,263,265], 0)
    assert(x.cumprod(0).dtype === 'uint8')
    assertClose(await x.cumprod(0).toArray(), [250,196,76,152], 0)
    const y = new Tensor([true,false,true,true], {dtype: 'bool'})
    const [max, maxidx] = y.cummax(), [min, minidx] = y.cummin()
    assertClose(await max.toArray(), [1,1,1,1], 0)
    assertClose(await maxidx.toArray(), [0,0,2,3], 0)
    assertClose(await min.toArray(), [1,0,0,0], 0)
    assertClose(await minidx.toArray(), [0,1,1,1], 0)
  })

  for (const dtype of ['uint64', 'int64', 'float16']) {
    await testIf(pg.canRun({dtype}), `scan owners: ${dtype} exact extrema`, async () => {
      const data = dtype === 'uint64' ? [18446744073709551615n,0n,18446744073709551614n,0n]
        : dtype === 'int64' ? [-9223372036854775808n,0n,-9223372036854775807n,0n] : [3,1,2,1]
      const x = new Tensor(data, {dtype})
      for (const op of ['cummax', 'cummin']) {
        const [values, indices] = x[op]()
        const expected = [], positions = []
        let at = 0
        for (let i = 0; i < data.length; i++) {
          if (op === 'cummax' ? data[i] >= data[at] : data[i] <= data[at]) at = i
          expected.push(data[at]); positions.push(at)
        }
        const actual = await values.toArray()
        assert(Array.from(actual).every((v,i) => v === expected[i]), `${dtype} ${op} lost exact values`)
        assertClose(await indices.toArray(), positions, 0)
      }
    })
  }

  await test('scan owners: split boundary values and gradient', async () => {
    for (const n of [512,513,1025]) {
      const data = new Float32Array(n*2).fill(1)
      data[0] = 2; data[1] = 3
      const x = new Tensor(data).reshape(n,2)
      const sum = x.cumsum(0), prod = x.cumprod(0)
      const expected = Array.from({length: n*2}, (_, i) => Math.floor(i/2) + 2 + i%2)
      assertClose(await sum.toArray(), expected, 0)
      assertClose(await prod.toArray(), Array.from({length: n*2}, (_, i) => 2+i%2), 0)
      await x.cumsum(0).sum().backward()
      assertClose(await x.grad.toArray(), Array.from({length: n*2}, (_, i) => n-Math.floor(i/2)), 0)
    }
  })

  await test('scan owners: product gradients with zeros', async () => {
    for (const [data, expected] of [[[2,3,4],[16,10,6]], [[2,0,4],[1,10,0]], [[0,3,0],[4,0,0]]]) {
      const x = new Tensor(data, {dtype: 'float32'})
      await x.cumprod(0).sum().backward()
      assertClose(await x.grad.toArray(), expected, 0)
    }
  })

  await test('numeric owners: min inverse matches pinned', async () => {
    const cases = [
      ['uint8', [0, 1, 255, 7, 3, 2]], ['int8', [-128, -1, 127, 7, 3, 2]],
      ['uint16', [0, 1, 65535, 7, 3, 2]], ['int16', [-32768, -1, 32767, 7, 3, 2]],
      ['uint32', [0, 1, 2**32-1, 7, 3, 2]], ['int32', [-(2**31), -1, 2**31-1, 7, 3, 2]],
      ['bool', [false, true, true, true, true, true]], ['float32', [-3, -1, 127, 7, 3, 2]],
    ]
    for (const [dtype, values] of cases) {
      const x = new Tensor(values, {dtype}).reshape(2, 3)
      for (const [axis, keepdim] of [[null, false], [0, false], [-1, true], [[0, 1], true], [[], false]]) {
        const out = x.min({axis, keepdim})
        const inverseOp = pg._core.ops[dtype === 'float32' ? 'MUL' : dtype === 'bool' ? 'CMPEQ' : 'XOR']
        assert(out.uopPhysical.op === inverseOp, `${dtype} min inverse`)
        if (axis === null) {
          const reduced = out.uopPhysical.src[0]
          assert(reduced.op === pg._core.ops.REDUCE, `${dtype} min reduction`)
          assert(reduced.src[0].op === inverseOp, `${dtype} min input inverse`)
        }
        assert(out.dtype === dtype, `${dtype} min dtype`)
        const numbers = values.map(Number)
        const expected = axis === 0 ? numbers.slice(0, 3).map((v, i) => Math.min(v, numbers[i+3]))
          : axis === -1 ? [Math.min(...numbers.slice(0, 3)), Math.min(...numbers.slice(3))]
          : Array.isArray(axis) && !axis.length ? numbers : [Math.min(...numbers)]
        assertClose(await out.toArray(), expected, 0)
      }
      assertClose(await x.min().toArray(), [Number(values[0])], 0)
      assertShape(x.min(-1, true).shape, [2, 1])
      assertClose(await x.min(0).toArray(), values.slice(0, 3).map((v, i) => Math.min(Number(v), Number(values[i+3]))), 0)
    }
  })

  await test('numeric owners: pow nonfinite and wide exponents', async () => {
    const x = new Tensor([-1, -1, 1, 1], {dtype: 'float32'})
    const y = new Tensor([2**31, Infinity, -Infinity, NaN], {dtype: 'float32'})
    assertClose(await x.pow(y).toArray(), [1, 1, 1, 1], 0)
  })

  await test('numeric owners: pow negative fraction constant matches buffer', async () => {
    for (const power of [0.2, 1.2, -0.2]) {
      for (const value of [-28.0, [-28.0]]) {
        const result = new Tensor(value, {dtype: 'float32'}).pow(power)
        assert(result.uopPhysical.op === pg._core.ops.POW, 'pow must start with raw POW')
        assertClose(await result.toArray(), [NaN])
      }
    }
  })

  for (const dtype of ['int64', 'uint64']) {
    await testIf(pg.canRun({dtype}), `numeric owners: min ${dtype} exact storage`, async () => {
      const values = dtype === 'int64' ? [-(1n << 63n), -1n, (1n << 63n)-1n]
        : [0n, (1n << 63n)+1n, (1n << 64n)-1n]
      const x = new Tensor(values, {dtype})
      const result = x.min()
      assert(result.dtype === dtype)
      const actual = await result.toArray()
      assert(actual.length === 1 && BigInt(actual[0]) === values[0])
    })
  }

  await test('pow scalar promotion and validation match tinygrad', async () => {
    const t = new Tensor([2, 3], { dtype: 'int32' })
    // JavaScript erases the lexical distinction between 2 and 2.0.
    const exponent = new Tensor(2.0, { dtype: 'weakfloat' })
    const promoted = t.pow(exponent)
    assert(promoted.dtype === 'weakfloat', `expected weakfloat, got ${promoted.dtype}`)
    assert(promoted.uop.op === pg._core.ops.POW, 'promoted pow should remain a raw POW')
    assertClose(await promoted.toArray(), [4, 9])

    const reverse = t.pow(exponent, true)
    assert(reverse.dtype === 'weakfloat', `expected reverse weakfloat, got ${reverse.dtype}`)
    assertClose(await reverse.toArray(), [4, 8])

    let rejected = false
    try { t.pow(-1) } catch (e) { rejected = e.message.includes('base needs to be float') }
    assert(rejected, 'negative integer scalar exponent should reject an integer common dtype')

    const tensorExponent = t.pow(new Tensor([-1, -2], { dtype: 'int32' }))
    assert(tensorExponent.dtype === 'int32', `expected int32, got ${tensorExponent.dtype}`)
    assert(tensorExponent.uop.op === pg._core.ops.POW, 'integer Tensor pow should remain raw POW')
    // Tinygrad 2026-08-22/a9069c177a9d accepts the raw integer graph, while
    // its xpow lowering cannot STORE the float result into integer storage.
    // Backend compilation failure is not a portable Tensor API contract.
    const strong = t.cast('float32').pow(new Tensor([-1, -2], { dtype: 'float32' }))
    assertClose(await strong.toArray(), [0.5, 1 / 9])
  })

  await test('reciprocal', async () => {
    const t = new Tensor([2, 4, 5])
    const r = t.reciprocal()
    assertClose(await r.toArray(), [0.5, 0.25, 0.2])
  })

  await test('exp2', async () => {
    const t = new Tensor([0, 1, 2, 3])
    const r = t.exp2()
    assertClose(await r.toArray(), [1, 2, 4, 8])
  })

  await test('log2', async () => {
    const t = new Tensor([1, 2, 4, 8])
    const r = t.log2()
    assertClose(await r.toArray(), [0, 1, 2, 3])
  })

  await test('trunc', async () => {
    const t = new Tensor([1.7, -2.3, 3.9])
    const r = t.trunc()
    assertClose(await r.toArray(), [1, -2, 3])
  })

  // -- Aliases --
  console.log('\n-- Aliases --')

  await test('swish is silu', async () => {
    const t = new Tensor([1, 2, -1])
    assertClose(await t.swish().toArray(), await t.silu().toArray())
  })

  await test('view is reshape', async () => {
    const t = new Tensor([1, 2, 3, 4, 5, 6])
    assertShape(t.view(2, 3).shape, [2, 3])
    assertClose(await t.view(2, 3).toArray(), [1, 2, 3, 4, 5, 6])
  })

  await test('matmul is dot', async () => {
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[5, 6], [7, 8]])
    assertClose(await a.matmul(b).toArray(), await a.dot(b).toArray())
  })

  // -- Composed ops --
  console.log('\n-- Composed ops --')

  await test('conv2d stride and padding match reference', async () => {
    const xData = Float32Array.from({ length: 1 * 2 * 4 * 5 }, (_, i) => i / 7)
    const wData = Float32Array.from({ length: 3 * 2 * 2 * 3 }, (_, i) => (i - 5) / 11)
    const bData = Float32Array.from([0.5, -1.0, 2.0])
    const expected = new Float32Array(1 * 3 * 6 * 2)
    for (let oc = 0; oc < 3; oc++) {
      for (let oy = 0; oy < 6; oy++) {
        for (let ox = 0; ox < 2; ox++) {
          let acc = bData[oc]
          for (let ic = 0; ic < 2; ic++) {
            for (let ky = 0; ky < 2; ky++) {
              for (let kx = 0; kx < 3; kx++) {
                const iy = oy + ky - 2
                const ix = ox * 2 + kx - 1
                if (iy >= 0 && iy < 4 && ix >= 0 && ix < 5) {
                  acc += xData[((ic * 4 + iy) * 5) + ix] * wData[((oc * 2 + ic) * 2 + ky) * 3 + kx]
                }
              }
            }
          }
          expected[(oc * 6 + oy) * 2 + ox] = acc
        }
      }
    }
    const conv = new Tensor(xData).reshape(1, 2, 4, 5)
      .conv2d(new Tensor(wData).reshape(3, 2, 2, 3), new Tensor(bData), 1, [1, 2], 1, [1, 0, 2, 1])
    assertShape(conv.shape, [1, 3, 6, 2])
    assertClose(await conv.toArray(), expected, 1e-4)
  })

  await testIf(supportsF16, 'conv2d dtype promotion and accumulation match pinned', async () => {
    // Binary-exact values keep this gate on conv composition. Standalone
    // realized float16 storage on core-WASM is a separate backend debt.
    const x = new Tensor(Float32Array.from({ length: 9 }, (_, i) => i / 8))
      .reshape(1, 1, 3, 3).cast('float16')
    const weightData = Float32Array.from([0.25, -0.5, 0.75, 0.125])
    const wHalf = new Tensor(weightData).reshape(1, 1, 2, 2).cast('float16')
    const wFloat = new Tensor(weightData).reshape(1, 1, 2, 2)
    const bHalf = new Tensor(new Float32Array([0.0625])).cast('float16')
    const bFloat = new Tensor(new Float32Array([0.0625]))
    const mixed = x.conv2d(wFloat, bFloat)
    const halfDefault = x.conv2d(wHalf, bHalf)
    const halfExplicit = x.conv2d(wHalf, bHalf, { dtype: 'float32' })
    const halfFloatBias = x.conv2d(wHalf, bFloat)
    assert(mixed.dtype === 'float32', `expected float32, got ${mixed.dtype}`)
    assert(halfDefault.dtype === 'float16', `expected float16, got ${halfDefault.dtype}`)
    assert(halfExplicit.dtype === 'float32', `expected float32, got ${halfExplicit.dtype}`)
    assert(halfFloatBias.dtype === 'float32', `expected float32, got ${halfFloatBias.dtype}`)
    const expected = [0.34375, 0.421875, 0.578125, 0.65625]
    assertClose(await mixed.toArray(), expected, 0)
    assertClose(await halfDefault.toArray(), expected, 0)
    assertClose(await halfExplicit.toArray(), expected, 0)
    assertClose(await halfFloatBias.toArray(), expected, 0)
  })

  await test('conv2d padded 3x3 4x4 devectorize regression', async () => {
    // tinygrad: arange(16).reshape(1,1,4,4).conv2d(ones(1,1,3,3), padding=1)
    // This crosses the 128-lane late-devectorize threshold.
    const padded = Tensor.arange(16, { dtype: 'float32' }).reshape(1, 1, 4, 4)
      .conv2d(Tensor.ones(1, 1, 3, 3), null, 1, 1, 1, 1)
    assertShape(padded.shape, [1, 1, 4, 4])
    assertClose(await padded.toArray(), [10, 18, 24, 18, 27, 45, 54, 39, 51, 81, 90, 63, 42, 66, 72, 50])
  })

  await test('max_pool2d padding matches reference', async () => {
    const pool = Tensor.arange(9, { dtype: 'float32' }).reshape(1, 1, 3, 3).max_pool2d(2, 1, 1, 1)
    assertShape(pool.shape, [1, 1, 4, 4])
    assertClose(await pool.toArray(), [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 6, 7, 8, 8])
  })

  await test('batchnorm multi-axis matches reference', async () => {
    const bnX = Float32Array.from({ length: 2 * 3 * 4 * 5 }, (_, i) => i / 10)
    const mean = Float32Array.from({ length: 8 }, (_, i) => i / 20)
    const inv = Float32Array.from({ length: 8 }, () => 0.25)
    const weight = Float32Array.from({ length: 8 }, (_, i) => 0.5 + (0.7 * i) / 7)
    const bias = Float32Array.from({ length: 8 }, (_, i) => -0.3 + (0.7 * i) / 7)
    const bnExpected = new Float32Array(bnX.length)
    for (let n = 0; n < 2; n++) for (let c = 0; c < 3; c++) for (let h = 0; h < 4; h++) for (let w = 0; w < 5; w++) {
      const ki = n * 4 + h
      const oi = ((n * 3 + c) * 4 + h) * 5 + w
      bnExpected[oi] = ((bnX[oi] - mean[ki]) * weight[ki]) * inv[ki] + bias[ki]
    }
    const bn = new Tensor(bnX).reshape(2, 3, 4, 5).batchnorm(
      new Tensor(weight).reshape(2, 4), new Tensor(bias).reshape(2, 4),
      new Tensor(mean).reshape(2, 4), new Tensor(inv).reshape(2, 4), [0, 2]
    )
    assertClose(await bn.toArray(), bnExpected, 1e-5)
  })

  await test('nn empty input readback after normalization', async () => {
    const x = Tensor.empty(2, 4)
    await new pg.nn.LayerNorm(4).call(x).realize()
    assert((await x.toArray()).length === 8, 'uninitialized input remains readable')
  })

  await test('nn multidimensional LayerNorm matches all trailing axes', async () => {
    const layer = new pg.nn.LayerNorm([2, 2], {elementwiseAffine: false})
    const x = new Tensor([1, 2, 3, 4]).reshape(1, 2, 2)
    assertClose(await layer.call(x).toArray(), [-1.34163547, -0.44721183, 0.44721183, 1.34163547], 1e-5)
    let rejected = false
    try { layer.call(Tensor.ones(1, 3, 2)) } catch (e) { rejected = /must match/.test(e.message) }
    assert(rejected, 'LayerNorm must validate the entire normalized shape')
  })

  await test('nn Conv2d accepts one spatial dimension', async () => {
    const layer = new pg.nn.Conv2d(2, 3, [3], {bias: false})
    assertShape(layer.weight.shape, [3, 2, 3])
    assertShape(layer.call(Tensor.ones(1, 2, 5)).shape, [1, 3, 3])
  })

  await test('nn gated delta rejects foreign runtime and oversized chunks', async () => {
    const other = await createRuntime()
    try {
      const q = other.Tensor.ones(1, 1, 1, 1), g = other.Tensor.zeros(1, 1, 1)
      let failure
      try { pg.nn.gatedDeltaRule(q, q, q, g, g) } catch (e) { failure = e }
      assert(failure && /another Runtime/.test(failure.message), 'foreign handles reached the bound FFI')
      failure = null
      try { other.nn.gatedDeltaRule(q, q, q, g, g, null, {chunkSize: 2 ** 32 + 64}) } catch (e) { failure = e }
      assert(failure && /chunkSize/.test(failure.message), 'chunkSize narrowed before validation')
      q.dispose(); g.dispose()
    } finally { await other.dispose() }
  })

  await test('nn gated delta chunk state and bfloat storage', async () => {
    for (const dtype of ['float32', 'bfloat16']) {
      const q = Tensor.ones(1, 8, 1, 1).cast(dtype)
      const k = Tensor.ones(1, 8, 1, 1).cast(dtype)
      const v = new Tensor([1, 2, 3, 4, 5, 6, 7, 8]).reshape(1, 8, 1, 1).cast(dtype)
      const g = Tensor.zeros(1, 8, 1)
      const beta = Tensor.full([1, 8, 1], 0.5)
      const state = Tensor.full([1, 1, 1, 1], 3, {dtype: 'float32'})
      const [out, next] = pg.nn.gatedDeltaRule(q, k, v, g, beta, state,
        {chunkSize: 4, normalizeQk: false})
      const expected = []; let s = 3
      for (let i = 1; i <= 8; i++) { s = (s + i) * 0.5; expected.push(s) }
      const fp32 = out.cast('float32')
      assertClose(await fp32.toArray(), expected, dtype === 'float32' ? 1e-5 : 0.04)
      assertClose(await next.toArray(), [s], 1e-5)
      assertClose(await state.toArray(), [3])
      for (const tensor of [q, k, v, g, beta, state, out, next, fp32]) tensor.dispose()
    }
  })

  await test('nn gated delta representative prefill', async () => {
    const length = 64, heads = 16, width = 128
    const size = length * heads * width
    const arrays = [0.01, 0.013, 0.017].map(f => Float32Array.from({length: size}, (_, i) => Math.sin(i * f) * 0.2))
    const inputs = arrays.map(a => new Tensor(a).reshape(1, length, heads, width))
    inputs.push(Tensor.full([1, length, heads], -0.2), Tensor.full([1, length, heads], 0.5))
    for (const t of inputs) await t.realize()
    const [out, state] = pg.nn.gatedDeltaRule(...inputs)
    const expected = new Float32Array(size), carried = new Float32Array(heads * width * width)
    const query = new Float64Array(width), key = new Float64Array(width), prediction = new Float64Array(width)
    for (let t = 0; t < length; t++) for (let h = 0; h < heads; h++) {
      const offset = (t * heads + h) * width, base = h * width * width
      let qs = 1e-6, ks = 1e-6
      for (let d = 0; d < width; d++) { qs += arrays[0][offset + d] ** 2; ks += arrays[1][offset + d] ** 2 }
      for (let d = 0; d < width; d++) {
        query[d] = arrays[0][offset + d] / Math.sqrt(qs * width)
        key[d] = arrays[1][offset + d] / Math.sqrt(ks)
      }
      prediction.fill(0)
      for (let k = 0; k < width; k++) for (let v = 0; v < width; v++) {
        const index = base + k * width + v
        carried[index] *= Math.exp(-0.2)
        prediction[v] += carried[index] * key[k]
      }
      for (let k = 0; k < width; k++) for (let v = 0; v < width; v++) {
        const index = base + k * width + v
        carried[index] += key[k] * (arrays[2][offset + v] - prediction[v]) * 0.5
        expected[offset + v] += carried[index] * query[k]
      }
    }
    const started = performance.now()
    assertClose(await out.toArray(), Array.from(expected), 1e-4)
    assertClose(await state.toArray(), Array.from(carried), 1e-4)
    console.log(`  gated delta 64x16x128 cold execution/readback: ${(performance.now() - started).toFixed(1)} ms`)
    for (const t of [...inputs, out, state]) t.dispose()
  })

  await test('nn convolution factories InstanceNorm and LSTMCell', async () => {
    const conv = new pg.nn.Conv1d(1, 1, 2, {bias: false})
    conv.weight = Tensor.ones(1, 1, 2)
    const x = new Tensor([1, 2, 3], {dtype: 'float32'}).reshape(1, 1, 3)
    assertClose(await conv.call(x).toArray(), [3, 5])
    const transposed = new pg.nn.ConvTranspose1d(1, 1, 2, {stride: 2, bias: false})
    transposed.weight = Tensor.ones(1, 1, 2)
    assertClose(await transposed.call(x).toArray(), [1, 1, 2, 2, 3, 3])
    const norm = new pg.nn.InstanceNorm(2)
    norm.weight = new Tensor([2, 3], {dtype: 'float32'})
    norm.bias = new Tensor([4, 5], {dtype: 'float32'})
    assertClose(await norm.call(new Tensor([1, 3, 10, 14], {dtype: 'float32'}).reshape(1, 2, 2)).toArray(), [2, 6, 2, 8], 2e-5)
    const cell = new pg.nn.LSTMCell(2, 2, {bias: false})
    cell.weightIh = Tensor.zeros(8, 2)
    cell.weightHh = Tensor.zeros(8, 2)
    const [zeroH, zeroC] = cell.call(Tensor.ones(1, 2))
    assertClose(await zeroH.toArray(), [0, 0])
    assertClose(await zeroC.toArray(), [0, 0])
    const [h, c] = cell.call(Tensor.ones(1, 2), [Tensor.zeros(1, 2), Tensor.ones(1, 2)])
    assertClose(await c.toArray(), [0.5, 0.5])
    assertClose(await h.toArray(), [0.23105858, 0.23105858], 1e-6)
    h.sum().backward()
    assert(cell.weightIh.grad !== null)
    assert((await cell.weightIh.grad.toArray()).every(Number.isFinite))
  })

  await test('nn RMSNorm and Embedding match Python module contracts', async () => {
    const norm = new pg.nn.RMSNorm(2, {elementwiseAffine: false})
    const x = new Tensor([1, 2, 3, 4], {dtype: 'float32'}).reshape(2, 2)
    assertClose(await norm.call(x).toArray(), [0.6324554, 1.2649108, 0.8485281, 1.1313708], 1e-5)
    const scale = 1 / Math.sqrt(7.5 + 1e-3)
    assertClose(await x.rmsnorm([0, -1], 1e-3).toArray(), [1, 2, 3, 4].map(v => v * scale), 1e-6)
    if (supportsF16) {
      const half = new pg.nn.RMSNorm(2).call(x.cast('float16'))
      assert(half.dtype === 'float16', 'RMSNorm must cast after applying its weight')
    } else {
      let error
      try { x.cast('float16') } catch (e) { error = e }
      assert(error && /shader-f16 unavailable/.test(error.message), 'expected the FP16 capability error')
    }
    const embedding = new pg.nn.Embedding(3, 2)
    embedding.weight = new Tensor([1, 2, 3, 4, 5, 6], {dtype: 'float32'}).reshape(3, 2)
    const out = embedding.call(new Tensor([2, 0], {dtype: 'int32'}))
    assertClose(await out.toArray(), [5, 6, 1, 2])
    let rejected = false
    try { embedding.call(new Tensor([1.5])) } catch (e) { rejected = /integer/.test(e.message) }
    assert(rejected, 'embedding must reject floating indices')
    out.sum().backward()
    assert(embedding.weight.grad !== null, 'embedding weight gradient missing')
  })

  await test('nn Dropout delegates Tensor training and endpoint behavior', async () => {
    const previous = Tensor.training
    const x = new Tensor([1, 2, 3])
    try {
      Tensor.training = false
      assert(new pg.nn.Dropout(0.5).call(x) === x, 'eval dropout must be identity')
      Tensor.training = true
      assertClose(await new pg.nn.Dropout(1).call(x).toArray(), [0, 0, 0])
      let rejected = false
      try { new pg.nn.Dropout(1.1).call(x) } catch (e) { rejected = /out of range/.test(e.message) }
      assert(rejected, 'dropout must validate probability')
    } finally { Tensor.training = previous }
  })

  await test('rejected Model.fromTensors preserves realized named state and alias', isolatedRuntime(async rt => {
    const [x, w] = rt.withLogical('always', () => {
      const input = new rt.Tensor([1, 2], {dtype: 'float32'})
      return [input, input.add(3)]
    })
    await x.realizeAsync(w)
    const view = w.shrink([[0, 1]])
    for (let i = 0; i < 2; i++) {
      let error = null
      try {
        await rt.Model.fromTensors({inputs: {x}, params: {w}, outputs: {y: rt.withLogical('always', () => x.add(w))}})
      } catch (e) { error = e }
      assert(error && /depends on an input or target/.test(error.message),
        'expected rejected Model.fromTensors when param depends on input: ' + (error && error.message))
      assertClose(await w.toArrayAsync(), [4, 5], 0)
      assertClose(await view.toArrayAsync(), [4], 0)
    }
    const [other, y] = rt.withLogical('always', () => {
      const fresh = rt.Tensor.empty([2], {dtype: 'float32'})
      return [fresh, fresh.add(w)]
    })
    const model = await rt.Model.fromTensors({inputs: {x: other}, params: {w}, outputs: {y}})
    try {
      const bundle = await model.saveBundleAsync({includeOptimizer: false})
      const restored = await rt.Model.fromBundle(bundle)
      try {
        assertClose((await restored.forward({x: new Float32Array([1, 1])})).y, [5, 6], 1e-6)
      } finally { await restored.dispose() }
    } finally { await model.dispose() }
  }))

  await test('nn BatchNorm training state and eval share one module', async () => {
    const previous = Tensor.training
    try {
      assert(pg.nn.BatchNorm === pg.nn.BatchNorm2d && pg.nn.BatchNorm === pg.nn.BatchNorm3d, 'BatchNorm aliases')
      const layer = new pg.nn.BatchNorm(2, {affine: false, momentum: 0.5})
      const x = new Tensor([1, 2, 3, 4]).reshape(2, 2)
      Tensor.training = true
      assertClose(await layer.call(x).toArray(), [-0.999995, -0.999995, 0.999995, 0.999995], 1e-5)
      assertClose(await layer.runningMean.toArray(), [1, 1.5])
      assertClose(await layer.runningVar.toArray(), [1.5, 1.5])
      assertClose(Array.from(await layer.numBatchesTracked.toArray(), Number), [1])
      Tensor.training = false
      assertClose(await layer.call(x).toArray(), [0, 0.4082469, 1.6329877, 2.0412346], 1e-5)
    } finally { Tensor.training = previous }
  })

  await test('nn BatchNorm updates running statistics with float inputs', async () => {
    const layer = new pg.nn.BatchNorm(2, {affine: false, momentum: 0.5})
    if (supportsF16) {
      layer.runningMean = layer.runningMean.cast('float16')
      layer.runningVar = layer.runningVar.cast('float16')
    }
    const previous = Tensor.training
    try {
      Tensor.training = true
      await layer.call(new Tensor([[1, 2], [3, 4]])).toArray()
      assertClose(await layer.runningMean.toArray(), [1, 1.5])
      assertClose(await layer.runningVar.toArray(), [1.5, 1.5])
    } finally { Tensor.training = previous }
  })

  await test('nn LSTM Model recurrent state and training checkpoint', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const x = T.empty(1, 2), h = T.empty(1, 2), c = T.empty(1, 2)
    const cell = new rt.nn.LSTMCell(2, 2, {bias: false})
    cell.weightIh = T.full([8, 2], .25)
    cell.weightHh = T.full([8, 2], .125)
    const [hidden, state] = cell.call(x, [h, c])
    const authored = await rt.Model.fromTensors({ inputs: {x, h, c}, params: {wi: cell.weightIh, wh: cell.weightHh},
      outputs: {hidden, cell: state}, losses: {loss: hidden.square().mean()} })
    const bundle = await authored.saveBundleAsync({includeOptimizer: false})
    await authored.dispose()
    const model = await rt.Model.fromBundle(bundle)
    let restored = null
    try {
      const inputs = {x: new Float32Array([1, 2]), h: new Float32Array(2), c: new Float32Array(2)}
      const first = await model.forward(inputs)
      const second = await model.forward({x: inputs.x, h: first.hidden, c: first.cell})
      assert(second.cell.every((v, i) => v > first.cell[i]), 'explicit recurrent state must advance')
      model.setOptimizer(rt.OPTIM_ADAM, .01)
      await model.trainStepAsync(inputs)
      restored = await rt.Model.fromBundle(await model.saveBundleAsync())
      restored.setOptimizer(rt.OPTIM_ADAM, .01)
      assertClose([await model.trainStepAsync(inputs)], [await restored.trainStepAsync(inputs)], 1e-5)
      assertClose(await model.readBufferAsync('wi'), await restored.readBufferAsync('wi'), 1e-5)
      assert((await model.readBufferAsync('wi')).some(v => Math.abs(v - .25) > 1e-5), 'model weights must update')
    } finally { if (restored) await restored.dispose(); await model.dispose() }
  }))

  await test('nn state discovery includes underscore and root tensor paths', async () => {
    const x = new Tensor([1])
    assert(pg.nn.getStateDict({_weight: x})._weight === x, 'underscore is a valid state name')
    assert(pg.nn.getStateDict(x)[''] === x, 'root tensor path is empty')
    assert(pg.nn.getStateDict({weight: x}, 'net.')['net.weight'] === x, 'state prefix lost')
    const shared = {weight: x}
    const obj = {a: shared, b: shared}; obj.self = obj
    assert(Object.keys(pg.nn.getStateDict(obj)).length === 2, 'aliases must survive cycle protection')
  })

  await test('nn state loading preserves target handles and consumes named sources', async () => {
    const model = {weight: new Tensor([1, 2], {dtype: 'float32'}), scalar: new Tensor(0.0)}
    const target = model.weight
    const state = {weight: new Tensor([3, 4], {dtype: 'float32'}), scalar: new Tensor([5], {dtype: 'float32'})}
    const loaded = await pg.nn.loadStateDictAsync(model, state, {consume: true})
    assert(loaded.length === 2 && model.weight === target, 'load must preserve target Tensor handles')
    assert(Object.keys(state).length === 0, 'consumed keys remain')
    assertClose(await target.toArray(), [3, 4])
    assertClose(await model.scalar.toArray(), [5])
    let rejected = false
    try { pg.nn.loadStateDict(model, {weight: new Tensor([1])}, {realize: false}) } catch (e) { rejected = /Shape mismatch/.test(e.message) }
    assert(rejected, 'state shape mismatch must reject')
    assert(pg.nn.loadStateDict(model, {}, {strict: false}).length === 0, 'nonstrict missing keys must skip')
  })

  await test('fused LARS and LAMB use a single trust ratio', async () => {
    const previous = Tensor.training
    try {
      Tensor.training = true
      for (const name of ['LARS', 'LAMB']) {
        const a = new Tensor([1], {dtype:'float32'}), b = new Tensor([[10]], {dtype:'float32'})
        const opt = new pg.nn.optim[name]([a, b], {lr: 0.1, momentum: 0, weightDecay: 0, tcoef: 1, fused: true})
        a.grad = Tensor.ones(1)
        b.grad = Tensor.ones(1, 1)
        const scheduled = opt.scheduleStep()
        await scheduled[0].realizeAsync(...scheduled.slice(1))
        assertClose(await a.toArrayAsync(), [0.2893664])
        assertClose(await b.toArrayAsync(), [9.289367])
        if (name === 'LAMB') assert(opt.m.length === 1 && opt.m[0].numel() === 2)
        await opt.dispose()
      }
    } finally { Tensor.training = previous }
  })

  await test('nn LARS LAMB and Muon use shared optimizer graphs', async () => {
    const previous = Tensor.training
    try {
      Tensor.training = true
      for (const [name, opts, expected] of [
        ['LAMB', {weightDecay: .01}, [.438561946, 2.54476404, 2.42744040, 4.53364801]],
        ['LARS', {momentum: .9}, [.999709964, 2.00057888, 2.99913001, 4.00115776]],
        ['Muon', {nsSteps: 2}, [1.03743243, 2.11009645, 2.77558279, 4.05183554]],
      ]) {
        const p = new Tensor([1, 2, 3, 4], {dtype: 'float32'}).reshape(2, 2)
        const opt = new pg.nn.optim[name]([p], {lr: .1, ...opts})
        for (let i = 0; i < 2; i++) {
          p._grad = new Tensor([.1, -.2, .3, -.4]).reshape(2, 2)
          await opt.stepAsync()
        }
        assertClose(await p.toArray(), expected, 2e-5)
      }
    } finally { Tensor.training = previous }
  })

  await test('nn optimizer rejects eval and preserves supplied learning rate Tensor', async () => {
    const previous = Tensor.training
    const p = new Tensor([1], {dtype: 'float32'}); p._grad = new Tensor([2], {dtype: 'float32'})
    const lr = new Tensor([0.1])
    try {
      const opt = new pg.nn.optim.SGD([p], {lr})
      assert(opt.lr === lr, 'learning rate Tensor must not be coerced to a number')
      Tensor.training = false
      let rejected = false
      try { opt.scheduleStep() } catch (e) { rejected = /TRAINING/.test(e.message) }
      assert(rejected, 'optimizer must reject eval before publishing effects')
      Tensor.training = true
      const scheduled = opt.scheduleStep()
      lr.assign([0.2])
      await lr.realizeAsync()
      await scheduled[0].realizeAsync(...scheduled.slice(1))
      assertClose(await p.toArray(), [0.6])
    } finally { Tensor.training = previous }
  })

  await test('nn Conv2d backward populates parameters', async () => {
    const mod = new pg.nn.Conv2d(3, 2, 3, { padding: 1 })
    const loss = mod.call(Tensor.randn(1, 3, 4, 4)).relu().mean()
    loss.backward()
    assert(mod.weight.grad !== null, 'Conv2d weight grad missing')
    assert(mod.bias.grad !== null, 'Conv2d bias grad missing')
  })

  await test('nn GroupNorm matches pinned layernorm composition', async () => {
    const mod = new pg.nn.GroupNorm(2, 4)
    const x = Tensor.arange(32, { dtype: 'float32' }).reshape(1, 4, 2, 4).div(11)
    const out = mod.call(x)
    assertShape(out.shape, [1, 4, 2, 4])
    const values = await out.toArray()
    for (let group = 0; group < 2; group++) {
      const start = group * 16
      const mean = values.slice(start, start + 16).reduce((a, b) => a + b, 0) / 16
      assert(Math.abs(mean) < 1e-5, `GroupNorm group ${group} mean ${mean}`)
    }
    out.sum().backward()
    assert(mod.weight.grad !== null, 'GroupNorm weight grad missing')
    assert(mod.bias.grad !== null, 'GroupNorm bias grad missing')
  })

  await test('nn LayerNorm2d matches pinned NHWC composition', async () => {
    const mod = new pg.nn.LayerNorm2d(3)
    const input = Array.from({ length: 24 }, (_, i) => (i - 7) / 5)
    const out = mod.call(new Tensor(input).reshape(2, 3, 2, 2))
    assertShape(out.shape, [2, 3, 2, 2])
    assert(out.uop.op === pg._core.ops.PERMUTE, 'LayerNorm2d root must be PERMUTE')
    assert(countGraphOp(out.uop, pg._core.ops.PERMUTE) === 4, 'expected four PERMUTEs')
    assert(countGraphOp(out.uop, pg._core.ops.REDUCE) === 2, 'expected two REDUCE nodes')
    const values = await out.toArray()
    for (let n = 0; n < 2; n++) for (let h = 0; h < 2; h++) for (let w = 0; w < 2; w++) {
      const lanes = Array.from({ length: 3 }, (_, c) => values[((n * 3 + c) * 2 + h) * 2 + w])
      const mean = lanes.reduce((a, b) => a + b, 0) / lanes.length
      const variance = lanes.reduce((a, b) => a + b * b, 0) / lanes.length
      assert(Math.abs(mean) < 1e-5, `LayerNorm2d mean ${mean}`)
      assert(Math.abs(variance - 1) < 1e-4, `LayerNorm2d variance ${variance}`)
    }
    out.sum().backward()
    assert(mod.weight.grad !== null, 'LayerNorm2d weight grad missing')
    assert(mod.bias.grad !== null, 'LayerNorm2d bias grad missing')
  })

  await test('layernorm', async () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6]])
    const r = await t.layernorm()
    const arr = await r.toArray()
    // Each row should have mean ~0 and std ~1
    const row0 = arr.slice(0, 3)
    const mean0 = row0.reduce((a, b) => a + b) / 3
    assert(Math.abs(mean0) < 1e-4, `Row 0 mean should be ~0, got ${mean0}`)
  })


  await test('Boolean broadcast reduction preserves dtype', async () => {
    for (const repeat of [2, 3, 7]) {
      const owned = []
      const own = x => { owned.push(x); return x }
      try {
        const x = own(new Tensor([1, -1, 1, -1]))
        const shaped = own(x.reshape(2, 2, 1))
        const expanded = own(shaped.expand(2, 2, repeat))
        const mask = own(expanded.gt(0))
        const other = own(new Tensor([[1, 0], [1, 1]]))
        const otherMask = own(other.gt(0))
        for (const method of ['all', 'any']) {
          const reduced = own(mask[method](2))
          const out = own(reduced.bitwiseAnd(otherMask))
          assertClose(await out.toArray(), [1, 0, 1, 0], 0)
        }
      } finally { for (let i = owned.length - 1; i >= 0; i--) owned[i].dispose() }
    }
  })

  await test('atan accuracy: values and gradients at reduction boundaries', async () => {
    const cut = Math.fround(Math.SQRT2 - 1)
    const bits = new Uint32Array(new Float32Array([cut]).buffer)[0]
    const neighbors = Array.from(new Float32Array(new Uint32Array([bits - 1, bits, bits + 1]).buffer))
    const values = [-1e20, -1, ...neighbors.map(x => -x), -0, 0, ...neighbors, 1, 1e20]
    const data = new Float32Array(values)
    const x = new Tensor(data), y = x.atan(), total = y.sum()
    try {
      const actual = await y.toArray()
      assertClose(actual, Array.from(data, Math.atan), 2e-7)
      await total.backward()
      const gradient = await x.grad.toArray()
      assertClose(gradient, Array.from(data, v => 1 / (1 + v * v)), 3e-6)
      for (const i of [5, 6]) assert(gradient[i] === 1, `atan zero derivative ${gradient[i]}`)
      if (pg.device !== 'webgpu') {
        // WGSL does not promise preservation of signed zero.
        assert(Object.is(actual[5], -0), 'atan(-0) lost its sign')
        assert(Object.is(actual[6], 0), 'atan(+0) changed its sign')
      }
    } finally { total.dispose(); y.dispose(); x.dispose() }
  })

  const pointwiseReferences = {
    log10: Math.log10, atanh: Math.atanh, asinh: Math.asinh, acosh: Math.acosh,
    asin: Math.asin, acos: Math.acos, atan: Math.atan,
    celu: x => x, selu: x => 1.0507*x,
    logsigmoid: x => -Math.log1p(Math.exp(-x)),
    sinh: Math.sinh, cosh: Math.cosh,
    erf: null, softsign: x => x/(1+Math.abs(x))
  }
  for (const [op, fn] of Object.entries(pointwiseReferences)) {
    await test(`pointwise owners: ${op} values and gradient`, async () => {
      const data = op === 'acosh' ? [1.2, 1.5, 2] : [0.15, 0.4, 0.7]
      const x = new Tensor(data)
      const out = x[op]()
      assert(out.dtype === 'float32')
      assertClose(await out.toArray(), fn ? data.map(fn) : [0.1679959, 0.42839235, 0.67780113], 5e-6)
      await out.sum().backward()
      const expected = data.map(v => {
        if (op === 'erf') return 2/Math.sqrt(Math.PI)*Math.exp(-v*v)
        const h = 1e-5
        return (fn(v+h)-fn(v-h))/(2*h)
      })
      assertClose(await x.grad.toArray(), expected, 4e-5)
    })
  }

  await test('pointwise owners: parameterized activations and finite comparisons', async () => {
    const x = new Tensor([-2, -0.5, 0, 2])
    assertClose(await x.celu(2).toArray(), [-1.2642411, -0.4423984, 0, 2], 3e-6)
    assertClose(await x.selu(2, 3).toArray(), [-5.1879883, -2.360816, 0, 6], 3e-6)
    assertClose(await x.isfinite().toArray(), [1, 1, 1, 1])
    assertClose(await x.isclose(0, {atol: 0.5, rtol: 0}).toArray(), [0, 1, 1, 0])
  })

  await testIf(pg.device !== 'webgpu', 'pointwise owners: IEEE NaN infinity and signed zero', async () => {
    // WGSL finite-math limitations are separately established by the pinned shader control.
    const a = new Tensor([1, 2, Infinity, -Infinity, NaN])
    const b = new Tensor([1.000005, 2.1, Infinity, Infinity, NaN])
    assertClose(await a.isfinite().toArray(), [1, 1, 0, 0, 0])
    for (const equalNan of [false, true]) {
      assertClose(await a.isclose(b, {equalNan}).toArray(), [1, 0, 1, 0, Number(equalNan)])
    }
    assertClose(await new Tensor([2, -3]).copysign(new Tensor(new Float32Array([-0, 0]))).toArray(), [-2, 3])
  })

  await test('pointwise owners: copysign lerp and uint8 weight provenance', async () => {
    assertClose(await new Tensor([2, -3]).copysign(new Tensor([-1, 1])).toArray(), [-2, 3])
    assertClose(await new Tensor([2, -3]).lerp(new Tensor([0, 1]), 0.25).toArray(), [1.5, -2])
    const a = new Tensor([250, 10], {dtype: 'uint8'}), b = new Tensor([10, 250], {dtype: 'uint8'})
    assertClose(await a.lerp(b, new Tensor([0.5, 0.5])).toArray(), [2, 2])
    // Upstream narrow-uint rules wrap the subtraction before float conversion.
    // All backends now agree; C's former implicit promotion returned 130.
    assertClose(await a.lerp(b, 0.5).toArray(), [258, 130])
  })

  await test('pointwise owners: narrow integer casts survive widening', async () => {
    const input = new Tensor(new Int32Array([128, -240, 65535, -65537]))
    for (const [dtype, expected] of [
      ['int8', [-128, 16, -1, -1]], ['uint8', [128, 16, 255, 255]],
      ['int16', [128, -240, -1, -1]], ['uint16', [128, 65296, 65535, 65535]],
    ]) {
      assertClose(await input.cast(dtype).cast('int32').toArray(), expected)
      if (['interp', 'wasm', 'webgpu'].includes(backend)) {
        // PythonProgram's wrap contract, also used by these register backends.
        // Native out-of-range float casts instead follow their C compiler:
        // pinned CPU clamps signed narrow casts and wraps unsigned ones.
        const floats = new Tensor(new Float32Array([128.75, -240.5, 65535, -65537]))
        assertClose(await floats.cast(dtype).cast('int32').toArray(), expected)
      }
    }
    for (const [dtype, input, expected] of [
      ['int8', 127, -128], ['uint8', 255, 0],
      ['int16', 32767, -32768], ['uint16', 65535, 0],
    ]) assertClose(await new Tensor([input], {dtype}).add(1).cast('int32').toArray(), [expected])
  })

  for (const reduction of ['none', 'sum', 'mean']) {
    await test(`pointwise owners: weighted losses ${reduction}`, async () => {
      const x = new Tensor([[-2, 0, 2], [1, -1, 0.5]])
      const y = new Tensor([[0, 1, 1], [1, 0, 1]]), w = new Tensor([2, 3, 4])
      const loss = x.binaryCrossEntropyLogits(y, {reduction, posWeight: w})
      const values = [Math.log1p(Math.exp(-2)), 3*Math.log(2), 4*Math.log1p(Math.exp(-2)),
        2*Math.log1p(Math.exp(-1)), Math.log1p(Math.exp(-1)), 4*Math.log1p(Math.exp(-0.5))]
      const sum = values.reduce((a,b) => a+b, 0)
      assertClose(await loss.toArray(), reduction === 'none' ? values : [sum/(reduction === 'mean' ? 6 : 1)], 4e-6)
      await loss.sum().backward()
      assertClose(await x.grad.toArray(), [
        1/(1+Math.exp(2)), -1.5, -4/(1+Math.exp(2)),
        -2/(1+Math.exp(1)), 1/(1+Math.exp(1)), -4/(1+Math.exp(0.5))
      ].map(v => v/(reduction === 'mean' ? 6 : 1)), 4e-6)
      const scores = new Tensor([[-2, 0, 2], [1, -1, 0.5]])
      const nll = scores.nllLoss(new Tensor([2, 1], {dtype: 'int32'}), {
        weight: new Tensor([1, 2, 3]), ignoreIndex: 1, reduction
      })
      assertClose(await nll.toArray(), reduction === 'none' ? [-6, 0] : [reduction === 'mean' ? -2 : -6])
      await nll.sum().backward()
      assertClose(await scores.grad.toArray(), [0, 0, reduction === 'mean' ? -1 : -3, 0, 0, 0])
    })
  }

  await test('pointwise owners: loss admission and spatial targets', async () => {
    const x = new Tensor([[[1, 2], [3, 4], [5, 6]]])
    const y = new Tensor([[0, 2]], {dtype: 'int32'})
    assertClose(await x.nllLoss(y, {reduction: 'none'}).toArray(), [-1, -6])
    assertClose(await x.nllLoss(y).toArray(), [-3.5])
    for (const method of ['nllLoss', 'binaryCrossEntropyLogits']) {
      let rejected = false
      try { x[method](y, {reduction: 'typo'}) } catch (e) { rejected = /reduction/.test(e.message) }
      assert(rejected, 'invalid reduction must fail before graph publication')
    }
  })

  await test('indexed owners: paired and separated advanced reads', async () => {
    const x = Tensor.arange(12).reshape(3, 4)
    assertClose(await x.getitem(new Tensor([0, 2]), new Tensor([1, 3])).toArray(), [1, 11])
    const out = Tensor.arange(24).reshape(2, 3, 4).getitem(
      new Tensor([[0], [1]]), {step: 1}, new Tensor([[0, 2]])
    )
    assertShape(out.shape, [2, 2, 3])
    assertClose(await out.toArray(), [0, 4, 8, 2, 6, 10, 12, 16, 20, 14, 18, 22])
  })

  await test('indexed owners: scalar Tensor index', async () => {
    assertClose(await Tensor.arange(6).reshape(2, 3).getitem(new Tensor(1)).toArray(), [3, 4, 5])
  })

  await test('logical repeated training bounds gradients', isolatedRuntime(async rt => {
    const T = rt.Tensor
    const previous = T.training
    T.training = true
    const p = new T([1, 2], {dtype: 'float32', logical: 'until_realize'})
    await p.realizeAsync()
    const opt = new rt.nn.optim.Adam([p], {lr: .01})
    let baseline, gradNodes
    try {
      for (let step = 0; step < 40; step++) {
        // Release test-owned gradients explicitly: JS finalizers need not run
        // before the C collection checkpoint used for memory assertions.
        if (p.grad) p.grad.dispose()
        opt.zeroGrad()
        const square = p.square(), loss = square.sum()
        loss.backward()
        const count = countGraphNodes(p.grad.uopLogical)
        if (step === 1) gradNodes = count
        if (step > 1) assert(count === gradNodes, 'gradient graph grows across steps')
        await opt.stepAsync()
        for (const t of [loss, square]) {
          if (t.grad) t.grad.dispose()
          t.dispose()
        }
        assert(countGraphNodes(p.uopLogical) <= 6, 'parameter history retained')
        rt.collect()
        const stats = rt.stats().coreStats
        if (step === 7) baseline = stats
        if (step > 7) {
          assert(stats.arenaBytes === baseline.arenaBytes, 'training arena grows after warmup')
          assert(stats.runtimeCacheEntries === baseline.runtimeCacheEntries, 'kernel cache grows')
        }
      }
      assert((await p.toArrayAsync()).every((v, i) => v < i + 1), 'optimizer did not update')
    } finally { T.training = previous }
  }))

  for (const mode of ['assign', 'view', 'indirect', 'pending-chain']) {
    await test(`logical repeated writes: ${mode}`, isolatedRuntime(async rt => {
      const x = new rt.Tensor([1, 2, 3, 4], {dtype: 'float32', logical: 'until_realize'})
      await x.realizeAsync()
      let baseline
      for (let step = 0; step < 32; step++) {
        const target = mode === 'view' ? x.getitem({start: 0, stop: 2}) : x
        const next = target.add(1)
        target.assign(next)
        next.dispose()
        assert(target.logicalState === 'available', 'new update must rearm retirement')
        if (mode === 'pending-chain') {
          const second = target.add(1)
          target.assign(second)
          second.dispose()
        }
        const future = x.add(7)
        const out = mode === 'indirect' ? x.add(1) : target
        await out.realizeAsync()
        assert(x.logicalState === 'retired', 'indirect storage owner must retire')
        assert(countGraphNodes(x.uopLogical) === 2, 'parameter history must collapse to storage')
        assert(future.logicalState === 'available', 'dependent still has pending work')
        future.dispose()
        if (out !== target) out.dispose()
        if (target !== x) target.dispose()
        rt.collect()
        const stats = rt.stats().coreStats
        if (step === 7) baseline = stats
        if (step > 7) {
          assert(stats.arenaBytes === baseline.arenaBytes, 'logical arena grows after warmup')
          assert(stats.cseEntries === baseline.cseEntries, 'CSE grows after warmup')
        }
      }
      assertClose(await x.toArrayAsync(), mode === 'view' ? [33, 34, 3, 4]
        : mode === 'pending-chain' ? [65, 66, 67, 68] : [33, 34, 35, 36])
      x.dispose()
    }))
  }

  await test('indexed inplace: unrealized assignment and realized forward', async () => {
    const expected = {add: [11, 22, 3, 4], sub: [-9, -18, 3, 4],
      mul: [10, 40, 3, 4], div: [.1, .1, 3, 4]}
    for (const logical of ['always', 'until_realize', 'never']) {
      for (const realized of [false, true]) for (const op of ['add', 'sub', 'mul', 'div']) {
        const z = new Tensor([1, 2, 3, 4], {dtype: 'float32', logical})
        const x = new Tensor([10, 20], {dtype: 'float32', logical})
        if (realized) await z.realize()
        const view = z.getitem({start: 0, stop: 2})
        const computed = view[op](x)
        view.assign(computed)
        // Match the temporary RHS lifetime of Python's indexed += expression;
        // a deliberately retained computed owner is a separate other-use case.
        await computed.dispose()
        z.setitem({start: 0, stop: 2}, view)
        assertClose(await z.toArray(), expected[op])
        await view.dispose(); await x.dispose(); await z.dispose()
      }
    }
  })

  await test('backward saves a pending assignment before reading the loss', async () => {
    const z = new Tensor([1, 2, 3, 4], {dtype: 'float32'})
    const x = new Tensor([5, 6, 7, 8], {dtype: 'float32'})
    z.assign(z.mul(x))
    const loss = z.square().sum()
    const [grad] = loss.gradient(x)
    assertClose(await loss.toArrayAsync(), [1634])
    assertClose(await grad.toArrayAsync(), [10, 48, 126, 256])
    await grad.dispose(); await loss.dispose(); await x.dispose(); await z.dispose()
  })

  await test('backward keeps weight gradients with a live batch source', async () => {
    for (const readFirst of [true, false]) {
      const t = a => new Tensor(a, {dtype: 'float32'}).realize()
      const b = await t([0, 0]), batch = await t([3, 2]), w = await t([2, 4])
      b.assign(batch)
      const loss = b.mul(w).sum()
      if (readFirst) assertClose(await loss.toArrayAsync(), [14])
      await loss.backward()
      const dw = w.grad, db = batch.grad
      assertClose(await dw.toArrayAsync(), [3, 2])
      if (!readFirst) assertClose(await db.toArrayAsync(), [2, 4])
      for (const value of [dw, db, loss, w, batch, b]) if (value) await value.dispose()
    }
  })

  await test('backward distinguishes a stored parameter from its former inputs', async () => {
    const t = a => new Tensor(a, {dtype:'float32'})
    const w = await t([2,4]).realize(), b = await t([0,0]).realize()
    w.assign(w.mul(.5))
    b.assign(t([5,6]))
    const loss = w.mul(b).sum()
    assertClose(await loss.toArrayAsync(), [17])
    const [dw] = loss.gradient(w)
    assertClose(await dw.toArrayAsync(), [5,6])
    const scale = await t([2,4]).realize()
    scale.assign(scale.mul(.5))
    const squared = scale.square().sum()
    assertClose(await squared.toArrayAsync(), [5])
    await squared.backward()
    assertClose(await scale.grad.toArrayAsync(), [2,4])
    for (const tensor of [dw, loss, w, b, squared, scale]) await tensor.dispose()
  })

  await test('backward saves functional slice inputs before realization', async () => {
    const z = new Tensor([1,2,3,4], {dtype:'float32'}), x = new Tensor([7,8], {dtype:'float32'})
    z.setitem({start:2, stop:4}, x)
    const loss = z.square().sum().add(x.sum())
    const [grad] = loss.gradient(x)
    await z.realize()
    assertClose(await grad.toArrayAsync(), [15,17])
    for (const tensor of [grad, loss, x, z]) await tensor.dispose()
  })

  await test('backward saves nested writes through contiguous', async () => {
    const a = await new Tensor([1,2,3,4], {dtype:'float32'}).realize()
    const x = await new Tensor([5,6,7,8], {dtype:'float32'}).realize()
    a.assign(a.mul(2))
    const z = a.contiguous()
    z.assign(z.mul(x))
    const loss = z.sum(), [gx] = loss.gradient(x)
    assertClose(await loss.toArrayAsync(), [140])
    assertClose(await gx.toArrayAsync(), [2,4,6,8])
    for (const tensor of [gx, loss, z, x, a]) await tensor.dispose()
  })

  await test('backward on a derived loss preserves slice gradients through readback', async () => {
    for (const realized of [false, true]) {
      const z = new Tensor([1, 2, 3, 4], {dtype: 'float32'})
      const x = new Tensor([10, 20], {dtype: 'float32'})
      if (realized) await z.realize()
      const slice = {start: 0, stop: 2}
      const view = z.getitem(slice)
      const product = view.mul(x)
      view.assign(product)
      await product.dispose()
      z.setitem(slice, view)
      const loss = z.square().sum().mul(1)
      await loss.backward()
      assertClose(await loss.toArrayAsync(), [1725])
      assertClose(await x.grad.toArrayAsync(), [20,160])
      await loss.dispose(); await view.dispose(); await x.dispose(); await z.dispose()
    }
  })

  await test('indexed multiply backward uses values before the realized write', async () => {
    const z = new Tensor([1, 2, 3, 4], {dtype: 'float32'})
    const x = new Tensor([10, 20], {dtype: 'float32'})
    await z.realize()
    const slice = {start: 0, stop: 2}
    const view = z.getitem(slice)
    const product = view.mul(x)
    view.assign(product)
    await product.dispose()
    z.setitem(slice, view)
    const loss = z.square().sum()
    await loss.backward()
    assertClose(await loss.toArray(), [1725])
    assertClose(await x.grad.toArray(), [20, 160])
    await loss.dispose(); await view.dispose(); await x.dispose(); await z.dispose()
  })

  await test('full reduction after repeat preserves multiplicity', async () => {
    const x = new Tensor([[1, 2, 3], [4, 5, 6]], {dtype:'float32'})
    const y = x.repeat(2, 1)
    assertClose(await y.sum().toArrayAsync(), [42])
    assertClose(await y.mean().toArrayAsync(), [3.5])
  })

  await test('chained assignment: Tinygrad read-order semantics', async () => {
    const cases = ['wvz', 'wzv', 'vwz', 'vzw', 'zwv', 'zvw'].map(order =>
      [order, {w: [16], v: [16, 22], z: [16, 22, 3, 4]}])
    for (const logical of ['always', 'until_realize', 'never']) {
      for (const dtype of ['float32', 'int32']) for (const [order, expected] of cases) {
        const z = new Tensor([1, 2, 3, 4], {dtype, logical})
        const x = new Tensor([10, 20], {dtype, logical})
        const v = z.getitem({start: 0, stop: 2}), vx = v.add(x)
        v.assign(vx)
        await vx.dispose()
        const w = v.getitem({start: 0, stop: 1}), w5 = w.add(5)
        w.assign(w5)
        await w5.dispose()
        const tensors = {z, v, w}
        // Snapshot each read immediately: realization order affects pending writes.
        for (const name of order) assertClose(Array.from(await tensors[name].toArray()), expected[name])
        await w.dispose(); await v.dispose(); await x.dispose(); await z.dispose()
      }
    }
  })

  await test('indexed owners: detached write and identity read', async () => {
    const x = Tensor.zeros(4)
    await x.realize()
    x.detach().setitem(1, 5.)
    assertClose(await x.toArray(), [0, 5, 0, 0])
    assert(x.getitem() === x && x.getitem({step: 1}) === x, 'no-op reads retain object identity')
  })

  await test('indexed owners: weak RHS admission', async () => {
    const x = Tensor.zeros(4)
    x.setitem(1, new Tensor(5))
    assertClose(await x.toArray(), [0, 5, 0, 0])
    const y = Tensor.zeros(4, {dtype: 'int32'})
    let rejected = false
    try { y.setitem(1, new Tensor(1.5)) } catch (e) { rejected = /dtype mismatch/.test(e.message) }
    assert(rejected, 'weak float must not silently truncate to integer storage')
  })

  await test('indexed owners: int64 dimensions retain high word', async () => {
    // Zero elements tests marshalling without allocating the large dimension.
    for (const dim of [2147483649, 4294967297, 6442450945]) {
      assertShape(Tensor.empty(0, dim).shape, [0, dim])
    }
  })

  await test('indexed owners: int64 positive and negative strides', async () => {
    const x = Tensor.arange(3)
    assertClose(await x.getitem({step: 4294967297}).toArray(), [0])
    assertClose(await x.getitem({step: -4294967297}).toArray(), [2])
  })

  for (const realized of [false, true]) {
    await test(`indexed owners: strided write realized=${realized}`, async () => {
      const x = Tensor.arange(8).cast('float32')
      if (realized) await x.realize()
      x.setitem({start: 1, stop: 7, step: 2}, new Tensor([10, 20, 30], {dtype: 'float32'}))
      assertClose(await x.toArray(), [0, 10, 2, 20, 4, 30, 6, 7])
    })
  }

  await test('movement identity, scalar bitcasts and indexed write broadcasting', async () => {
    const x = Tensor.zeros([3], {dtype: 'int32'}).contiguous()
    assert(x.pad([[0, 0]], 'constant', -0) === x, 'identity padding must preserve the wrapper')
    x.setitem(new Tensor([0, 1, 2]), new Tensor([[7, 8, 9]]))
    assertClose(await x.toArray(), [7, 8, 9], 0)
    let invalid
    try { x.setitem(new Tensor([0]), new Tensor([1, 2])) } catch (e) { invalid = e }
    assert(invalid && /broadcast/.test(invalid.message), 'cannot enlarge the indexed destination')
    for (const dtype of ['uint32', 'uint8']) {
      invalid = null
      try { Tensor.empty([], {dtype: 'uint16'}).bitcast(dtype) } catch (e) { invalid = e }
      assert(invalid && /unsupported size in bitcast/.test(invalid.message), 'no scalar axis to rescale')
    }
  })

  await test('indexed owners: last duplicate write and live use rejection', async () => {
    const x = new Tensor([0., 1., 2., 3.])
    x.setitem(new Tensor([1, 1, 3]), new Tensor([7., 8., 9.]))
    assertClose(await x.toArray(), [0, 8, 2, 9])
    const y = new Tensor([1., 2.]), other = y.add(1)
    let rejected = false
    try { y.setitem(0, 4.) } catch (e) { rejected = /other uses/.test(e.message) }
    assert(rejected, 'setitem must reject a live dependent computation')
    assertClose(await other.toArray(), [2, 3])
  })

  await test('indexed owners: gradient assignment and reset', async () => {
    const x = new Tensor([1, 2], {dtype: 'float32'}), g = new Tensor([10, 20], {dtype: 'float32'})
    x.grad = g
    assert(x.grad === g, 'grad assignment must retain the same Tensor object')
    await x.mul(x).sum().backward()
    assertClose(await x.grad.toArray(), [12, 24])
    x.grad = null
    await x.mul(3).sum().backward()
    assertClose(await x.grad.toArray(), [3, 3])
  })

  for (const reduction of ['none', 'sum', 'mean']) {
    await test(`indexed owners: ordinary BCE ${reduction}`, async () => {
      const x = new Tensor([.2, .7]), y = new Tensor([0., 1.])
      const out = x.binaryCrossEntropy(y, reduction)
      const terms = [-Math.log(.8), -Math.log(.7)]
      assertClose(await out.toArray(), reduction === 'none' ? terms : [terms.reduce((a,b) => a+b)/(reduction === 'mean' ? 2 : 1)])
      await out.sum().backward()
      assertClose(await x.grad.toArray(), [1/.8, -1/.7].map(v => v/(reduction === 'mean' ? 2 : 1)))
    })
  }

  await test('binaryCrossEntropy keeps saturated predictions finite', async () => {
    const x = new Tensor([-120, 20, 0], {dtype: 'float32'}), y = new Tensor([0, 1, 1])
    const loss = x.sigmoid().binaryCrossEntropy(y, 'none')
    const [grad] = loss.sum().gradient(x)
    assertClose(await loss.toArray(), [0, 0, Math.log(2)])
    assertClose(await grad.toArray(), [0, 0, -.5])
    const endpoints = new Tensor([0, 1, 0, 1])
    const labels = new Tensor([1, 0, .25, .75])
    assertClose(await endpoints.binaryCrossEntropy(labels, 'none').toArray(), [100, 100, 25, 25])
    const certain = new Tensor([0, 1], {dtype: 'float32'})
    const [slope] = certain.binaryCrossEntropy(new Tensor([0, 1]), 'sum').gradient(certain)
    assertClose(await slope.toArray(), [1, -1])
  })

  await test('binaryCrossEntropy checks half gradient range after scaling', async () => {
    const half = a => new Tensor(a, {dtype: 'float16'})
    const p = half([2 ** -19, 2 ** -17, 2 ** -15, 0, 1])
    const target = half([1, 1, 1, 0, 1])
    for (const scale of [1, .25, -1, 0, 4]) {
      const loss = p.binaryCrossEntropy(target, 'sum').mul(scale)
      const [grad] = loss.gradient(p)
      await loss.realizeAsync(grad)
      assertClose(await grad.cast('float32').toArray(), [0, scale === .25 ? -32768 : 0,
        scale === 4 ? 0 : -32768 * scale, scale, -scale])
    }
  })

  await test('binaryCrossEntropy sums broadcast uses before checking the half range', async () => {
    const p = new Tensor([2 ** -16], {dtype: 'float16'})
    const y = new Tensor([[.75], [.5]], {dtype: 'float16'})
    for (const [mode, expected] of [['sum', 0], ['mean', -40960]]) {
      const [grad] = p.binaryCrossEntropy(y, mode).gradient(p)
      assertClose(await grad.cast('float32').toArray(), [expected], 0)
    }
  })

  await test('binaryCrossEntropy', async () => {
    const pred = new Tensor([0.9, 0.1, 0.8])
    const target = new Tensor([1, 0, 1])
    const loss = await pred.binaryCrossEntropy(target).item()
    // -mean(t*log(p) + (1-t)*log(1-p))
    const expected = -(Math.log(0.9) + Math.log(0.9) + Math.log(0.8)) / 3
    assert(Math.abs(loss - expected) < 1e-3, `Expected ~${expected}, got ${loss}`)
  })

  await test('cat scalars reports a dimension error', async () => {
    const x = new Tensor(3.14)
    try {
      for (const dim of [-1, 0, 1]) {
        let error
        try { x.cat(x, {dim}) } catch (e) { error = e }
        assert(error instanceof RangeError, 'scalar cat must report a dimension error')
      }
    } finally { x.dispose() }
  })

  await test('cat 1d', async () => {
    const a = new Tensor([1, 2, 3])
    const b = new Tensor([4, 5, 6])
    const r = Tensor.cat(a, b)
    assertShape(r.shape, [6])
    assertClose(await r.toArray(), [1, 2, 3, 4, 5, 6])
  })

  await test('cat 2d axis0', async () => {
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[5, 6]])
    const r = Tensor.cat(a, b, { dim: 0 })
    assertShape(r.shape, [3, 2])
    const arr = await r.toArray()
    console.log('DEBUG cat axis0', Array.from(arr))
    assertClose(arr, [1, 2, 3, 4, 5, 6])
  })

  await test('instance cat matches tinygrad binding', async () => {
    const a = new Tensor([[1, 2], [3, 4]])
    const b = new Tensor([[5, 6]])
    const c = new Tensor([[7, 8]])
    const r = a.cat(b, c, { dim: 0 })
    assertShape(r.shape, [4, 2])
    assertClose(await r.toArray(), [1, 2, 3, 4, 5, 6, 7, 8])
  })

  await test('stack', async () => {
    const a = new Tensor([1, 2, 3])
    const b = new Tensor([4, 5, 6])
    const r = Tensor.stack(a, b)
    assertShape(r.shape, [2, 3])
    const arr = await r.toArray()
    console.log('DEBUG stack', Array.from(arr))
    assertClose(arr, [1, 2, 3, 4, 5, 6])
  })

  await test('instance stack matches tinygrad binding', async () => {
    const a = new Tensor([1, 2])
    const b = new Tensor([3, 4])
    const r = a.stack(b, { dim: 0 })
    assertShape(r.shape, [2, 2])
    assertClose(await r.toArray(), [1, 2, 3, 4])
  })

  await test('repeat', async () => {
    const t = new Tensor([1, 2, 3])
    const r = t.repeat(3)
    assertShape(r.shape, [9])
    assertClose(await r.toArray(), [1, 2, 3, 1, 2, 3, 1, 2, 3])
  })

  await test('repeat readback preserves int32 dtype', async () => {
    const t = new Tensor([1, 2, 3], { dtype: 'int32' })
    const r = t.repeat(3)
    assert(r.dtype === 'int32', `expected int32, got ${r.dtype}`)
    const arr = await r.toArray()
    assert(arr.constructor.name === 'Int32Array', `expected Int32Array, got ${arr.constructor.name}`)
    assertClose(arr, [1, 2, 3, 1, 2, 3, 1, 2, 3])
  })

  await test('repeat 2d', async () => {
    const t = new Tensor([[1, 2], [3, 4]])
    const r = t.repeat(2, 3)
    assertShape(r.shape, [4, 6])
    assertClose(await r.toArray(), [
      1, 2, 1, 2, 1, 2,
      3, 4, 3, 4, 3, 4,
      1, 2, 1, 2, 1, 2,
      3, 4, 3, 4, 3, 4
    ])
  })

  await test('spatial owners average pooling padding and gradient', async () => {
    for (const ceilMode of [false, true]) for (const countIncludePad of [false, true]) {
      const x = new Tensor([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], { dtype: 'float32' })
      const y = x.avgPool2d([2, 2], { stride: 2, padding: [1, 0, 0, 1], ceilMode, countIncludePad })
      y.sum().backward()
      assertClose(await y.toArray(), countIncludePad ? [1.25, 4, 1.75, 4.25] : [2.5, 4, 7, 8.5])
      assertClose(await x.grad.toArray(), countIncludePad ? Array(9).fill(0.25) : [0.5, 0.25, 0.25, 0.5, 0.25, 0.25, 1, 0.5, 0.5])
    }
  })
  await test('spatial owners max pooling ceil and indices', async () => {
    const x = new Tensor([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], { dtype: 'float32' })
    const [values, indices] = x.maxPool2d([2, 2], { ceilMode: true, returnIndices: true })
    assertClose(await values.toArray(), [5, 6, 8, 9])
    assertClose(await indices.toArray(), [4, 5, 7, 8])
    assertClose(await x.avgPool2d([2, 2], { ceilMode: true }).toArray(), [3, 4.5, 7.5, 9])
  })
  await test('spatial owners interpolation values and gradients', async () => {
    for (const [mode, alignCorners, expected, grad] of [
      ['linear', false, [1, 1.8, 3, 5.4, 7], [1.6, 1.8, 1.6]],
      ['linear', true, [1, 2, 3, 5, 7], [1.5, 2, 1.5]],
      ['nearest', false, [1, 1, 3, 3, 7], [2, 2, 1]],
      ['nearest-exact', false, [1, 1, 3, 7, 7], [2, 1, 2]],
    ]) {
      const x = new Tensor([[[1, 3, 7]]], { dtype: 'float32' })
      const y = x.interpolate([5], { mode, alignCorners })
      y.sum().backward()
      assertClose(await y.toArray(), expected)
      assertClose(await x.grad.toArray(), grad)
    }
  })
  await test('spatial owners bicubic interpolation values and gradients', async () => {
    // PyTorch interpolate, a=-0.75, align_corners=false; edge coordinates are not clamped.
    const x = new Tensor([[[[1, 2], [4, 8]]]], { dtype: 'float32' })
    const y = x.interpolate([3, 3], { mode: 'bicubic' })
    y.mul(y).sum().backward()
    assertClose(await y.toArray(), [0.67538363, 1.10937512, 1.54336691, 2.28298664,
      3.75, 5.21701384, 3.89058971, 6.390625, 8.89066124], 1e-5)
    assertClose(await x.grad.toArray(), [5.25838995, 9.89722443, 18.16140556, 34.18299866], 5e-5)
  })
  await test('spatial owners transpose convolution groups and gradient', async () => {
    const x = new Tensor([[[1, 2, 3], [4, 5, 6]]], { dtype: 'float32' })
    const w = new Tensor([[[1, 2]], [[3, 4]]], { dtype: 'float32' })
    const y = x.convTranspose2d(w, null, { groups: 2, stride: 2, dilation: 2, padding: 1, outputPadding: 1 })
    y.sum().backward()
    assertClose(await y.toArray(), [0, 4, 0, 7, 0, 6, 0, 31, 0, 38, 0, 24])
    assertClose(await x.grad.toArray(), [2, 3, 3, 4, 7, 7])
  })
  await test('spatial owners invalid storage disjoint writes', async () => {
    const x = Tensor.invalids([6], { dtype: 'int32' })
    await x.realize()
    x.setitem([{ start: 1, stop: 3 }], 7)
    x.setitem([{ start: 4, stop: 5 }], 9)
    assertClose(await x.getitem({ start: 1, stop: 3 }).toArray(), [7, 7])
    assertClose(await x.getitem({ start: 4, stop: 5 }).toArray(), [9])
  })
  await test('spatial owners interpolation empty and singleton', async () => {
    const x = new Tensor([1, 3, 7], { dtype: 'float32' })
    const singleton = await x.interpolate([1], { alignCorners: true }).toArray()
    assert(singleton[0] === 1)
    for (const alignCorners of [false, true]) {
      const out = x.interpolate([0], { alignCorners })
      assertShape(out.shape, [0])
      assert((await out.toArray()).length === 0)
    }
  })
  await test('spatial owners unpool negative infinity and output size', async () => {
    const x = new Tensor([[[[-Infinity, 2], [3, 4]]]], { dtype: 'float32' })
    const idx = new Tensor([[[[0, 1], [2, 3]]]], { dtype: 'int32' })
    const got = await x.maxUnpool2d(idx, [1, 1]).toArray()
    assert(got[0] === -Infinity)
    assertClose(got.slice(1), [2, 3, 4])
    const y = new Tensor([[[[1, 2], [3, 4]]]], { dtype: 'float32' })
    const [value, index] = y.maxPool2d([2, 2], { returnIndices: true })
    assertClose(await value.maxUnpool2d(index).toArray(), [0, 0, 0, 4])
    assertShape(value.maxUnpool2d(index, [2, 2], { outputSize: [1, 1, 3, 3] }).shape, [1, 1, 3, 3])
  })
  await test('spatial owners reject malformed dimension arrays', async () => {
    const x = Tensor.ones([1, 1, 3, 3])
    for (const make of [() => x.avgPool2d([2, 2], { stride: [1] }),
                        () => x.maxPool2d([2, 2], { dilation: [1] })]) {
      let error
      try { make() } catch (e) { error = e }
      assert(error && /stride\/dilation mismatch/.test(error.message))
    }
  })

  await test('spatial owners transpose dimension array admission', async () => {
    const x = Tensor.ones([1, 1, 3, 3]), w = Tensor.ones([1, 1, 2, 2])
    for (const [opts, pattern] of [[{ dilation: [1] }, /stride\/dilation mismatch/],
                                 [{ stride: [2] }, /stride/], [{ outputPadding: [] }, /output_padding/]]) {
      let error
      try { x.convTranspose2d(w, null, opts) } catch (e) { error = e }
      assert(error && pattern.test(error.message))
    }
    assertShape(x.convTranspose2d(w, null, { stride: [] }).shape, [1, 1, 4, 4])
    assertShape(x.convTranspose2d(w, null, { outputPadding: [1] }).shape, [1, 1, 4, 6])
    assertShape(x.convTranspose2d(w, null, { outputPadding: [1, 1, 1] }).shape, [1, 1, 5, 5])
  })

  await test('surface owners factories and integer operations', async () => {
    const x = new Tensor([-7, -1, 1, 7], { dtype: 'int16' })
    assertClose(await x.fullLike(7).toArray(), [7, 7, 7, 7])
    assert(x.onesLike().dtype === x.dtype)
    assertClose(await x.zerosLike().toArray(), [0, 0, 0, 0])
    assertClose(await x.bitwiseNot().toArray(), [6, 0, -2, -8])
    assertClose(await x.mod(3).toArray(), [2, 2, 1, 1])
    assertClose(await x.fmod(3).toArray(), [-1, -1, 1, 1])
    assertClose(await x.floorDiv(3).toArray(), [-3, -1, 0, 2])
    assertClose(await Tensor.normal([2, 3], { mean: 2, std: 0 }).toArray(), Array(6).fill(2))
    assertShape(Tensor.kaimingNormal([2, 3], { a: 0.2 }).shape, [2, 3])
  })
  await test('surface owners reductions and stable scans', async () => {
    const x = new Tensor([[1, 2, 3], [4, 5, 6]], { dtype: 'float32' })
    assertClose(await x.prod(1).toArray(), [6, 120])
    assertClose(await x.argmin(1).toArray(), [0, 0])
    assertClose(await x.logsumexp(1).toArray(), [3.407606, 6.407606])
    assertClose(await x.logcumsumexp(1).toArray(), [1, 2.313262, 3.407606, 4, 5.313262, 6.407606])
    assertClose(await x.normalize({ dim: 1 }).toArray(), [1/Math.sqrt(14), 2/Math.sqrt(14), 3/Math.sqrt(14), 4/Math.sqrt(77), 5/Math.sqrt(77), 6/Math.sqrt(77)])
    assertClose(await x.softmin(1).toArray(), await x.neg().softmax(1).toArray())
    const [std, mean] = x.stdMean(1, false, 0)
    assertClose(await std.toArray(), [Math.sqrt(2/3), Math.sqrt(2/3)])
    assertClose(await mean.toArray(), [2, 5])
    assertClose(await new Tensor([1000, 1001, 1002], { dtype: 'float32' }).logcumsumexp().toArray(), [1000, 1001.313262, 1002.407606], 1e-3)
  })
  await test('surface owners promoted division and stack gradients', async () => {
    for (const value of [3, 3.5]) {
      const copy = new Tensor(value).add(value).clone()
      assert(copy.dtype === (Number.isInteger(value) ? 'int32' : 'float32'))
      assertClose(await copy.toArray(), [2 * value])
    }
    const x = new Tensor([-4, 7, 5], { dtype: 'int32' }), y = new Tensor([2, -3, 8], { dtype: 'float32' })
    assertClose(await x.div(y, 'trunc').toArray(), [-2, -2, 0])
    assertClose(await x.fmod(y).toArray(), [0, 1, 5])
    assertClose(await x.mod(y).toArray(), [0, -2, 5])
    const a = new Tensor([1, 2], { dtype: 'float32' }), b = new Tensor([3, 4], { dtype: 'float32' })
    Tensor.stack(a, b, a).mul(new Tensor([[1, 1], [2, 2], [3, 3]], { dtype: 'float32' })).sum().backward()
    assertClose(await a.grad.toArray(), [4, 4])
    assertClose(await b.grad.toArray(), [2, 2])
  })
  await test('surface owners uint64 scalar and full literals', async () => {
    for (const value of [(1n << 64n) - 1n, 1n << 32n, 0x0123456789abcdefn]) {
      const x = new Tensor(value, { dtype: 'uint64' })
      const got = await x.div(1n, 'trunc').toArray()
      assert(BigInt(got[0]) === value, `uint64 division returned ${got[0]} for ${value}`)
      const full = await x.fullLike(value).toArray()
      assert(BigInt(full[0]) === value, `uint64 fullLike returned ${full[0]} for ${value}`)
    }
  })
  await test('surface owners shape helpers and padding', async () => {
    const x = new Tensor([1, 2, 3], { dtype: 'float32' })
    assertClose(await x.diag().toArray(), [1, 0, 0, 0, 2, 0, 0, 0, 3])
    assertClose(await x.unfold(0, 2, 1).toArray(), [1, 2, 2, 3])
    assertClose(await x.unfold(0, 2, 2**32).toArray(), [1, 2])
    for (const offset of [2**32, -(2**32)]) {
      let error
      try { x.reshape([1, 3]).diagonal(offset) } catch (e) { error = e }
      assert(error, 'wide offset must be rejected, not truncated to zero')
    }
    assertClose(await x.maskedFill(x.gt(1), -4).toArray(), [1, -4, -4])
    assertClose(await new Tensor([[1, 2, 3], [4, 5, 6]]).diagonal(1).toArray(), [2, 6])
    const [a, b] = Tensor.meshgrid(new Tensor([1, 2]), new Tensor([3, 4, 5]), { indexing: 'xy' })
    assertClose(await a.toArray(), [1, 2, 1, 2, 1, 2])
    assertClose(await b.toArray(), [3, 3, 4, 4, 5, 5])
    for (const [mode, expected] of [['circular', [3, 1, 2, 3, 1]], ['reflect', [2, 1, 2, 3, 2]], ['replicate', [1, 1, 2, 3, 3]]]) {
      assertClose(await x.pad([1, 1], mode).toArray(), expected)
    }
    const empty = Tensor.empty([0, 3])
    assert(empty.roll(1, 0) === empty)
  })
  await test('surface owners GELU and sparse loss options', async () => {
    const x = new Tensor([-1, 0, 1], { dtype: 'float32' })
    assertClose(await x.gelu('none').toArray(), [-0.158655, 0, 0.841345], 1e-5)
    const logits = new Tensor([[1, 2, 3], [3, 2, 1]], { dtype: 'float32' })
    const labels = new Tensor([2, 99], { dtype: 'int32' })
    const ignored = new Tensor([2, -1], { dtype: 'int32' })
    assertClose(await logits.sparseCategoricalCrossentropy(ignored).reshape(1).toArray(), [0.40760596], 1e-5)
    assertClose(await logits.sparseCategoricalCrossentropy(labels, { ignoreIndex: 99, labelSmoothing: 0.2, reduction: 'none' }).toArray(), [0.60760596, 0])
  })
  await test('frontend parity Tensor integer operations and reverse arithmetic', async () => {
    const x = new Tensor([0, 10], {dtype:'int32'})
    for (const [name, arg, expected] of [
      ['bitwiseAnd',3,[0,2]], ['bitwiseOr',3,[3,11]], ['bitwiseXor',3,[3,9]],
      ['lshift',1,[0,20]], ['rshift',1,[0,5]], ['logicalNot',undefined,[1,0]],
      ['sub',2,[2,-8]], ['mod',3,[0,3]]
    ]) {
      const input = name === 'mod' ? new Tensor([1,10], {dtype:'int32'}) : x
      assertClose(await input[name](arg, name === 'sub' || name === 'mod').toArray(), expected, 0)
    }
    const y = new Tensor([2,4], {dtype:'int32'})
    assertClose(await y.div(9, 'floor', true).toArray(), [4,2], 0)
    assertClose(await y.div(9, 'floor').toArray(), [0,0], 0)
    assert(x.threefry(new Tensor([1,2], {dtype:'int32'})).uop.op === pg._core.ops.THREEFRY)
    let error
    try { new Tensor([1.5]).bitwiseAnd(1) } catch (e) { error = e }
    assert(error, 'bitwise operations must reject floating input')
    Tensor.manual_seed(17)
    const init = Tensor.kaimingUniform([2,3], {a:0.2})
    assertShape(init.shape, [2,3])
    assert(Array.from(await init.toArray()).every(v => v >= -Math.sqrt(2) && v <= Math.sqrt(2)))
    Tensor.manual_seed(17)
    const bound = Math.sqrt(6 / (1 + 0.2**2) / 3)
    assertClose(await init.toArray(), await Tensor.uniform([2,3], {low:-bound,high:bound}).toArray(), 0)
  })
  await test('frontend parity UOp equality and helpers follow pinned topology', async () => {
    const x = pg.uop.variable('frontend_eq', 0, 10)
    const eq = x.eq(3), ops = pg._core.ops
    assert(eq.op === ops.CMPEQ && eq.src[0].key === x.key)
    assert(x.ne(3).key === eq.logicalNot().key, 'ne must negate one shared comparison')
    assert(x.logicalNot().op === ops.CMPEQ)
    assert(x.contiguous().key === x.key, 'scalar contiguous is a pinned no-op')
    const value = new Tensor([1,2], {dtype:'float32'}).add(1).uop
    assert(value.contiguous().op === ops.STAGE)
    const input = new Tensor([2, 3])
    const staged = input.contiguous()
    assert(staged.uop.op === ops.STAGE)
    assert(staged.contiguous() === staged)
  })
  await test('frontend parity function capture forward backward and implicit inputs', async () => {
    const x = new Tensor([3,4], {dtype:'float32'})
    await x.realize()
    const pair = pg.function(a => [a.add(1), a.mul(2)])
    const [first, second] = pair(x)
    assert(first.uop.src[0].key === second.uop.src[0].key)
    assert(countGraphOp(first.uop, pg._core.ops.FUNCTION) === 1)
    const loss = first.square().sum().add(second.square().sum())
    loss.backward()
    assertClose(await loss.toArray(), [141])
    assertClose(await x.grad.toArray(), [32,42])
    const closure = new Tensor([10,20], {dtype:'float32'})
    await closure.realize()
    let error
    try { pg.function(a => a.add(closure))(x) } catch (e) { error = e }
    assert(error && /implicit buffer/.test(error.message))
    const accepted = pg.function(a => a.add(closure), {allowImplicit:true, precompile:true})
    assertClose(await accepted(x).toArray(), [13,24])
    const obj = {weight:closure, forward:pg.function(function(a) { return a.add(this.weight) })}
    assertClose(await obj.forward(x).toArray(), [13,24])
  })
  await test('repeated precompiled calls keep independent results', async () => {
    const twice = pg.function(x => x.mul(2), {precompile:true})
    const x = new Tensor([1, 2], {dtype:'float32'})
    await x.realize()
    const a = twice(x), b = twice(x)
    await a.realize(b)
    await a.assign(a.add(10)).realize()
    assertClose(await a.toArray(), [12, 14], 0)
    assertClose(await b.toArray(), [2, 4], 0)
  })
  await test('separate function calls have distinct gradient targets', async () => {
    const twice = pg.function(x => x.mul(2), {precompile:true})
    const x = new Tensor([1, 2], {dtype:'float32'})
    const a = twice(x), b = twice(x)
    const [da, db, dx] = a.add(b.mul(3)).sum().gradient(a, b, x)
    assertClose(await da.toArray(), [1, 1], 0)
    assertClose(await db.toArray(), [3, 3], 0)
    assertClose(await dx.toArray(), [8, 8], 0)
  })
  await test('frontend parity function precompiled gradients', async () => {
    for (const precompile of [false, true]) {
      for (const precompileBackward of [false, true]) {
        const pair = pg.function(a => [a.exp(), a.square(), a.add(1)], {precompile, precompileBackward})
        const x = new Tensor([0.25, 0.875], {dtype:'float32'})
        await x.realize()
        const [p, q] = pair(x)
        const [grad] = p.add(q).sum().gradient(x)
        const [second] = grad.sum().gradient(x)
        assertClose(await grad.toArray(), [Math.exp(0.25) + 0.5, Math.exp(0.875) + 1.75], 1e-5)
        assertClose(await second.toArray(), [Math.exp(0.25) + 2, Math.exp(0.875) + 2], 1e-5)
      }
    }
  })
  await test('frontend parity function snapshots state and rejects invalid owners', async () => {
    const state = new Tensor([1], {dtype:'float32'}), x = new Tensor([3], {dtype:'float32'})
    const before = state.uop
    const f = pg.function((obj, input) => { obj.state.assign(obj.state.add(1)); return input.add(2) })
    const out = f({state}, x)
    const reachable = key => {
      const seen = new Set(), stack = [out.uop]
      while (stack.length) {
        const node = stack.pop()
        if (node.key === key) return true
        if (seen.has(node.key)) continue
        seen.add(node.key); stack.push(...node.src)
      }
      return false
    }
    assert(reachable(before.key) && !reachable(state.uop.key), 'capture used state after mutation')
    assertClose(await out.toArray(), [5])
    const other = await createRuntime()
    try {
      let error
      try { pg.function(a => a)(new other.Tensor([1])) } catch (e) { error = e }
      assert(error && /runtime/.test(error.message))
    } finally { await other.dispose() }
    for (const body of [() => [], () => 1, () => { throw new Error('body failure') }]) {
      let error
      try { pg.function(body)(x) } catch (e) { error = e }
      assert(error, 'invalid function body succeeded')
    }
    const dead = new Tensor([1]); dead.dispose()
    let error
    try { pg.function(a => a)(dead) } catch (e) { error = e }
    assert(error, 'disposed input succeeded')
    assertClose(await pg.function(a => a.add(1))(x).toArray(), [4])
  })
  await test('core probability special functions and higher derivatives', async () => {
    const changes = [-.5, -0.0001953125, -0.0001, -1e-12, -0, 0, 1e-12, .0001, .0001953125, .5, 1].map(Math.fround)
    const cases = {
      log1p: [changes, changes.map(Math.log1p)],
      expm1: [changes, changes.map(Math.expm1)],
      erf: [[0, 0.1, -1, 3], [0, 0.1124629160182849, -0.8427007929497149, 0.9999779095030014]],
      erfc: [[0, 3, 8], [1, 2.209049699858544e-5, 1.1224297172982928e-29]],
      erfinv: [[0, 1e-8, -0.5, 0.99], [0, 8.86226925452758e-9, -0.4769362762044699, 1.8213863677184495]],
      ndtri: [[0.5, 1e-8, 1e-4], [0, -5.612001244174789, -3.7190164854556804]],
      ndtri_exp: [[-1000, -800, -2, -1e-20], [-44.6157477319694, -39.88469483825668, -1.10151962849875, 9.262340089798409]],
      digamma: [[-6.5, 1, 6], [1.9467574842460869, -0.5772156649015329, 1.7061176684318005]],
      lgamma: [[-6.5, 0.5, 3.2], [-6.389634350909334, 0.5723649429247001, 0.8854048271549091]],
      log_erfcx: [[-100, -1, 0, 1, 100, 1e20], [10000.69314718056, 1.6112323176780705, 0, -0.8496055099332482, -5.177585122664333, -46.624066802805615]],
      log_ndtr: [[-100, -40, -2, 0, 8, 10], [-5005.524208694205, -804.6084420137539,
        -3.7831843336820317, -0.6931471805599453, -6.220960574271743e-16, -7.619853024160473e-24]]
    }
    const coreFn = (name, x) => {
      const y = x[name]()
      const raw = pg._core.ffi[`poly_uop_${name}`](x._ctx, x.uop.raw)
      assert(y.uop.key === String(pg._core.ffi.poly_uop_key(raw)), `${name}: frontend and core graphs differ`)
      return y
    }
    for (const [name, [values, expected]] of Object.entries(cases)) {
      const x = new Tensor(values, { dtype: 'float32' })
      await x.realize()
      const y = coreFn(name, x), got = await y.toArray()
      for (let i = 0; i < expected.length; i++) {
        assert(Number.isFinite(got[i]) && Math.abs(got[i] - expected[i]) <= 5e-6 * Math.abs(expected[i]),
          `${name}[${i}]: ${got[i]} != ${expected[i]}`)
        if(Object.is(expected[i],-0))assert(Object.is(got[i],-0),`${name}: lost negative zero`)
      }
      y.dispose(); x.dispose()
    }
    for (const [name, value, first, second] of [
      ['lgamma', 3.2, 0.9988388912865996, 0.3663211907314008],
      ['lgamma', -6.5, 1.9467574842460869, 9.726988504392654],
      ['erfinv', 0, 0.8862269254527580, 0],
      ['ndtri', 0.5, 2.5066282746310005, 0],
      ['ndtri_exp', -Math.LN2, 1.2533141373155003, 1.2533141373155003],
      ['log1p', 0, 1, -1],
      ['expm1', 0, 1, 1],
      ['log_erfcx', 0, -1.1283791670955126, .7267604552648372],
      ['log_ndtr', 0, 0.7978845608028654, -0.6366197723675813]
    ]) {
      const x = new Tensor([value], { dtype: 'float32' })
      await x.realize()
      const y = coreFn(name, x), loss = y.sum(), [d1] = loss.gradient(x)
      const gradSum = d1.sum(), [d2] = gradSum.gradient(x)
      assertClose(await d1.toArray(), [first], 5e-6)
      assertClose(await d2.toArray(), [second], 5e-5)
      d2.dispose(); gradSum.dispose(); d1.dispose(); loss.dispose(); y.dispose(); x.dispose()
    }
  })
  await test('core probability Model capture and roundtrip', async () => {
    const names = ['erfc', 'erfinv', 'ndtri', 'digamma', 'lgamma', 'log_ndtr', 'log_erfcx', 'log1p', 'expm1']
    const data = new Float32Array([0.1, 0.5, 0.9]), x = new Tensor(data), expected = {}
    for (const name of names) {
      const y = x[name]()
      expected[name] = await y.toArray()
      y.dispose()
    }
    const net = {forward({x}) { return Object.fromEntries(names.map(name => [name, x[name]()])) }}
    const model = await pg.Model.fromCallableAsync(net, {inputs: {x}})
    let restored
    try {
      restored = pg.Model.load(await model.saveAsync())
      x.dispose()
      for (const current of [model, restored]) {
        const actual = await current.forwardAsync({x: data})
        for (const name of names) assertClose(actual[name], expected[name], 5e-6)
      }
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
      x.dispose()
    }
  })
  await test('core probability inverse log Normal CDF Model roundtrip', async () => {
    for (const dtype of supportsF64 ? ['float32', 'float64'] : ['float32']) {
      const data = dtype === 'float64' ? new Float64Array([-1000, -800, -2, -1e-20]) : new Float32Array([-1000, -800, -2, -1e-20])
      const x = new Tensor(data, {dtype})
      await x.realize()
      const expected = [-44.6157477319694, -39.88469483825668, -1.10151962849875, 9.262340089798409]
      const net = {forward({x}) { return {y: x.ndtriExp()} }}
      const model = await pg.Model.fromCallableAsync(net, {inputs: {x}})
      let restored
      try {
        restored = pg.Model.load(await model.saveAsync())
        for (const current of [model, restored]) {
          const actual = await current.forwardAsync({x: data})
          assertClose(actual.y, expected, dtype === 'float64' ? 2e-12 : 1e-5)
        }
      } finally {
        if (restored) await restored.dispose()
        await model.dispose(); x.dispose()
      }
    }
  })
  await test('raw UOp sub matches C composed helper', async () => {
    const a = pg.uop.variable('sp', 0, 12)
    const b = pg.uop.variable('toks', 1, 4)
    const end = a.add(b)
    const composed = end.sub(a)
    const viaC = pg._core.ffi.poly_uop_sub(a.ctx, end.raw, a.raw)
    assert(composed.key === String(pg._core.ffi.poly_uop_key(viaC)), 'raw subtraction differs from C composition')
    const rawSub = pg._core.ffi.poly_uop_binop(a.ctx, pg._core.ops.SUB, end.raw, a.raw)
    assert(composed.key !== String(pg._core.ffi.poly_uop_key(rawSub)), 'composed subtraction emitted a primitive SUB')
  })

  for (const [n, width] of [[2, 8], [54, 32]]) {
    await test(`dead stage reservoir values and fusion ${n}`, isolatedRuntime(async rt => {
      const { Tensor } = rt
      let expected = Array.from({length: n * width}, (_, i) => i)
      const a = await new Tensor(new Float32Array(expected)).reshape([n, 1, width]).realizeAsync()
      const b = await Tensor.ones([n, 1, width]).realizeAsync()
      const fn = rt.jitAsync((a, b) => {
        const p = a.add(1).contiguous()
        const pieces = []
        for (let i = 0; i < n; i++) {
          const t = p.shrink([[i, i + 1], [0, 1], [0, width]]).reshape([1, width])
          const moved = t.shrink([[0, 1], [1, width]]).cat(t.shrink([[0, 1], [0, 1]]), {dim: 1})
          const boundary = b.shrink([[i, i + 1], [0, 1], [0, width]]).reshape([1, width])
          pieces.push(boundary.shrink([[0, 1], [0, 2]]).cat(
            moved.shrink([[0, 1], [2, width - 2]]), boundary.shrink([[0, 1], [width - 2, width]]), {dim: 1}))
        }
        return a.assign(Tensor.stack(...pieces, {dim: 0}))
      })
      try {
        let eagerBytes
        for (let iteration = 0; iteration < 4; iteration++) {
          expected = expected.map((_, i, values) => {
            const col = i % width
            return col < 2 || col >= width - 2 ? 1 : values[i + 1] + 1
          })
          const before = rt.stats().coreStats
          await fn(a, b)
          assertClose(await a.toArrayAsync(), expected, 0)
          const after = rt.stats().coreStats
          const launches = after.kernelCount - before.kernelCount
          // CUDA can submit both kernels in one graph. Batching must not hide extra copies.
          const capturedCUDA = rt.device === 'cuda' && iteration > 0 && fn.stats().captured
          if (iteration === 0) eagerBytes = after.globalMem - before.globalMem
          if (capturedCUDA) {
            assert(fn.scheduleCount === 1, 'expected a single captured reservoir schedule')
            assert(after.globalMem - before.globalMem === eagerBytes, 'captured reservoir memory traffic changed')
          }
          assert(launches === 2 || (capturedCUDA && launches === 1), `unexpected reservoir launches: ${launches}`)
        }
      } finally { await fn.dispose(); a.dispose(); b.dispose() }
    }))
  }

  await test('assign and optimizers share leading-singleton normalization', isolatedRuntime(async runtime => {
    const { Tensor, nn } = runtime
    const f32 = { dtype: 'float32' }
    // 1. Direct assign accepts removable leading size-1 dims and rejects non-singleton excess dims.
    const s = await new Tensor([3.0], f32).reshape([]).realizeAsync()
    s.assign(new Tensor([7.5], f32))
    await s.realizeAsync()
    assertClose(await s.toArrayAsync(), [7.5])

    const v3 = await new Tensor([0, 0, 0], f32).realizeAsync()
    v3.assign(new Tensor([[[1, 2, 3]]], f32))
    await v3.realizeAsync()
    assertClose(await v3.toArrayAsync(), [1, 2, 3])

    const v4 = await new Tensor([0, 0, 0, 0], f32).realizeAsync()
    v4.assign(new Tensor([[5]], f32))
    await v4.realizeAsync()
    assertClose(await v4.toArrayAsync(), [5, 5, 5, 5])

    for (const [target, bad] of [
      [s, new Tensor([1, 2], f32)],
      [v3, new Tensor([[1, 2, 3], [4, 5, 6]], f32)],
      [v3, new Tensor([[1], [2], [3]], f32)],
    ]) {
      let threw = false
      try { target.assign(bad) } catch (e) { threw = /assign shape mismatch/.test(String(e)) }
      assert(threw, 'expected assign shape mismatch for non-singleton excess dim')
      bad.dispose()
    }
    assertClose(await s.toArrayAsync(), [7.5])
    assertClose(await v3.toArrayAsync(), [1, 2, 3])

    // 2. Public expand() preserves left-padding and does NOT squeeze leading 1s.
    const e1 = Tensor.zeros([1, 3]).expand(3)
    const e2 = Tensor.zeros([1, 1]).expand(4)
    assert(JSON.stringify(e1.shape) === '[1,3]', `expected [1,3], got ${JSON.stringify(e1.shape)}`)
    assert(JSON.stringify(e2.shape) === '[1,4]', `expected [1,4], got ${JSON.stringify(e2.shape)}`)
    e1.dispose(); e2.dispose()

    // 3. All 6 optimizers update scalar [] params with default [1] lr and roll back
    // transactionally when a later parameter has an incompatible shape.
    const factories = [
      ps => new nn.optim.SGD(ps, { lr: 0.1, momentum: 0.5, classic: true }),
      ps => new nn.optim.Adam(ps, { lr: 0.1 }),
      ps => new nn.optim.AdamW(ps, { lr: 0.1 }),
      ps => new nn.optim.RMSprop(ps, { lr: 0.1, momentum: 0.5 }),
      ps => new nn.optim.LARS(ps, { lr: 0.1, momentum: 0.5 }),
      ps => new nn.optim.LAMB(ps, { lr: 0.1 }),
    ]
    const prevTraining = Tensor.training
    Tensor.training = true
    try {
      for (const makeOpt of factories) {
        const p = await new Tensor([3.0], f32).reshape([]).realizeAsync()
        const opt = makeOpt([p])
        const loss = p.mul(p)
        loss.backward()
        await opt.stepAsync()
        const vals = await p.toArrayAsync()
        assert(Number.isFinite(vals[0]) && vals[0] < 3.0, `scalar optimizer failed: ${vals[0]}`)
        loss.dispose(); await opt.dispose(); p.dispose()

        const p0 = await new Tensor([3.0], f32).reshape([]).realizeAsync()
        const p1 = await new Tensor([1, 2, 3], f32).realizeAsync()
        const opt2 = makeOpt([p0, p1])
        p0._grad = await new Tensor([6.0], f32).reshape([]).realizeAsync()
        p1._grad = await new Tensor([[0.5], [0.5], [0.5]], f32).realizeAsync()
        const p0Key = p0.uop.key
        let threw = false
        try { opt2.scheduleStep() } catch (e) {
          threw = e.code === 'OPTIMIZER_GRAPH_INVALID' && e.diagnostic.operation === 'poly_optim_build_step'
        }
        assert(threw, 'expected transactional multi-param optimizer rejection')
        assert(p0.uop.key === p0Key, 'param 0 was mutated despite later param failure')
        assertClose(await p0.toArrayAsync(), [3.0])
        p0._grad.dispose(); p1._grad.dispose(); await opt2.dispose(); p0.dispose(); p1.dispose()
      }
    } finally {
      Tensor.training = prevTraining
    }
    s.dispose(); v3.dispose(); v4.dispose()
  }))

  console.log(`\nResults: ${passed} passed, ${failed} failed, ${skipped} skipped, ${passed + failed + skipped} total`)
  return { passed, failed, skipped }
}

async function checkLogicalRuntimeOption(polygrad, core) {
  const runtime = await polygrad.create({ core, logical: 'never' })
  try {
    const tensor = new runtime.Tensor([1, 2])
    assert(tensor.logicalPolicy === 'never')
    assert(tensor.uopLogical === null)
  } finally {
    await runtime.dispose()
  }
}

module.exports = { checkLogicalRuntimeOption, runTensorTests }
