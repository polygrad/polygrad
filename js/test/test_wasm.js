'use strict'

const polygrad = require('..')
const { checkLogicalRuntimeOption, runTensorTests } = require('./test_tensor')
const { runModelRuntimeTests } = require('./test_model_runtime')
const { runJitTests } = require('./test_jit')
const { runLifecycleTests } = require('./test_lifecycle')
const { runOptimTests } = require('./test_optim')
const { runModelTests } = require('./test_model')
const { runSyncContractTests } = require('./test_sync_contract')
const { PolyRuntime } = require('../src/runtime')
const { createBoundModelClass } = require('../src/model')

function assertClose(actual, expected, tol = 1e-4) {
  if (actual.length !== expected.length) throw new Error(`length mismatch: ${actual.length} vs ${expected.length}`)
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

async function runWasmOwnershipTests() {
  console.log('\n== WASM ownership ==')
  let passed = 0
  let failed = 0

  async function test(name, fn) {
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  await test('Wasm C device lookups agree on CPU identity before JS dispatch', async () => {
    const pg = polygrad.create({ core: 'wasm', device: 'cpu' })
    try {
      const lookup = (fn, name) => pg._core.Module.ccall(fn, 'number', ['string'], [name])
      const wasm = lookup('poly_device_by_name', 'WASM')
      if (!wasm) throw new Error('WASM backend missing')
      for (const fn of ['poly_device_by_name', 'poly_device_identity_backend']) {
        for (const name of ['cpu', 'CPU:0', 'CPU:1']) {
          if (lookup(fn, name) !== (name === 'CPU:1' ? 0 : wasm)) throw new Error(fn + ' resolved ' + name)
        }
      }
    } finally { pg.dispose() }
  })

  for (const operation of ['place', 'device map']) {
    await test(`Wasm CPU alias supports Model ${operation}`, async () => {
      const pg = polygrad.create({ core: 'wasm', device: 'cpu' })
      try {
        const x = pg.Tensor.empty([2])
        const output = x.add(1)
        const model = await pg.Model.fromTensors({
          inputs: { x }, outputs: { output },
          modules: [{ name: 'block', inputs: [x], output }]
        })
        try {
          if (operation === 'place') model.place('CPU')
          else model.setDeviceMap({ block: 'CPU' })
          assertClose((await model.forward({ x: new Float32Array([2, 3]) })).output, [3, 4])
          if (x.uop.device !== 'WASM') throw new Error('CPU alias changed physical graph identity')
          for (const device of ['AUTO', 'bogus']) {
            let rejected = false
            try {
              if (operation === 'place') model.place(device)
              else model.setDeviceMap({ block: device })
            } catch (_) { rejected = true }
            if (!rejected) throw new Error(`explicit placement accepted ${device}`)
          }
          assertClose((await model.forward({ x: new Float32Array([4, 5]) })).output, [5, 6])
        } finally { model.dispose() }
      } finally { pg.dispose() }
    })
  }

  await test('interpreter Model initializes physical storage without a host shadow', async () => {
    const pg = polygrad.create({ core: 'wasm', device: 'interp' })
    let model
    try {
      model = pg.models.MLP({ layers: [2, 3, 1] })
      const stats = pg.stats().coreStats
      if (stats.bufferOwnedSourceBytes !== 0) {
        throw new Error(`Model retained ${stats.bufferOwnedSourceBytes} staging bytes`)
      }
      const result = await model.forwardAsync({ x: [1, 2] })
      if (result.output.length !== 1 || !Number.isFinite(result.output[0])) throw new Error('invalid output')
    } finally { if (model) await model.dispose(); pg.dispose() }
  })

  function lifecycleRuntime(core) {
    const rt = Object.create(PolyRuntime.prototype)
    rt._core = core
    rt._lifetime = {
      alive: true,
      core,
      asyncHost: Boolean(core.caps && core.caps.core === 'wasm' && core.caps.device === 'webgpu')
    }
    rt._closing = false
    rt._disposePromise = null
    rt._activeAsync = 0
    rt._pendingAsync = 0
    rt._jitCallbackActive = false
    rt._asyncDrain = []
    rt.jit = { disposeAll() {} }
    return rt
  }

  await test('async runtime disposal waits for admitted work and rejects later work', async () => {
    const events = []
    const rt = lifecycleRuntime({
      caps: { core: 'wasm', device: 'webgpu' },
      destroy() { events.push('destroy') }
    })
    const release = rt._beginAsync()
    const disposed = rt.dispose()
    let rejected = false
    try { await rt._withAsync(() => events.push('late')) } catch (err) {
      rejected = /disposed/.test(String(err && err.message))
    }
    if (!rejected) throw new Error('runtime admitted work after close started')
    if (events.length) throw new Error(`runtime destroyed before admitted work settled: ${events}`)
    events.push('work')
    release()
    await disposed
    if (events.join(',') !== 'work,destroy') {
      throw new Error(`unexpected runtime teardown order: ${events}`)
    }
    if (rt.dispose() !== disposed) throw new Error('runtime disposal is not idempotent')
  })

  await test('stats rejects collection while async core work is suspended', async () => {
    const rt = lifecycleRuntime({
      caps: { core: 'wasm', device: 'webgpu' },
      ffi: { poly_ctx_stats() { return {} } },
      ctx: 1
    })
    rt.Tensor = { _disposeAll() {} }
    rt.uop = { _disposeAll() {} }
    const release = rt._beginAsync()
    let rejected = false
    try { rt.stats() } catch (err) {
      rejected = /active async work/.test(String(err && err.message))
    }
    release()
    if (!rejected) throw new Error('stats collected residency during active async work')
  })

  await test('Model bundle load rejects suspended Wasm before entering the core', async () => {
    let calls = 0
    const rt = lifecycleRuntime({
      caps: { core: 'wasm', device: 'webgpu' },
      model: { fromBundle() { calls++; return 123 }, free() {} }
    })
    rt._activeAsync = 1
    const Model = createBoundModelClass(rt)
    let error, unexpected
    try { unexpected = Model.load(new Uint8Array([0])) } catch (e) { error = e }
    if (unexpected) await unexpected.dispose()
    if (!error || !/async/.test(error.message) || calls !== 0) throw new Error('bundle load entered suspended core')
  })

  await test('async Model disposal follows its admitted forward on the core queue', async () => {
    const events = []
    let tail = Promise.resolve()
    const core = {
      caps: { core: 'wasm', device: 'webgpu' },
      enqueueAsync(fn) {
        const run = tail.then(fn, fn)
        tail = run.catch(() => {})
        return run
      },
      model: {
        call(handle, entrypoint) {
          if (entrypoint !== 'forward') throw new Error(`unexpected entrypoint ${entrypoint}`)
          events.push(`forward:${handle}`)
          return Promise.resolve(0)
        },
        free(handle) { events.push(`free:${handle}`) },
        bufCount() { return 0 },
        entrypointOutputCount() { return 0 },
        entrypointOutputName() { return null }
      }
    }
    const rt = lifecycleRuntime(core)
    const Model = createBoundModelClass(rt)
    const inst = Model._fromHandle(123)
    const forward = inst.forwardAsync({})
    const disposed = inst.dispose()
    await Promise.all([forward, disposed])
    if (events.join(',') !== 'forward:123,free:123') {
      throw new Error(`unexpected Model teardown order: ${events}`)
    }
    let rejected = false
    try { await inst.forwardAsync({}) } catch (err) {
      rejected = /disposed/.test(String(err && err.message))
    }
    if (!rejected) throw new Error('disposed Model admitted later work')
    if (inst.dispose() !== disposed) throw new Error('Model disposal is not idempotent')
  })

  await test('explicit runtimes keep host buffers independent across dispose cycles', async () => {
    const pgA = await polygrad.create({ core: 'wasm' })
    const pgB = await polygrad.create({ core: 'wasm' })
    try {
      const a = await new pgA.Tensor(new Float32Array([1, 2, 3])).realize()
      const b = await new pgB.Tensor(new Float32Array([10, 20, 30])).realize()
      assertClose(await a.add(1).toArray(), [2, 3, 4])
      assertClose(await b.add(1).toArray(), [11, 21, 31])
      await pgA.dispose()
      assertClose(await b.mul(2).toArray(), [20, 40, 60])
      b.copyFrom(new Float32Array([7, 8, 9]))
      assertClose(await b.add(1).toArray(), [8, 9, 10])
    } finally {
      try { await pgB.dispose() } catch (_) {}
    }

    const pgC = await polygrad.create({ core: 'wasm' })
    try {
      const c = await new pgC.Tensor(new Float32Array([4, 5, 6])).realize()
      assertClose(await c.add(1).toArray(), [5, 6, 7])
    } finally {
      await pgC.dispose()
    }
  })

  await test('Tensor(UOp) rejects a different WASM runtime context', async () => {
    const pgA = await polygrad.create({ core: 'wasm' })
    const pgB = await polygrad.create({ core: 'wasm' })
    try {
      const local = new pgA.Tensor([-2, 0, 3])
      const source = new pgB.Tensor([-2, 0, 3])
      let threw = false
      try {
        new pgA.Tensor(source.uop)
      } catch (e) {
        threw = String(e.message || e).includes('same Polygrad context')
      }
      if (!threw) throw new Error('cross-runtime Tensor(UOp) should be rejected')
      threw = false
      try {
        new pgA.Tensor(local.uop, { _ctx: pgB._core.ctx })
      } catch (e) {
        threw = String(e.message || e).includes('same Polygrad context')
      }
      if (!threw) throw new Error('Tensor(UOp) should reject a foreign _ctx override')
    } finally {
      await pgA.dispose()
      await pgB.dispose()
    }
  })

  await test('Tensor(UOp) rejects a different async WASM runtime', async () => {
    const pgA = await polygrad.createAsync({ core: 'wasm' })
    const pgB = await polygrad.createAsync({ core: 'wasm' })
    try {
      const source = new pgB.Tensor([-2, 0, 3])
      let threw = false
      try {
        new pgA.Tensor(source.uop)
      } catch (e) {
        threw = String(e.message || e).includes('same Polygrad context')
      }
      if (!threw) throw new Error('cross-runtime async Tensor(UOp) should be rejected')
    } finally {
      await pgA.dispose()
      await pgB.dispose()
    }
  })

  await test('UOp operations and custom callbacks reject a different Wasm module', async () => {
    const a = await polygrad.createAsync({core:'wasm'})
    const b = await polygrad.createAsync({core:'wasm'})
    try {
      // Matching construction order can produce identical offsets in separate heaps.
      function graph(rt) {
        const position = rt.uop.variable('model_pos', 0, 11)
        const x = new rt.Tensor([2, 4], {dtype:'float32'})
        const out = rt.Tensor.empty([2], {dtype:'float32'})
        let body, result
        const y = out.customKernel(x, {
          fxn(dst, src) {
            const i = rt.uop.range(2, 0)
            body = dst.index(i).store(src.index(i)).end(i).sink({arg:new rt.uop.KernelInfo('copy')})
            return body
          },
          gradFxn() { return [null, result] }
        })[0]
        return {x, out, body, position, gradient(value) { result = value; return y.sum().gradient(x) }}
      }
      const local = graph(a), other = graph(b)
      const foreign = other.x.uop
      for (const [name, call] of [
        ['kernel', () => local.out.customKernel(local.x, () => other.body)],
        ['gradient UOp', () => local.gradient(foreign)],
        ['gradient Tensor', () => local.gradient(other.x)],
        ['ALU', () => local.x.uop.add(foreign)],
        ['index', () => local.x.uop.index(foreign)],
        ['group', () => local.x.uop.group(foreign)],
        ['namespace', () => a.uop.shape(foreign)],
        ['range', () => a.uop.range(b.uop.constant(2))],
        ['dimension', () => a.Tensor.empty([b.uop.constant(2)])]
      ]) {
        let error
        try { call() } catch (e) { error = e }
        if (!/Runtime|context/.test(error?.message)) throw new Error(name + ' accepted a foreign handle')
      }
      const input = a.Tensor.empty([1])
      const output = input.add(new a.Tensor(local.position))
      const model = position => a.Model.fromTensors({inputs:{input}, outputs:{output}, controls:{position}})
      let error
      try { await model(other.position) } catch (e) { error = e }
      if (!/another Runtime/.test(error?.message)) throw new Error('Model accepted a foreign control')
      await (await model(local.position)).dispose()
      assertClose(await local.x.toArrayAsync(), [2, 4])
    } finally { await a.dispose(); await b.dispose() }
  })

  await test('typed-array input survives jit replay and runtime disposal', async () => {
    const data = new Float32Array([1, 2, 3, 4])
    let pg = await polygrad.create({ core: 'wasm' })
    let Tensor = pg.Tensor
    let x = new Tensor(data)
    const f = pg.jit((a) => a.add(1).mul(2))
    assertClose(await (await f(x)).toArray(), [4, 6, 8, 10])
    assertClose(await (await f(x)).toArray(), [4, 6, 8, 10])
    f.dispose()
    await pg.dispose()

    pg = await polygrad.create({ core: 'wasm' })
    Tensor = pg.Tensor
    x = new Tensor(data)
    assertClose(await x.toArray(), [1, 2, 3, 4])
    assertClose(await x.add(3).toArray(), [4, 5, 6, 7])
    await pg.dispose()
  })

  await test('gradient bridge reacquires heap views after memory growth', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    let grownPtr = 0
    try {
      const Tensor = pg.Tensor
      const x = new Tensor([1, 2, 3], { dtype: 'float32' })
      const loss = x.detach().sum()
      const core = pg._core
      const Module = core.Module
      const originalGradMany = Module._poly_uop_grad_many_ex
      if (typeof originalGradMany !== 'function') throw new Error('missing gradient export')
      const beforeBytes = core.heapU8().buffer.byteLength

      Module._poly_uop_grad_many_ex = (...args) => {
        const rc = originalGradMany(...args)
        grownPtr = Module._malloc(beforeBytes)
        return rc
      }

      let result
      try {
        result = core.ffi.poly_uop_grad_many(
          core.ctx, loss.uopLogical.raw, 0, [x.uopLogical.raw]
        )
      } finally {
        Module._poly_uop_grad_many_ex = originalGradMany
      }

      const afterBytes = core.heapU8().buffer.byteLength
      if (afterBytes <= beforeBytes) throw new Error('forced allocation did not grow WASM memory')
      if (!result || result.grads.length !== 1 || !result.grads[0]) {
        throw new Error('gradient bridge lost the zero-gradient UOp after memory growth')
      }
      if (result.present.length !== 1 || result.present[0] !== false) {
        throw new Error('gradient bridge changed an absent gradient to present after memory growth')
      }
    } finally {
      if (grownPtr && pg._core) pg._core.Module._free(grownPtr)
      await pg.dispose()
    }
  })

  await test('diagnostic snapshots refresh heap views and own their text', async () => {
    const pg = await polygrad.createAsync({core:'wasm'})
    const core = pg._core, Module = core.Module
    const original = Module._poly_tokenizer_from_json_checked
    const before = core.heapU8().byteLength
    let allocation = 0
    try {
      Module._poly_tokenizer_from_json_checked = (...args) => {
        const result = original(...args)
        allocation = Module._malloc(before)
        return result
      }
      let error
      try { pg.Tokenizer.fromJSON('{}') } catch (e) { error = e }
      if (!error || error.code !== 'TOKENIZER_IMPORT') throw new Error('lost diagnostic after heap growth')
      if (core.heapU8().byteLength <= before) throw new Error('memory did not grow')
      const message = error.diagnostic.message
      Module._poly_tokenizer_from_json_checked = original
      const tok = pg.Tokenizer.fromJSON(JSON.stringify(require('../../test/fixtures/tokenizer_byte_bpe.json')))
      tok.free()
      if (error.diagnostic.message !== message) throw new Error('snapshot retained a heap view')
    } finally {
      Module._poly_tokenizer_from_json_checked = original
      if (allocation) Module._free(allocation)
      await pg.dispose()
    }
  })

  await test('Wasm view readback owns its bytes without staging', async () => {
    const pg = await polygrad.createAsync({core:'wasm', device:'cpu'})
    const { Module, ctx, ffi } = pg._core
    const read = Module._poly_buffer_read
    let staged = 0
    try {
      const x = new pg.Tensor(Float32Array.of(1, 2, 3, 4)).add(1).realize()
      const view = x.shrink([[1, 3]]).realize()
      Module._poly_buffer_read = (...args) => { staged++; return read(...args) }
      const before = pg.stats().coreStats
      const saved = view.toArray()
      x.copyFrom(Float32Array.of(5, 6, 7, 8))
      assertClose(await view.toArrayAsync(), [6, 7])
      assertClose(saved, [3, 4])
      const after = pg.stats().coreStats
      if (staged || after.bufferReadCount !== before.bufferReadCount + 2 ||
          after.bufferReadBytes !== before.bufferReadBytes + 16) throw new Error('unexpected readback traffic')

      const buf = ffi.poly_uop_buffer(ctx, view._currentUopRaw())
      let error
      try { ffi.poly_buffer_read(ctx, buf, saved.byteLength + 1) } catch (e) { error = e }
      if (error?.code !== 'BUFFER_READ_FAILED') throw new Error('read past the view was not rejected')
    } finally {
      Module._poly_buffer_read = read
      await pg.dispose()
    }
  })

  await test('host write allocation failure does not write through address zero', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const core = pg._core
    const Module = core.Module
    const originalMalloc = Module._malloc
    const originalWrite = Module._poly_buffer_write
    const prefix = core.heapU8().slice(0, 16)
    try {
      const buf = core.ffi.poly_uop_buffer_by_id(core.ctx, core.dtypeIds.float32, 4)
      let writes = 0
      Module._malloc = () => 0
      Module._poly_buffer_write = () => { writes++; return -1 }
      let rejected = false
      try { core.ffi.poly_buffer_write(core.ctx, buf, new Float32Array([1, 2, 3, 4])) }
      catch (error) { rejected = /allocation/.test(error.message) }
      const unchanged = prefix.every((byte, i) => core.heapU8()[i] === byte)
      if (!rejected || writes || !unchanged)
        throw new Error('allocation failure reached address zero or the C writer')
    } finally {
      core.heapU8().set(prefix, 0)
      Module._malloc = originalMalloc
      Module._poly_buffer_write = originalWrite
      await pg.dispose()
    }
  })

  await test('Model marshalling allocation failures release rows before entering C', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const malloc = Module._malloc, free = Module._free
    const call = Module._poly_model_call, train = Module._poly_model_train_step
    const callTensors = Module._poly_model_call_tensors
    const outputCount = Module._poly_model_entrypoint_output_count
    const prefix = core.heapU8().slice(0, 32)
    const live = new Set()
    try {
      for (const operation of ['call', 'tensors', 'train']) {
        for (let failAt = 1; failAt <= (operation === 'call' ? 4 : 5); failAt++) {
          let allocations = 0, entered = 0, rejected = false
          Module._malloc = size => {
            if (++allocations === failAt) return 0
            const ptr = malloc(size)
            if (ptr) live.add(ptr)
            return ptr
          }
          Module._free = ptr => { live.delete(ptr); free(ptr) }
          Module._poly_model_call = Module._poly_model_train_step = () => { entered++; return 0 }
          Module._poly_model_call_tensors = () => { entered++; return 0 }
          Module._poly_model_entrypoint_output_count = () => 1
          try {
            if (operation === 'call') core.model.call(1, 'forward', ['x'], [new Float32Array([1])])
            else if (operation === 'tensors') core.model.callTensors(1, 'forward', ['x'], [new Float32Array([1])])
            else core.model.trainStep(1, ['x'], [new Float32Array([1])], 'loss')
          } catch (error) { rejected = /allocation/.test(error.message) }
          if (!rejected || entered || live.size || !prefix.every((byte, i) => core.heapU8()[i] === byte))
            throw new Error(`${operation} allocation ${failAt} reached C/address zero or leaked rows`)
        }
      }
    } finally {
      Module._malloc = malloc; Module._free = free
      Module._poly_model_call = call; Module._poly_model_train_step = train
      Module._poly_model_call_tensors = callTensors
      Module._poly_model_entrypoint_output_count = outputCount
      for (const ptr of live) free(ptr)
      core.heapU8().set(prefix, 0)
      await pg.dispose()
    }
  })

  await test('generated multi-array adapters clean up each allocation failure and thrown call', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const malloc = Module._malloc, free = Module._free, pool = Module._poly_tensor_pool
    const live = new Set(), prefix = core.heapU8().slice(0, 32)
    try {
      for (let failAt = 1; failAt <= 4; failAt++) {
        let allocated = 0, entered = 0, rejected = false
        Module._malloc = size => {
          if (++allocated === failAt) return 0
          const ptr = malloc(size) >>> 0
          if (ptr) live.add(ptr)
          return ptr
        }
        Module._free = ptr => { live.delete(ptr); free(ptr) }
        Module._poly_tensor_pool = () => { entered++; throw new Error('injected call failure') }
        try { core.ffi.poly_tensor_pool(core.ctx, 0, [1], 1, [1], [1]) }
        catch (e) { rejected = /allocation|injected/.test(e.message) }
        if (!rejected || entered !== (failAt === 4 ? 1 : 0) || live.size ||
            !prefix.every((v, i) => core.heapU8()[i] === v))
          throw new Error(`multi-array failure ${failAt} leaked, entered C, or wrote address zero`)
      }
    } finally {
      Module._malloc = malloc; Module._free = free; Module._poly_tensor_pool = pool
      for (const ptr of live) free(ptr)
      core.heapU8().set(prefix, 0)
      await pg.dispose()
    }
  })

  await test('generated Tensor pair adapters release failed outputs and preserve unsigned handles', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const sort = Module._poly_tensor_sort, release = Module._poly_tensor_release
    const freed = []
    try {
      Module._poly_tensor_release = ptr => freed.push(ptr)
      for (const outcome of ['error', 'throw', 'success']) {
        Module._poly_tensor_sort = (ctx, src, dim, descending, first, second) => {
          core.heap32()[first >>> 2] = 0x80000004
          core.heap32()[second >>> 2] = 0xf0000008
          if (outcome === 'throw') throw new Error('injected failure')
          return outcome === 'error' ? -1 : 0
        }
        const before = freed.length
        let result, error
        try { result = core.ffi.poly_tensor_sort(core.ctx, 0, 0, 0) }
        catch (e) { error = e }
        if (outcome === 'success') {
          if (error || result[0] !== 0x80000004 || result[1] !== 0xf0000008 || freed.length !== before)
            throw new Error('owned handles changed or were released on success')
        } else if (!error || freed.slice(before).join() !== [0x80000004, 0xf0000008].join()) {
          throw new Error('failed pair leaked handles')
        }
      }
    } finally {
      Module._poly_tensor_sort = sort; Module._poly_tensor_release = release
      await pg.dispose()
    }
  })

  await test('generated optional Tensor output frees partial results on failure', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const pool = Module._poly_tensor_max_pool2d, release = Module._poly_tensor_release
    const freed = []
    try {
      Module._poly_tensor_release = ptr => freed.push(ptr)
      Module._poly_tensor_max_pool2d = (...args) => {
        core.heap32()[args[9] >>> 2] = 0x80000004
        return 0
      }
      const result = core.ffi.poly_tensor_max_pool2d(core.ctx, 0, [1], 1, [1], [1], [], 0, false, true)
      if (result !== null || freed.join() !== [0x80000004].join())
        throw new Error('optional output leaked after failed values result')
      Module._poly_tensor_max_pool2d = (...args) => {
        if (args[9] !== 0) throw new Error('unrequested output was allocated')
        return 0x80000008
      }
      const value = core.ffi.poly_tensor_max_pool2d(core.ctx, 0, [1], 1, [1], [1], [], 0, false, false)
      if (value !== 0x80000008 || freed.length !== 1) throw new Error('single output changed')
    } finally {
      Module._poly_tensor_max_pool2d = pool; Module._poly_tensor_release = release
      await pg.dispose()
    }
  })

  await test('generated device calls retain arguments until rejected readback settles', async () => {
    const pg = polygrad.create({ core: 'wasm' })
    const { createWasmCoreFromModule } = require('../src/core/wasm_common')
    const Module = pg._core.Module
    const cold = createWasmCoreFromModule(Module, 'webgpu')
    const originalCall = Module.ccall, originalFree = Module._free
    let input = 0, freed = 0, rejectCall, result
    let entered
    const called = new Promise(resolve => { entered = resolve })
    const bytes = new Uint8Array([1, 3, 5, 7])
    try {
      Module._free = ptr => {
        if (ptr === input) freed++
        return originalFree(ptr)
      }
      Module.ccall = (name, ret, types, args, options) => {
        if (name !== 'poly_model_import_weights' || ret !== 'number' ||
            types.join() !== 'number,number,number' || args.length !== 3 || !options.async)
          throw new Error('generated import signature changed')
        input = args[1]
        entered()
        return new Promise((resolve, reject) => { rejectCall = reject })
      }
      // No pending placement: isolate the production import adapter without a GPU.
      result = cold.model.importWeights(1, bytes).then(
        () => { entered(); return new Error('injected device rejection was swallowed') },
        error => { entered(); return error })
      await called
      if (!rejectCall) throw new Error('device call did not reach the pending C boundary')
      if (freed || cold.heapU8().slice(input, input + bytes.length).join() !== bytes.join())
        throw new Error('input storage was released before the device call settled')
      rejectCall(new Error('injected device failure'))
      const error = await result
      if (error.message !== 'injected device failure' || freed !== 1)
        throw new Error('device failure did not propagate with exactly one argument release')
    } finally {
      if (rejectCall) rejectCall(new Error('test cleanup'))
      if (result) await result
      Module.ccall = originalCall
      Module._free = originalFree
      await cold.destroy()
      await pg.dispose()
    }
  })

  await test('cold WebGPU host registration failure preserves the previous binding', async () => {
    const pg = await polygrad.create({ core: 'wasm' })
    const { createWasmCoreFromModule } = require('../src/core/wasm_common')
    const Module = pg._core.Module
    const cold = createWasmCoreFromModule(Module, 'webgpu')
    // Install the frontend-key owner, as normal runtime construction does.
    const coldRuntime = new PolyRuntime(cold)
    const originalSet = Module._poly_buffer_set
    const originalWrite = Module._poly_buffer_write
    try {
      const buf = cold.ffi.poly_uop_buffer_on_device_by_id(cold.ctx, cold.dtypeIds.float32, 4, cold.deviceIds.webgpu)
      cold.ffi.poly_uop_retain(cold.ctx, buf)
      cold.ffi.poly_ctx_reset_counters(cold.ctx)
      cold.ffi.poly_buffer_write(cold.ctx, buf, new Float32Array([1, 2, 3, 4]))
      const firstStats = cold.ffi.poly_ctx_stats(cold.ctx)
      if (firstStats.bufferWriteCount !== 1 || firstStats.bufferWriteBytes !== 16)
        throw new Error('cold HOST snapshot must count one 16-byte write')
      const key = String(Module._poly_buffer_get_key(cold.ctx, buf))
      const originalBytes = Module.__polygradHostBuffers.get(key)
      let writes = 0
      Module._poly_buffer_write = (...args) => { writes++; return originalWrite(...args) }
      Module._poly_buffer_set = () => -1
      let rejected = false
      try { cold.ffi.poly_buffer_write(cold.ctx, buf, new Float32Array([9, 8, 7, 6])) }
      catch (error) { rejected = /poly_buffer_set/.test(error.message) }
      if (!rejected) throw new Error('failed C attachment was reported as success')
      if (writes !== 0) throw new Error('old storage was written before attachment succeeded')
      const failedStats = cold.ffi.poly_ctx_stats(cold.ctx)
      if (failedStats.bufferWriteCount !== 1 || failedStats.bufferWriteBytes !== 16)
        throw new Error('failed HOST publication must not count a write')
      if (String(Module._poly_buffer_get_key(cold.ctx, buf)) !== key ||
          Module.__polygradHostBuffers.get(key) !== originalBytes)
        throw new Error('failed attachment changed the old C/JS binding')
      assertClose(new Float32Array(originalBytes.buffer, originalBytes.byteOffset, 4), [1, 2, 3, 4])
      Module._poly_buffer_set = originalSet
      Module._poly_buffer_write = originalWrite
      cold.ffi.poly_buffer_write(cold.ctx, buf, new Float32Array([9, 8, 7, 6]))
      const nextKey = String(Module._poly_buffer_get_key(cold.ctx, buf))
      const nextBytes = Module.__polygradHostBuffers.get(nextKey)
      assertClose(new Float32Array(nextBytes.buffer, nextBytes.byteOffset, 4), [9, 8, 7, 6])
      const nextStats = cold.ffi.poly_ctx_stats(cold.ctx)
      if (nextStats.bufferWriteCount !== 2 || nextStats.bufferWriteBytes !== 32)
        throw new Error('HOST snapshot replacement must count exactly once')
      cold.ffi.poly_ctx_reset_counters(cold.ctx)
      const resetStats = cold.ffi.poly_ctx_stats(cold.ctx)
      if (resetStats.bufferWriteCount !== 2 || resetStats.bufferWriteBytes !== 32)
        throw new Error('execution-counter reset must preserve cumulative HOST transfer counters')
    } finally {
      Module._poly_buffer_set = originalSet
      Module._poly_buffer_write = originalWrite
      await coldRuntime.dispose()
      await pg.dispose()
    }
  })

  await test('Model Tensor bindings preserve high wasm32 addresses', async () => {
    const pg = polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const keys = ['_poly_model_call_with_controls', '_poly_model_call_tensors_with_controls',
      '_poly_model_entrypoint_output_count']
    const saved = Object.fromEntries(keys.map(key => [key, Module[key]]))
    try {
      // The handles are never dereferenced: test actual marshalling in a small heap.
      for (const address of [1024, 0x80000400, 0x80000400 | 0]) {
        core.registerHostBuffer(BigInt(address >>> 0), new Uint8Array([1]))
        core.unregisterHostBuffer(address)
        if (Module.__polygradHostBuffers.has(String(address >>> 0)))
          throw new Error('signed release key leaked its host buffer')
        let calls = 0
        const check = (model, entry, rows, count) => {
          const row = core.heap32().subarray(rows >>> 2, (rows >>> 2) + 7)
          if (count !== 1 || (row[4] >>> 0) !== (address >>> 0) || row[1] || row[2])
            throw new Error('Tensor pointer was treated as host data')
          calls++
          return 0
        }
        Module._poly_model_call_with_controls = check
        Module._poly_model_entrypoint_output_count = () => 1
        Module._poly_model_call_tensors_with_controls = (...args) => {
          check(...args)
          core.heap32()[args[6] >>> 2] = address | 0
          return 0
        }
        if (core.model.call(1, 'forward', ['x'], [address]) !== 0)
          throw new Error('Model call failed')
        const outputs = core.model.callTensors(1, 'forward', ['x'], [address])
        if (calls !== 2 || outputs.length !== 1 || outputs[0] !== (address >>> 0))
          throw new Error('Model Tensor output did not normalize its address')
      }
    } finally {
      for (const key of keys) Module[key] = saved[key]
      await pg.dispose()
    }
  })

  await test('tokenizer marshalling uses unsigned wasm32 addresses above 2GB', async () => {
    const pg = polygrad.create({ core:'wasm' })
    const core = pg._core, Module = core.Module
    const keys = ['_malloc', '_free', 'HEAP32', 'HEAPU8', '_poly_gguf_decode', '_poly_gguf_decoded_free',
      '_poly_tokenizer_from_gguf']
    const saved = Object.fromEntries(keys.map(key => [key, Module[key]]))
    try {
      // Sparse fake memory tests address arithmetic without reserving gigabytes.
      Module.HEAP32 = {}
      Module.HEAPU8 = { set(bytes, offset) {
        if (offset !== 0x80000010 || bytes[0] !== 42) throw new Error('signed byte offset')
      } }
      let address = 0x80000000
      Module._malloc = () => { address += 16; return address | 0 }
      Module._free = () => {}
      Module._poly_gguf_decode = (bytes, length, out) => {
        Module.HEAP32[out >>> 2] = 1234
        return 0
      }
      Module._poly_gguf_decoded_free = decoded => {
        if (decoded !== 1234) throw new Error('wrong decoded pointer')
      }
      Module._poly_tokenizer_from_gguf = decoded => decoded === 1234 ? 5678 : 0
      if (core.model.tokenizerFromGGUF(new Uint8Array([42])) !== 5678) throw new Error('lost high-address output')
    } finally {
      for (const key of keys) Module[key] = saved[key]
      pg.dispose()
    }
  })

  await test('detokenize enforces byte length, bounds, and cleanup', async () => {
    const pg = polygrad.create({ core: 'wasm' })
    const core = pg._core, Module = core.Module
    const keys = ['_malloc', '_free', 'HEAP32', 'HEAPU8', '_poly_detokenize']
    const saved = Object.fromEntries(keys.map(key => [key, Module[key]]))
    try {
      const allocs = new Set()
      let nextAddr = 0x80000000
      Module.HEAP32 = {}
      Module.HEAPU8 = {
        subarray(start, end) {
          if (start !== 0x80000020 || end !== 0x80000023) throw new Error(`wrong slice [${start}, ${end})`)
          return new Uint8Array([65, 0, 66])
        }
      }
      Module._malloc = () => { nextAddr += 16; const p = nextAddr >>> 0; allocs.add(p); return p | 0 }
      Module._free = p => { allocs.delete(p >>> 0) }
      Module._poly_detokenize = (_tok, _ids, _n, out, maxLen) => {
        if (!out) return 3
        if (maxLen !== 4) throw new Error(`wrong maxLen ${maxLen}`)
        return 3
      }
      const text = core.model.detokenize(1, new Int32Array([65, 0, 66]))
      if (text !== 'A\u0000B') throw new Error(`unexpected decoded text ${JSON.stringify(text)}`)
      if (allocs.size !== 0) throw new Error(`leaked ${allocs.size} wasm buffers`)

      // INT_MAX output length must fail before len + 1 overflow and free idsPtr.
      Module._poly_detokenize = () => 0x7fffffff
      let threw = false
      try { core.model.detokenize(1, new Int32Array([1])) } catch (_) { threw = true }
      if (!threw || allocs.size !== 0) throw new Error('INT_MAX detokenize length was not rejected cleanly')

      // Second-pass length mismatch must throw and free both buffers.
      Module._poly_detokenize = (_tok, _ids, _n, out) => out ? 2 : 3
      threw = false
      try { core.model.detokenize(1, new Int32Array([1])) } catch (_) { threw = true }
      if (!threw || allocs.size !== 0) throw new Error('second-pass detokenize mismatch was not rejected cleanly')
    } finally {
      for (const key of keys) Module[key] = saved[key]
      pg.dispose()
    }
  })

  return { passed, failed }
}

async function runWasmInterpTests() {
  console.log('\n== WASM interp ==')
  let passed = 0
  let failed = 0

  async function test(name, fn) {
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  await test('realized expression assign keeps interp placement', async () => {
    const pg = await polygrad.create({ core: 'wasm', device: 'interp' })
    try {
      const Tensor = pg.Tensor
      const x = await new Tensor([1]).add(1).realize()
      const xBuffer = x.uop.buffer.key
      x.assign(new Tensor([9]))
      await x.realize()
      if (x.uop.buffer.key !== xBuffer) {
        throw new Error('realized assign did not reuse current buffer')
      }
      assertClose(await x.toArray(), [9])
    } finally {
      await pg.dispose()
    }
  })

  return { passed, failed }
}

async function main() {
  await checkLogicalRuntimeOption(polygrad, 'wasm')
  const pg = await polygrad.create({ core: 'wasm' })
  try {
    const syncResult = await runSyncContractTests(polygrad, pg, { core: 'wasm' })
    const tensorResult = await runTensorTests(pg, () => polygrad.create({ core: 'wasm', device: pg.device }))
    const instanceResult = await runModelRuntimeTests(pg, (opts = {}) => polygrad.create({ core: 'wasm', device: pg.device, ...opts }))
    const jitResult = await runJitTests(pg, '', opts => polygrad.create({core:'wasm', device:pg.device, ...opts}))
    const lifecycleResult = await runLifecycleTests(opts => polygrad.create({core:'wasm', device:pg.device, ...opts}))
    const optimResult = await runOptimTests(pg)
    const modelResult = await runModelTests(pg)
    await pg.dispose()
    const ownershipResult = await runWasmOwnershipTests()
    const interpResult = await runWasmInterpTests()
    const failed = syncResult.failed + tensorResult.failed + instanceResult.failed + jitResult.failed +
      optimResult.failed + modelResult.failed + ownershipResult.failed + interpResult.failed + lifecycleResult.failed
    if (failed > 0) process.exit(1)
  } catch (e) {
    try { await pg.dispose() } catch (_) {}
    throw e
  }
}

let completed = false
process.once('beforeExit', () => {
  if (!completed) {
    console.error('Wasm tests exited with unfinished asynchronous work')
    process.exitCode = 1
  }
})
main().then(() => { completed = true }).catch(e => { console.error(e); process.exit(1) })
