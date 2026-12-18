'use strict'

// Serialized into a browser page by the runner below. Both loaders exercise
// the public option; async runtimes must also retain independent GPU policies.
async function checkPolicy(pg, asyncMode, policy) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  const create = opts => asyncMode ? pg.createAsync(opts) : pg.create(opts)
  const opts = {core:'wasm', device:'webgpu', webgpuSubmissionPolicy:policy}
  const rt = await create(opts)
  let other
  try {
    assert(rt.caps.webgpuSubmissionPolicy === policy, 'runtime lost its policy')
    const opposite = policy === 'separate-fresh' ? 'batched-reuse' : 'separate-fresh'
    let conflict
    try { other = await create({...opts, webgpuSubmissionPolicy:opposite}) }
    catch (error) { conflict = error }
    if (asyncMode) {
      assert(other && !conflict, 'async policies must be independent')
      const t = new other.Tensor([5])
      try { assert((await t.toArrayAsync())[0] === 5, 'other runtime read failed') }
      finally { await t.dispose() }
      assert(other.caps.webgpuSubmissionPolicy === opposite, 'other policy changed')
    } else {
      assert(conflict && /policy.*initialized.*createAsync/.test(conflict.message),
        'shared sync module must reject conflicting policies before allocation')
    }

    const x = new rt.Tensor(new Float32Array([1, 2, 3, 4]))
    await x.realizeAsync()
    const state = rt._core.Module.__polygradWebGpuState, device = state.device
    assert(state.submissionPolicy === policy, 'GPU state lost its policy')
    if (other) assert(other._core.Module.__polygradWebGpuState !== state, 'GPU state leaked between modules')
    const createEncoder = device.createCommandEncoder, createBuffer = device.createBuffer
    const submit = device.queue.submit
    let submissions = 0, dispatches = 0, inject = false, holdMap = false, releaseMap, mapped
    const staging = []
    device.createCommandEncoder = function(...args) {
      const enc = createEncoder.apply(this, args), begin = enc.beginComputePass
      enc.beginComputePass = function(...args) {
        const pass = begin.apply(this, args), dispatch = pass.dispatchWorkgroups
        pass.dispatchWorkgroups = function(...args) {
          dispatches++
          return dispatch.apply(this, inject && dispatches === 2 ? [0x7fffffff, 1, 1] : args)
        }
        return pass
      }
      return enc
    }
    device.queue.submit = function(...args) { submissions++; return submit.apply(this, args) }
    device.createBuffer = function(desc) {
      const buffer = createBuffer.call(this, desc)
      if (desc.usage & GPUBufferUsage.MAP_READ) {
        const rec = {buffer, destroyed:false}, destroy = buffer.destroy, map = buffer.mapAsync
        staging.push(rec)
        buffer.destroy = function() { rec.destroyed = true; return destroy.call(this) }
        buffer.mapAsync = async function(...args) {
          await map.apply(this, args)
          if (holdMap) await new Promise(resolve => { releaseMap = resolve; mapped() })
        }
      }
      return buffer
    }
    const owned = [x]
    const make = () => {
      const a = x.mul(3.125).contiguous(), y = a.add(1.625)
      owned.push(a, y)
      return y
    }
    try {
      const y = make()
      await y.realizeAsync()
      assert(dispatches === 2, 'dependent kernel fixture changed')
      assert(submissions === (policy === 'separate-fresh' ? 2 : 1), 'submission policy was ignored')
      for (let i = 0; i < 3; i++) {
        const values = await y.toArrayAsync()
        assert(values.join(',') === '4.75,7.875,11,14.125', 'readback values changed')
      }
      assert(staging.length === (policy === 'separate-fresh' ? 3 : 1), 'staging policy was ignored')
      assert(staging.every(s => s.destroyed === (policy === 'separate-fresh')), 'completed staging lifetime changed')

      dispatches = 0; inject = true
      const bad = make()
      let rejected = false
      try { await bad.toArrayAsync() } catch (_) { rejected = true }
      assert(dispatches === 2 && rejected, 'later invalid dispatch published a result')
      inject = false
      assert((await bad.toArrayAsync()).join(',') === '4.75,7.875,11,14.125', 'failed realization did not recover')

      const placeholder = rt.Tensor.empty([4])
      owned.push(placeholder)
      const model = await rt.Model.fromCallableAsync(({x}) =>
        ({y:x.mul(2).contiguous().add(3), z:x}), {inputs:{x:placeholder}})
      try {
        const result = await model.forwardAsync({x:new Float32Array([1,2,3,4])})
        assert(result.y.join(',') === '5,7,9,11' && result.z.join(',') === '1,2,3,4',
          'Model aggregate readback changed')
        dispatches = 0; inject = true; rejected = false
        try { await model.forwardAsync({x:new Float32Array([1,2,3,4])}) }
        catch (_) { rejected = true }
        assert(rejected && dispatches >= 2,
          `Model invalid dispatch: rejected=${rejected}, dispatches=${dispatches}`)
        inject = false; rejected = false
        try { await model.readBufferAsync('y') } catch (_) { rejected = true }
        assert(rejected, 'Model exposed its unwritten output after failure')
      } finally { inject = false; await model.dispose() }

      holdMap = true
      const mapStarted = new Promise(resolve => { mapped = resolve })
      const pending = y.toArrayAsync()
      await mapStarted
      const close = rt.dispose()
      assert(!staging.at(-1).destroyed, 'pending staging was destroyed before mapping completed')
      releaseMap()
      assert((await pending).join(',') === '4.75,7.875,11,14.125', 'pending read changed during disposal')
      await close
      assert(staging.every(s => s.destroyed), 'runtime disposal retained staging')
      assert(rt.dispose() === close, 'disposal must remain idempotent')
      if (other) {
        const t = new other.Tensor([9])
        try { assert((await t.toArrayAsync())[0] === 9, 'disposing a runtime affected its peer') }
        finally { await t.dispose() }
      }
    } finally {
      if (releaseMap) releaseMap()
      device.createCommandEncoder = createEncoder; device.createBuffer = createBuffer
      device.queue.submit = submit
      for (const tensor of owned) await tensor.dispose()
    }
  } finally { await rt.dispose(); if (other) await other.dispose() }
  return {asyncMode, policy, passed:true}
}

async function checkArithmetic(pg, asyncMode, policy) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  const rt = await (asyncMode ? pg.createAsync : pg.create)(
    {core:'wasm', device:'webgpu', webgpuSubmissionPolicy:policy})
  const owned = []
  const keep = value => { owned.push(value); return value }
  const tensor = (values, dtype = 'int32') => keep(new rt.Tensor(values, {dtype}))
  let checks = 0
  const rejects = async (run, message) => {
    let rejected = false
    try { await run() } catch (_) { rejected = true }
    assert(rejected, message); checks++
  }
  try {
    for (const dtype of ['int8','uint8','int16','uint16','int32','uint32']) {
      const a = tensor([7,9], dtype), bad = tensor([0,3], dtype), good = tensor([1,3], dtype)
      await a.realizeAsync(); await bad.realizeAsync(); await good.realizeAsync()
      for (const op of ['trunc','floor','mod']) {
        const apply = b => keep(op === 'mod' ? a.mod(b) : a.div(b, op))
        const result = apply(bad)
        await rejects(() => result.realizeAsync(), `${dtype} ${op} accepted a zero divisor`)
        await rejects(() => result.toArrayAsync(), `${dtype} ${op} published failed output`)
        const expected = op === 'mod' ? '0,0' : '7,3'
        assert((await apply(good).toArrayAsync()).join(',') === expected,
          `${dtype} ${op} did not recover in the same runtime`)
      }
      if (dtype.startsWith('int')) {
        const bits = Number(dtype.slice(3)), minimum = -(2 ** (bits - 1))
        const low = tensor([minimum,7], dtype), minusOne = tensor([-1,1], dtype)
        await low.realizeAsync(); await minusOne.realizeAsync()
        for (const op of ['trunc','mod']) {
          const result = keep(op === 'mod' ? low.mod(minusOne) : low.div(minusOne, op))
          await rejects(() => result.toArrayAsync(), `${dtype} ${op} accepted MIN/-1`)
        }
      }
    }
    const a = tensor([7,9]), one = tensor([1,1]), bad = tensor([0,1])
    await a.realizeAsync(); await one.realizeAsync(); await bad.realizeAsync()
    for (const result of [keep(a.div(0,'trunc')), keep(a.mod(0))])
      await rejects(() => result.toArrayAsync(), 'literal zero divisor was accepted')
    const padded = keep(keep(a.div(one,'trunc')).pad([[1,1]]))
    assert((await padded.toArrayAsync()).join(',') === '0,7,9,0',
      'invalid padded coordinates reported an arithmetic fault')

    // A later checked dispatch must not reset an earlier error. The long case
    // crosses the batch's bounded submission boundary while retaining status.
    let chain = keep(a.div(bad,'trunc'))
    const length = !asyncMode && policy === 'batched-reuse' ? 65 : 2
    for (let i = 0; i < length; i++) chain = keep(keep(chain.contiguous()).div(one,'trunc'))
    await rejects(() => chain.toArrayAsync(), 'a later dispatch erased the batch arithmetic error')

    const makeModel = () => rt.Model.fromCallableAsync(({a,b}) =>
      ({y:a.div(b,'trunc').contiguous().add(1)}), {inputs:{
        a:keep(rt.Tensor.empty([2], {dtype:'int32'})),
        b:keep(rt.Tensor.empty([2], {dtype:'int32'}))}})
    const model = await makeModel()
    try {
      await rejects(() => model.forwardAsync({a:new Int32Array([7,9]), b:new Int32Array([0,3])}),
        'Model aggregate readback published an arithmetic failure')
      await rejects(() => model.readBufferAsync('y'), 'Model exposed poisoned arithmetic output')
      await rejects(() => model.forwardAsync({a:new Int32Array([7,9]), b:new Int32Array([1,3])}),
        'failed Model reused poisoned output storage')
    } finally { await model.dispose() }
    // Execution errors poison attempted writes. A fresh Model supplies fresh
    // storage while the Runtime and untouched input tensors remain usable.
    const fresh = await makeModel()
    try {
      const result = await fresh.forwardAsync({a:new Int32Array([7,9]), b:new Int32Array([1,3])})
      assert(result.y.join(',') === '8,4', 'fresh Model failed after an arithmetic error')
    } finally { await fresh.dispose() }
    return {arithmetic:true, asyncMode, policy, checks, passed:true}
  } finally {
    for (const value of owned) await value.dispose()
    await rt.dispose()
  }
}

async function checkNodePolicyEnvironment(pg) {
  const assert = require('node:assert/strict')
  const keys = ['POLY_CORE', 'POLY_DEV', 'DEV']
  const saved = Object.fromEntries(keys.map(key => [key, process.env[key]]))
  const cases = [
    {env:{POLY_DEV:'webgpu'}, opts:{core:'wasm'}},
    {env:{POLY_DEV:'webgpu'}, opts:{core:'wasm', device:'auto'}},
    {env:{DEV:'webgpu'}, opts:{core:'wasm'}},
    {env:{POLY_CORE:'wasm', POLY_DEV:'webgpu'}, opts:{}},
    {env:{POLY_DEV:'cpu'}, opts:{core:'wasm', device:'webgpu'}},
    {env:{POLY_DEV:'webgpu', DEV:'cpu'}, opts:{core:'wasm'}},
    {env:{POLY_DEV:'webgpu'}, opts:{core:'wasm', device:'cpu'}, reject:true},
    {env:{POLY_DEV:'cpu', DEV:'webgpu'}, opts:{core:'wasm'}, reject:true},
    {env:{POLY_CORE:'native', POLY_DEV:'webgpu'}, opts:{}, reject:true},
  ]
  try {
    for (const asyncMode of [false, true]) for (const scenario of cases) {
      for (const key of keys) delete process.env[key]
      Object.assign(process.env, scenario.env)
      const create = async () => {
        const opts = {...scenario.opts, webgpuSubmissionPolicy:'separate-fresh'}
        const rt = await (asyncMode ? pg.createAsync(opts) : pg.create(opts))
        try {
          assert.equal(rt.device, 'webgpu')
          assert.equal(rt.caps.webgpuSubmissionPolicy, 'separate-fresh')
        } finally { await rt.dispose() }
      }
      if (scenario.reject) await assert.rejects(create, /webgpuSubmissionPolicy/)
      else await create()
    }
  } finally {
    for (const key of keys) {
      if (saved[key] === undefined) delete process.env[key]
      else process.env[key] = saved[key]
    }
  }
  console.log('WebGPU policy Node environment selection: 18 passed')
}

// Each case gets a fresh page. Both sync runtimes compile the same shader
// into the shared module, so clearing one must preserve the other's handle.
async function checkSharedPipeline(pg, policy) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  const opts = {core:'wasm', device:'webgpu', webgpuSubmissionPolicy:policy}
  const a = pg.create(opts), b = pg.create(opts)
  const run = async (rt, start) => {
    const x = new rt.Tensor(Float32Array.of(start, start + 1)), y = x.add(2)
    try {
      const values = await y.toArrayAsync()
      assert(values[0] === start + 2 && values[1] === start + 3, 'peer result changed')
    } finally { await y.dispose(); await x.dispose() }
  }
  try {
    await run(a, 1)
    const {pipelines, pipelineKeyToId} = a._core.Module.__polygradWebGpuState
    const [id] = pipelines.keys()
    const check = refs => {
      assert(pipelines.size === 1 && pipelines.get(id)?.refs === refs, 'wrong shared pipeline owners')
      assert(pipelineKeyToId.get(pipelines.get(id).key) === id, 'lost shared pipeline key')
    }
    check(1)
    await run(b, 4)
    check(2)
    a.clearCaches()
    check(1)
    await run(b, 6)
    await run(a, 8)
    check(2)
    await a.dispose()
    check(1)
    await run(b, 10)
    await b.dispose()
    assert(!pipelines.size && !pipelineKeyToId.size, 'shared pipeline survived last owner')
    return {sharedPipeline:true, policy, passed:true}
  } finally { await a.dispose(); await b.dispose() }
}

// Hold a real readback across a second runtime's admission. A second Asyncify
// unwind on the same module can corrupt the first read's suspended C stack.
async function checkPeerReadback(pg, policy, isolated, config) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  const opts = {core:'wasm', device:'webgpu', webgpuSubmissionPolicy:policy}
  const create = () => isolated ? pg.createAsync(opts) : pg.create(opts)
  const a = await create(), b = await create()
  const x = new a.Tensor(Float32Array.of(1,2)), y = new b.Tensor(Float32Array.of(3,4))
  await x.realizeAsync()
  await y.realizeAsync()
  const model = await b.Model.fromCallableAsync(({y}) => ({out:y.mul(2)}), {inputs:{y}})
  const program = await model.exportProgramAsync()
  const weights = await model.exportWeightsAsync()
  let release, notify, timer
  const hold = new Promise(resolve => { release = resolve })
  const mapped = new Promise(resolve => { notify = resolve })
  const map = GPUBuffer.prototype.mapAsync
  const exercise = async () => {
    // A synchronous release can wake a peer before the queue's next promise
    // reaction. No C stack is suspended at that point.
    let wake
    const released = new Promise(resolve => { wake = resolve })
    const done = a._core.enqueueAsync(() => { wake() })
    await released
    b.collect()
    await done

    // User I/O holds a runtime lease, but must be able to await another
    // runtime's device call. Otherwise the shared queue waits on itself.
    const source = {size:16, async read() {
      assert((await y.toArrayAsync()).join() === '3,4', 'peer read during checkpoint I/O failed')
      throw new Error('injected checkpoint failure')
    }}
    let failure
    try { await a.Model.fromHFAsync(config, [source], {maxSeqLen:7}) }
    catch (e) { failure = e }
    assert(failure?.message === 'injected checkpoint failure', 'checkpoint error was lost')
    GPUBuffer.prototype.mapAsync = async function(...args) {
      GPUBuffer.prototype.mapAsync = map
      await map.apply(this, args)
      notify()
      await hold
    }
    const first = x.toArrayAsync()
    await mapped
    for (const fn of [() => b.clearCaches(), () => b.clearScheduleCache(), () => b.stats(),
                      () => b.collect(), () => model.lastError()]) {
      let error
      try { fn() } catch (e) { error = e }
      assert(isolated ? !error : /active async work|pending Runtime/.test(error?.message),
        'wrong peer admission for ' + fn + ': ' + error)
    }
    // A failed program import must wait its turn and leave the queue usable.
    let imported = false
    const load = b.Model.fromProgramAsync(Uint8Array.of(1,2,3)).catch(error => {
      imported = true
      return error
    })
    let entered = false
    const marker = b._core.enqueueAsync(() => { entered = true })
    const second = y.toArrayAsync()
    if (isolated) await second
    else await new Promise(resolve => setTimeout(resolve, 0))
    assert(imported === isolated, 'program import bypassed Asyncify admission')
    assert(entered === isolated, 'wrong Asyncify queue scope')
    const closed = b.dispose()
    release()
    assert((await first).join() === '1,2' && (await second).join() === '3,4', 'peer read changed')
    const error = await load
    assert(error.code === 'MODEL_LOAD_FAILED' && error.diagnostic.phase === 'model.import.program',
      'program import diagnostic was lost')
    await Promise.all([marker, closed])
    a.clearCaches()
    assert((await x.toArrayAsync()).join() === '1,2', 'peer disposal broke readback')
    const pending = a.Model.fromProgramAsync(program, weights).catch(error => error)
    const closing = a.dispose()
    const result = await pending
    await closing
    assert(/disposed/.test(result.message), 'closing program import published a Model')
    return {peerReadback:true, isolated, policy, passed:true}
  }
  try {
    return await Promise.race([exercise(), new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('peer readback did not settle')), 5000)
    })])
  } finally { clearTimeout(timer); GPUBuffer.prototype.mapAsync = map; release() }
}

async function checkSyncPeers(pg, policy, gpuFirst, warm, failureOnly = false) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  let gpu, cpu, stuck = false
  const owned = []
  const bounded = async promise => {
    let timer
    try {
      return await Promise.race([promise, new Promise((_, reject) => {
        timer = setTimeout(() => { stuck = true; reject(new Error('GPU read did not settle')) }, 3000)
      })])
    } finally { clearTimeout(timer) }
  }
  const createGPU = () => pg.create({core:'wasm', device:'webgpu', webgpuSubmissionPolicy:policy})
  const createCPU = () => pg.create({core:'wasm', device:'cpu'})
  const read = async () => {
    const x = new gpu.Tensor(new Float32Array([2,3])), a = x.mul(2).contiguous(), y = a.add(1)
    owned.push(x, a, y)
    assert((await bounded(y.toArrayAsync())).join(',') === '5,7', 'GPU read values changed')
    return y
  }
  try {
    if (gpuFirst || failureOnly) {
      gpu = createGPU()
      if (warm) await read()
      if (!failureOnly) cpu = createCPU()
    } else { cpu = createCPU(); gpu = createGPU() }
    if (cpu) {
      const x = new cpu.Tensor([3,4]), y = x.add(1)
      try { assert(y.toArray().join(',') === '4,5', 'CPU peer read changed') }
      finally { y.dispose(); x.dispose() }
    }
    const y = await read(), Module = gpu._core.Module
    const before = gpu.stats().coreStats.tensorRecords
    const ensure = Module.__polygradEnsureWebGPU
    let calls = 0, rejected = false
    Module.__polygradEnsureWebGPU = async () => { calls++; throw new Error('injected GPU initializer failure') }
    try { await bounded(y.toArrayAsync()) } catch (error) {
      if (stuck) throw error
      rejected = true
    } finally { Module.__polygradEnsureWebGPU = ensure }
    assert(rejected && calls > 0, 'readback initializer failure was not rejected')
    assert(gpu.stats().coreStats.tensorRecords === before, 'failed read retained owners')
    assert((await bounded(y.toArrayAsync())).join(',') === '5,7', 'read did not recover after failure')
    if (cpu) { await cpu.dispose(); cpu = null }
    await read()
    return {policy, gpuFirst, warm, failureOnly, passed:true}
  } finally {
    // An unfixed Asyncify rejection never resumes C. Close the test page rather
    // than waiting indefinitely for that runtime's deferred disposal.
    if (!stuck) {
      for (const t of owned) await t.dispose()
      if (cpu) await cpu.dispose()
      if (gpu) await gpu.dispose()
    }
  }
}

async function main() {
  const assert = require('node:assert/strict')
  const pg = require('..')
  for (const asyncMode of [false, true]) {
    for (const opts of [
      ...['bad', true, 1].map(webgpuSubmissionPolicy => ({device:'webgpu', webgpuSubmissionPolicy})),
      {device:'cpu', webgpuSubmissionPolicy:'separate-fresh'},
      {core:'native', device:'webgpu', webgpuSubmissionPolicy:'batched-reuse'},
    ]) await assert.rejects(async () => {
      const rt = await (asyncMode ? pg.createAsync(opts) : pg.create(opts))
      await rt.dispose()
    }, /webgpuSubmissionPolicy/)
  }
  console.log('WebGPU policy option validation: 10 passed')
  await checkNodePolicyEnvironment(pg)
  if (!process.argv.includes('--browser')) return
  const {parseDevices, launchOptionsFor} = require('./browser/run')
  if (!parseDevices().includes('webgpu')) {
    console.log('WebGPU policy browser checks skipped: WebGPU excluded by POLY_BROWSER_DEVICES')
    return
  }
  const fs = require('node:fs'), path = require('node:path'), http = require('node:http')
  const {chromium} = require('playwright')
  const server = http.createServer((req, res) => {
    if (req.url === '/sync.js' || req.url === '/async.js') {
      res.setHeader('Content-Type','text/javascript')
      fs.createReadStream(path.join(__dirname, '../dist', `polygrad.${req.url.slice(1)}`)).pipe(res)
    } else { res.setHeader('Content-Type','text/html'); res.end('<!doctype html>') }
  })
  await new Promise(resolve => server.listen(0,'127.0.0.1',resolve))
  let browser
  try {
    browser = await chromium.launch(launchOptionsFor({launcherName:'chromium', executablePath:process.env.POLY_BROWSER_PATH || ''}, 'webgpu').opts)
    const cases = []
    if (!process.argv.includes('--sync-peers'))
      for (const asyncMode of [false, true]) for (const policy of ['batched-reuse','separate-fresh']) {
        cases.push({fn:checkPolicy, asyncMode, args:[asyncMode, policy]})
        cases.push({fn:checkArithmetic, asyncMode, args:[asyncMode, policy]})
      }
    const config = JSON.stringify(require('../../test/fixtures/qwen35_image.json').config)
    for (const policy of ['batched-reuse','separate-fresh']) {
      cases.push({fn:checkSharedPipeline, asyncMode:false, args:[policy]})
      for (const isolated of [false, true])
        cases.push({fn:checkPeerReadback, asyncMode:isolated, args:[policy, isolated, config]})
      for (const [gpuFirst,warm] of [[false,false], [true,false], [true,true]])
        cases.push({fn:checkSyncPeers, asyncMode:false, args:[policy, gpuFirst, warm]})
      cases.push({fn:checkSyncPeers, asyncMode:false, args:[policy, true, false, true]})
    }
    let failures = 0
    for (const {fn, asyncMode, args} of cases) {
      const page = await browser.newPage()
      page.on('console', msg => { if (msg.type() === 'error') console.error(msg.text()) })
      try {
        await page.goto(`http://127.0.0.1:${server.address().port}`)
        await page.addScriptTag({url:`/${asyncMode ? 'async' : 'sync'}.js`})
        console.log(JSON.stringify(await page.evaluate(({source, args}) =>
          new Function(`return (${source})`)()(polygrad, ...args), {source:fn.toString(), args})))
      } catch (error) {
        failures++; console.error(fn.name, args, error)
      } finally { await page.close() }
    }
    if (failures) throw new Error(`${failures} WebGPU contract cases failed`)
  } finally { await browser?.close(); server.close() }
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1 })
module.exports = {checkPolicy, checkArithmetic}
