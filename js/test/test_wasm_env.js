'use strict'

// Each synchronous scenario starts in a fresh process/page: its Wasm module
// snapshots the environment once. Native runtimes still use process.env.
async function checkEnvironment(pg, asyncMode, device, scenario) {
  const assert = (ok, message) => { if (!ok) throw new Error(message) }
  const create = options => asyncMode ? pg.createAsync(options) : pg.create(options)
  const options = { core: 'wasm', device }
  if (scenario === 'debug4' || scenario === 'debug6' || scenario === 'linearize') {
    const level = scenario === 'linearize' ? '0' : scenario.slice(-1)
    const env = scenario === 'linearize' ? {POLY_DEBUG:'0', DEBUG_LINEARIZE:'1'} : {POLY_DEBUG:level}
    const rt = await create({...options, env})
    let x, y
    try {
      x = new rt.Tensor([1, 2], {dtype:'float32'})
      y = x.add(1)
      assert(JSON.stringify(Array.from(await y.toArrayAsync())) === '[2,3]', 'debug mode changed values')
      return {scenario, asyncMode, device, level}
    } finally { await y?.dispose(); await x?.dispose(); await rt.dispose() }
  }
  if (scenario === 'invalid-context') {
    let runtime, error
    try { runtime = await create({...options, env:{POLY_LOGICAL:'bad'}}) }
    catch (e) { error = e }
    finally { if (runtime) await runtime.dispose() }
    assert(error && error.code === 'INVALID_CONFIGURATION' && /POLY_LOGICAL/.test(error.message),
      'invalid startup environment lost its diagnostic: ' + error)
    assert(error.diagnostic.operation === 'poly_ctx_new' && error.diagnostic.outcome === 1,
      'startup diagnostic must identify the unpublished context')
    if (asyncMode) {
      const retry = await create({...options, env:{POLY_LOGICAL:'2'}})
      try { assert(retry._core.ctx !== 0, 'valid environment retry has no context') }
      finally { await retry.dispose() }
    }
    return {scenario, asyncMode, device, rejected:true}
  }
  if (scenario !== 'default' && scenario !== 'inherit') options.env = {
    REDUCEOP_SPLIT_THRESHOLD: '1024', BEAM_COMPARE: '0',
    ...(scenario === 'env' ? { POLY_GATHER_COLLAPSE: '0' } : {}),
    ...(scenario === 'disabled' ? { SPLIT_REDUCEOP: '0' } : {}),
    ...(scenario === 'budget' ? { REDUCEOP_SPLIT_SIZE: '0' } : {}),
    ...(scenario === 'invalid' ? { REDUCEOP_SPLIT_THRESHOLD: '1e3' } : {}),
    ...(scenario === 'overflow' ? { REDUCEOP_SPLIT_THRESHOLD: '2147483648' } : {})
  }
  const rt = await create(options)
  const Module = rt._core.Module
  assert(!Object.hasOwn(Module, '__polygradStartupEnv'), 'module retains inherited environment snapshot')
  assert(!Object.hasOwn(Module, 'polygradEnv'), 'module retains startup environment argument')
  assert(JSON.stringify(Module.__polygradExplicitEnv) === JSON.stringify(options.env || {}),
    'conflict bookkeeping must contain only explicit environment keys')
  async function count(runtime) {
    const x = new runtime.Tensor(Float32Array.from({ length: 8192 }, (_, i) => i % 7))
    await x.realizeAsync()
    const before = runtime.stats().coreStats.kernelCount, y = x.sum()
    try {
      const value = await y.toArrayAsync()
      assert(value[0] === 24571, 'sum value changed')
      return runtime.stats().coreStats.kernelCount - before
    } finally { await y.dispose(); await x.dispose() }
  }
  try {
    const kernels = await count(rt), split = scenario === 'env' || scenario === 'inherit'
    assert(kernels === (split ? 2 : 1), `${scenario}: expected ${split ? 2 : 1} kernels, got ${kernels}`)
    if (scenario !== 'default') assert(rt.beamCompare === 0, 'BEAM_COMPARE environment ignored')
    if (!asyncMode && (scenario === 'default' || scenario === 'inherit')) {
      let error
      try {
        const other = await create({ ...options, env: { REDUCEOP_SPLIT_THRESHOLD: scenario === 'inherit' ? '1024' : '32768' } })
        await other.dispose()
      } catch (e) { error = e }
      assert(error && /environment.*initialized/i.test(error.message), 'late explicit key was not rejected')
    }
    if (scenario === 'env') {
      const x = await new rt.Tensor(Float32Array.from({ length: 8192 }, (_, i) => i)).realizeAsync()
      const idx = await new rt.Tensor(new Int32Array([5, 0, 5])).realizeAsync()
      const before = rt.stats().coreStats.kernelCount
      const y = x.gather(0, idx)
      try {
        assert(Array.from(await y.toArrayAsync()).join() === '5,0,5', 'split gather values changed')
        assert(rt.stats().coreStats.kernelCount - before === 2, 'gather collapse opt-out ignored')
      } finally { await y.dispose(); await idx.dispose(); await x.dispose() }
      const same = await create(options)
      try { assert(await count(same) === 2, 'matching environment rejected or changed') }
      finally { await same.dispose() }
      let other, error
      try { other = await create({ ...options, env: { REDUCEOP_SPLIT_THRESHOLD: '32768' } }) }
      catch (e) { error = e }
      try {
        if (asyncMode) {
          assert(!error && other, 'async modules were not isolated')
          assert(await count(other) === 1 && await count(rt) === 2, 'async environment leaked')
        } else assert(error && /environment.*initialized/i.test(error.message), 'sync environment conflict ignored')
      } finally { if (other) await other.dispose() }
    }
    return { scenario, asyncMode, device, kernels }
  } finally { await rt.dispose() }
}

async function main() {
  const assert = require('node:assert/strict'), path = require('node:path')
  if (process.argv[2] === '--child') {
    const pg = require('..'), asyncMode = process.argv[3] === 'async', scenario = process.argv[4]
    for (const env of [[], null, false, { A: 1 }, { 'A=B': 'x' }, { '': 'x' }, { A: 'x\0y' }]) {
      await assert.rejects(async () => {
        const rt = await (asyncMode ? pg.createAsync({core:'wasm', env}) : pg.create({core:'wasm', env}))
        await rt.dispose()
      }, /env/)
    }
    assert.throws(() => pg.create({core:'native',env:{A:'1'}}), /env/)
    console.log(JSON.stringify(await checkEnvironment(pg, asyncMode, 'cpu', scenario)))
    return
  }
  if (process.argv[2] !== '--browser') {
    const { spawnSync } = require('node:child_process')
    for (const mode of ['sync', 'async']) for (const scenario of ['default','env','inherit','disabled','budget','invalid','overflow','invalid-context','linearize']) {
      const env = { ...process.env }
      env.POLY_TEST_ENV_SECRET = 'environment-retention-regression-sentinel'
      for (const k of ['SPLIT_REDUCEOP','POLY_GATHER_COLLAPSE','REDUCEOP_SPLIT_THRESHOLD','REDUCEOP_SPLIT_SIZE','BEAM','NOOPT','BEAM_COMPARE']) delete env[k]
      if (scenario === 'inherit') Object.assign(env,{REDUCEOP_SPLIT_THRESHOLD:'1024',BEAM_COMPARE:'0'})
      if (scenario === 'env') Object.assign(env,{REDUCEOP_SPLIT_THRESHOLD:'32768',BEAM_COMPARE:'1'})
      const result=spawnSync(process.execPath,[__filename,'--child',mode,scenario],{env,encoding:'utf8'})
      process.stdout.write(result.stdout);process.stderr.write(result.stderr)
      assert.equal(result.status,0,`${mode}/${scenario} failed`)
      if (scenario === 'invalid' || scenario === 'overflow')
        assert.match(result.stderr, /REDUCEOP_SPLIT_THRESHOLD requires a decimal integer.*using default 32768/)
    }
    return
  }
  const fs=require('node:fs'),http=require('node:http'),{chromium}=require('playwright')
  const {launchOptionsFor}=require('./browser/run')
  const server=http.createServer((req,res)=>{
    if(req.url==='/sync.js'||req.url==='/async.js') {
      res.setHeader('Content-Type','text/javascript')
      fs.createReadStream(path.join(__dirname,'../dist',`polygrad.${req.url.slice(1)}`)).pipe(res)
    } else { res.setHeader('Content-Type','text/html');res.end(`<!doctype html><script src="/${req.url.includes('sync-only')?'sync':'async'}.js"></script>`) }
  })
  await new Promise(r=>server.listen(0,'127.0.0.1',r));let browser
  try {
    browser=await chromium.launch(launchOptionsFor({launcherName:'chromium',executablePath:process.env.POLY_BROWSER_PATH||''},'webgpu').opts)
    for(const [asyncMode,device] of [[false,'cpu'],[true,'cpu'],[true,'webgpu']])for(const scenario of ['default','env','disabled','budget','invalid','overflow','invalid-context','debug4','debug6','linearize']) {
      const page=await browser.newPage()
      const messages=[], consoleEvents=[], pageErrors=[]
      page.on('console', message => { messages.push(message.text()); consoleEvents.push({type:message.type(), text:message.text()}) })
      page.on('pageerror', error => pageErrors.push(error.message))
      try {
        await page.goto(`http://127.0.0.1:${server.address().port}/${asyncMode?'async':'sync-only'}`)
        const result=await page.evaluate(({source,asyncMode,device,scenario})=>new Function(`return (${source})`)()(polygrad,asyncMode,device,scenario),{source:checkEnvironment.toString(),asyncMode,device,scenario})
        console.log(JSON.stringify(result))
        if (scenario === 'invalid' || scenario === 'overflow')
          assert.match(messages.join('\n'), /REDUCEOP_SPLIT_THRESHOLD requires a decimal integer.*using default 32768/)
        if (scenario.startsWith('debug')) {
          const text = messages.join('\n')
          const graphs = [...text.matchAll(/^=== GRAPH (.*?) ===$/gm)].map(match => match[1])
          assert.deepEqual(pageErrors, [], 'diagnostic output must not throw a browser exception')
          assert(!/\[polygrad:codegen_(?:stage|node)\]|\[lin\]/.test(text), 'normal DEBUG emitted detailed tracing')
          if (scenario === 'debug6') {
            assert(graphs.length > 0, 'DEBUG=6 did not enable input graphs')
            assert(graphs.every(tag => tag === 'input'), 'DEBUG=6 emitted rewrite-pass graphs')
          } else assert.equal(graphs.length, 0)
          if (device === 'webgpu') {
            const kernels = consoleEvents.filter(event => event.text.startsWith('=== WEBGPU KERNEL '))
            assert(kernels.length > 0, 'missing actual WGSL dump')
            assert(kernels.every(event => event.type === 'error'), 'C stderr changed console channel')
          }
          console.log(JSON.stringify({scenario,asyncMode,device,consoleTypes:[...new Set(consoleEvents.map(event=>event.type))],graphs:graphs.length,pageErrors:pageErrors.length}))
        }
        if (scenario === 'linearize') {
          const text = messages.join('\n')
          assert.match(text, /^\s*0 Ops\./m, 'missing finalized linear order')
          assert(!/\[lin\]|\[polygrad:cpu_lower\]|=== GRAPH|=== .*KERNEL/.test(text), 'linearize enabled unrelated dumps')
          assert.deepEqual(pageErrors, [], 'linearizer diagnostics threw a browser exception')
        }
      } finally { await page.close() }
    }
  } finally { await browser?.close();server.close() }
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
module.exports={checkEnvironment}
