'use strict'

const assert = require('assert')
const fs = require('fs')
const path = require('path')
const { spawnSync } = require('child_process')

const pkgDir = path.resolve(__dirname, '..')
const node = process.execPath

function run(cmd, args, opts = {}) {
  const result = spawnSync(cmd, args, {
    cwd: opts.cwd || pkgDir,
    env: { ...process.env, ...(opts.env || {}) },
    encoding: 'utf8'
  })
  if (result.status !== 0) {
    throw new Error([
      `${cmd} ${args.join(' ')} failed with status ${result.status}`,
      result.stdout,
      result.stderr
    ].filter(Boolean).join('\n'))
  }
  return result.stdout.trim()
}

function assertIncludes(haystack, needle, label) {
  assert(haystack.includes(needle), `${label} missing ${needle}`)
}

function assertExcludes(haystack, needle, label) {
  assert(!haystack.includes(needle), `${label} unexpectedly contains ${needle}`)
}

function nodeEval(code, extraArgs = [], env = {}) {
  return run(node, [...extraArgs, '-e', code], { env: { POLY_CORE: 'wasm', ...env } })
}

function nodeModuleEval(code, extraArgs = [], env = {}) {
  return run(node, [...extraArgs, '--input-type=module', '-e', code], { env: { POLY_CORE: 'wasm', ...env } })
}

function testNativeBuildJobs() {
  const { buildJobs } = require('../scripts/install-native')
  const GiB = 1024 ** 3
  assert.strictEqual(buildJobs({}, 32, 16 * GiB), 8)
  assert.strictEqual(buildJobs({}, 2, 16 * GiB), 2)
  assert.strictEqual(buildJobs({}, 16, 1.25 * GiB), 2)
  assert.strictEqual(buildJobs({}, 16, 0), 1)
  assert.strictEqual(buildJobs({ MAKEFLAGS: 'w' }, 4, 8 * GiB), 4)
  for (const env of [{ JOBS: '1' }, { npm_config_jobs: '3' }, { npm_package_config_node_gyp_jobs: '2' },
    { MAKEFLAGS: '-j1' }, { MAKEFLAGS: 'w --jobs=3' }, { MAKEFLAGS: 'w --jobserver-auth=3,4' }]) {
    assert.strictEqual(buildJobs(env, 16, 8 * GiB), undefined)
  }
}

function testInstalledSourceSync() {
  const root = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'polygrad-sync-'))
  try {
    const installed = path.join(root, 'node_modules/polygrad')
    const script = path.join(installed, 'scripts/sync-csrc.js')
    const header = path.join(installed, 'csrc/src/core.h')
    const sibling = path.join(root, 'node_modules/src')
    for (const dir of [path.dirname(script), path.dirname(header), sibling]) {
      fs.mkdirSync(dir, { recursive: true })
    }
    fs.copyFileSync(path.join(pkgDir, 'scripts/sync-csrc.js'), script)
    fs.writeFileSync(header, 'packaged')
    fs.writeFileSync(path.join(sibling, 'core.h'), 'unrelated')
    run(node, [script], { cwd: installed })
    assert.strictEqual(fs.readFileSync(header, 'utf8'), 'packaged')
  } finally { fs.rmSync(root, { recursive: true, force: true }) }
}

function testPrebuildSelection() {
  const { installMode } = require('../scripts/install-native')
  const host = { platform: 'linux', arch: 'x64', versions: { napi: '8' } }
  const runtime = (version) => ({...host, report: {getReport: () => ({header: {glibcVersionRuntime: version}})}})
  const linux = runtime('2.28')
  for (const env of [{}, {npm_config_build_from_source:'false'}, {npm_config_build_from_source:'0'},
    {npm_config_arch:'x64', npm_config_libc:'glibc', npm_config_os:'linux'}]) {
    assert.strictEqual(installMode(env, linux), 'prebuilt')
  }
  for (const env of [{npm_config_build_from_source:'true'}, {npm_config_runtime:'electron'}]) {
    assert.strictEqual(installMode(env, linux), 'source')
  }
  for (const env of [{POLYGRAD_SKIP_NATIVE:'1', npm_config_build_from_source:'true'}, {npm_config_target_arch:'arm64'},
    {npm_config_arch:'arm64'}, {npm_config_cpu:'arm64'}, {npm_config_platform:'darwin'},
    {npm_config_os:'win32'}, {npm_config_libc:'musl'}, {npm_config_target_libc:'musl'}]) {
    assert.strictEqual(installMode(env, linux), 'wasm', JSON.stringify(env))
  }
  for (const other of [host, {...linux, platform:'darwin'}, {...linux, arch:'arm64'},
    {...linux, versions:{napi:'7'}}, {...host, report:{getReport() { throw Error('unavailable') }}},
    runtime(undefined), runtime('2.9'), runtime('2.27'), runtime('2.28oops')]) {
    assert.strictEqual(installMode({}, other), 'source')
  }
}

function testPrebuildProbe() {
  const { installPrebuild } = require('../scripts/install-native')
  const name = 'polygrad_napi.node'
  const root = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'polygrad-probe-'))
  const src = path.join(root, 'prebuilds/linux-x64', name)
  const dest = path.join(root, 'build/Release')
  try {
    assert.strictEqual(installPrebuild(root), false)
    fs.mkdirSync(path.dirname(src), { recursive: true })
    fs.symlinkSync(path.join(pkgDir, 'src'), path.join(root, 'src'), 'dir')
    fs.writeFileSync(src, 'incomplete')
    assert.strictEqual(installPrebuild(root), false)
    assert.deepStrictEqual(fs.readdirSync(dest), [])
    fs.copyFileSync(path.join(pkgDir, 'build/Release', name), src)
    assert.strictEqual(installPrebuild(root), true)
    assert.deepStrictEqual(fs.readdirSync(dest), [name])
    assert.deepStrictEqual(fs.readFileSync(path.join(dest, name)), fs.readFileSync(src))
  } finally { fs.rmSync(root, { recursive: true, force: true }) }
}

function testCompilerlessNode() {
  if (process.platform !== 'linux') return
  const env = {...process.env, POLY_CACHE:'0', POLY_DEV:'auto', POLY_CORE:'auto', PATH:''}
  delete env.CC
  const result = spawnSync(node, ['-e', `
    const pg = require('polygrad'), assert = require('node:assert/strict')
    async function check() {
      for (const rt of [pg.create(), await pg.createAsync({device:'cpu'})]) {
        assert.equal(rt.core, 'wasm')
        assert.deepEqual(Array.from(new rt.Tensor([1,2,3]).mul(2).add(1).toArray()), [3,5,7])
        await rt.dispose()
      }
      for (const opts of [{core:'native'}, {device:'interp'}]) {
        const rt = pg.create(opts)
        assert.equal(rt.core, 'native')
        await rt.dispose()
      }
      // Changing CC invalidates a prior search, even if PATH is unchanged.
      process.env.CC = process.execPath
      const selected = pg.create()
      assert.equal(selected.core, 'native')
      await selected.dispose()
      process.env.CC = '/nonexistent/cc'
      const fallback = pg.create()
      assert.equal(fallback.core, 'wasm')
      await fallback.dispose()
    }
    check().catch(err => {console.error(err); process.exitCode = 1})
  `], {env, cwd:pkgDir, encoding:'utf8'})
  assert.strictEqual(result.status, 0, result.stderr)
}

function testTrainingExports() {
  const check = `
    if (TRAINING.key !== 'TRAINING') throw Error('missing flag')
    process.env.POLY_CORE = 'wasm'
    if (TRAINING.value || !Context({TRAINING: 1}, () => TRAINING.value)) throw Error('sync mode')
    TRAINING.value = 1
    if (!pg.Tensor.training) throw Error('default mode')
    pg.disposeDefault()
    if (TRAINING.value) throw Error('stale default mode')
    pg.disposeDefault()
  `
  // A default runtime created at import would reject this core.
  nodeEval(`
    const pg = require('polygrad')
    const { TRAINING, Context } = pg
    ${check}
  `, [], {POLY_CORE: 'invalid'})
  nodeModuleEval(`
    import pg, { TRAINING, Context } from 'polygrad/async'
    ${check}
  `, [], {POLY_CORE: 'invalid'})
  for (const flags of [[], ['--conditions=browser']]) {
    nodeModuleEval(`
      import { TRAINING, Context, ContextAsync, Tensor, disposeDefault } from 'polygrad'
      if (!Context({TRAINING: 1}, () => Tensor.training)) throw Error('sync mode')
      if (!await ContextAsync({TRAINING: true}, async () => {
        await Promise.resolve()
        return TRAINING.value && Tensor.training
      })) throw Error('async mode')
      if (TRAINING.value !== false) throw Error('training mode leaked')
      disposeDefault()
    `, flags)
  }
}

function testNodeCjsRoot() {
  const out = nodeEval(`
    const pg = require('polygrad')
    if (typeof pg.Model !== 'function' || 'Instance' in pg) throw new Error('incorrect Model export')
    const rt = pg.create({core:'wasm'})
    if (rt && typeof rt.then === 'function') throw new Error('create returned Promise')
    if (pg.optim !== pg.nn.optim || rt.optim !== rt.nn.optim) throw new Error('optimizer namespace')
    if (pg.linalg.det(new rt.Tensor([[2, 0], [0, 3]])).item() !== 6) throw new Error('linalg export')
    if (pg.Model.fromDefinition || typeof pg.models.Graph !== 'function') throw new Error('incorrect factory namespace')
    if (!(rt.models.Transformer.prototype instanceof rt.Model)) throw new Error('missing Transformer subclass')
    if ('appendTokens' in rt.Model.prototype) throw new Error('generic Model exposes generation')
    const model = rt.models.Sequential({input:{name:'x',shape:[1],dtype:'float32'},layers:[{name:'copy',type:'identity'}],output:'prediction'})
    if (model.forward({x:new Float32Array([7])}).prediction[0] !== 7) throw new Error('packaged Sequential failed')
    model.dispose()
    const y = new pg.Tensor([1,2,3]).mul(2)
    console.log(Array.from(y.toArray()).join(','))
    pg.disposeDefault(); rt.dispose()
  `)
  assert.strictEqual(out, '2,4,6')
}

function testNodeEsmRoot() {
  const out = nodeModuleEval(`
    import { Tensor, Model, create, disposeDefault, linalg, nn, optim, function as capture } from 'polygrad'
    for (const name of ['fromCallable', 'fromCallableAsync', 'fromTensors', 'load']) {
      if (typeof Model[name] !== 'function') throw new Error('missing Model.' + name + ' export')
    }
    const rt = create({core:'wasm'})
    if (rt && typeof rt.then === 'function') throw new Error('create returned Promise')
    if (optim !== nn.optim || linalg.norm(new Tensor([3,4])).item() !== 5) throw new Error('functional exports')
    const y = capture(x => x.mul(3))(new Tensor([1,2,3]))
    console.log(Array.from(y.toArray()).join(','))
    disposeDefault(); rt.dispose()
  `)
  assert.strictEqual(out, '3,6,9')
}

function testBrowserConditionSync() {
  const out = nodeModuleEval(`
    import { Tensor, Model, create, disposeDefault, linalg, nn, optim, function as capture } from 'polygrad'
    if (typeof Model.fromTensors !== 'function') throw new Error('missing browser Model export')
    const rt = create({core:'wasm'})
    if (rt && typeof rt.then === 'function') throw new Error('create returned Promise')
    if (optim !== nn.optim || linalg.norm(new Tensor([3,4])).item() !== 5) throw new Error('functional exports')
    const y = capture(x => x.mul(4))(new Tensor([1,2,3]))
    console.log(Array.from(y.toArray()).join(','))
    disposeDefault(); rt.dispose()
  `, ['--conditions=browser'])
  assert.strictEqual(out, '4,8,12')
}

function testBrowserSubpathSync() {
  const out = nodeModuleEval(`
    import { Tensor, create, disposeDefault } from 'polygrad/browser'
    const rt = create({core:'wasm'})
    if (rt && typeof rt.then === 'function') throw new Error('create returned Promise')
    const y = new Tensor([1,2,3]).mul(5)
    console.log(Array.from(y.toArray()).join(','))
    disposeDefault(); rt.dispose()
  `, ['--conditions=browser'])
  assert.strictEqual(out, '5,10,15')
}

function testBrowserConditionAsync() {
  const out = nodeModuleEval(`
    import { create, createAsync } from 'polygrad/async'
    let threw = false
    try { create({core:'wasm'}) } catch (e) { threw = e && e.name === 'PolyWasmSyncUnsupported' }
    if (!threw) throw new Error('async browser create() did not throw PolyWasmSyncUnsupported')
    const rt = await createAsync({core:'wasm'})
    const model = await rt.models.GraphAsync({inputs:{x:{shape:[1],dtype:'float32'}},nodes:[],outputs:{prediction:'x'}})
    if (model.forward({x:new Float32Array([7])}).prediction[0] !== 7) throw new Error('packaged Graph failed')
    model.dispose()
    const y = new rt.Tensor([1,2,3]).mul(6)
    console.log(Array.from(y.toArray()).join(','))
    rt.dispose()
  `, ['--conditions=browser'])
  assert.strictEqual(out, '6,12,18')
}

function testBrowserAsyncSubpath() {
  const out = nodeModuleEval(`
    import { create } from 'polygrad/browser'
    import { createAsync } from 'polygrad/browser/async'
    import assert from 'node:assert/strict'
    const rt = await createAsync({core:'wasm'})
    const peer = create({core:'wasm'})
    const scalar = new peer.Tensor([10]), x = new rt.Tensor([1])
    const f = rt.jit(v => v.add(scalar.item()))
    try {
      assert.equal(f(x).item(), 11)
      assert.throws(() => f(x), /baked in/)
      assert.equal(scalar.item(), 10)
    } finally { f.dispose(); peer.dispose() }
    const y = new rt.Tensor([1,2,3]).mul(7)
    console.log(Array.from(y.toArray()).join(','))
    rt.dispose()
  `, ['--conditions=browser'])
  assert.strictEqual(out, '7,14,21')
}

function testBrowserCjsExports() {
  for (const [spec, isAsync] of [
    ['polygrad', false],
    ['polygrad/browser', false],
    ['polygrad/async', true],
    ['polygrad/browser/async', true]
  ]) {
    const code = isAsync
      ? `(async () => {
          const pg = require(${JSON.stringify(spec)})
          let threw = false
          try { pg.create({core:'wasm'}) } catch (e) { threw = e && e.name === 'PolyWasmSyncUnsupported' }
          if (!threw) throw new Error('async browser require create() did not throw PolyWasmSyncUnsupported')
          const rt = await pg.createAsync({core:'wasm'})
          const y = new rt.Tensor([1,2,3]).mul(8)
          console.log(Array.from(y.toArray()).join(','))
          rt.dispose()
        })().catch(e => { console.error(e); process.exitCode = 1 })`
      : `const pg = require(${JSON.stringify(spec)})
        const rt = pg.create({core:'wasm'})
        if (rt && typeof rt.then === 'function') throw new Error('sync browser require create() returned Promise')
        const y = new rt.Tensor([1,2,3]).mul(8)
        console.log(Array.from(y.toArray()).join(','))
        pg.disposeDefault(); rt.dispose()`
    const out = nodeEval(code, ['--conditions=browser'])
    assert.strictEqual(out, '8,16,24', `${spec} browser CJS export`)
  }
}

function testEsbuildBundleSelection() {
  const esbuild = path.join(pkgDir, 'node_modules', '.bin', process.platform === 'win32' ? 'esbuild.cmd' : 'esbuild')
  if (!fs.existsSync(esbuild)) throw new Error('esbuild binary missing; run npm install in js/')
  const tmpRoot = path.join(pkgDir, 'temp')
  fs.mkdirSync(tmpRoot, { recursive: true })
  const tmp = fs.mkdtempSync(path.join(tmpRoot, 'package-exports-'))
  try {
    const cases = [
      ['polygrad', false],
      ['polygrad/browser', false],
      ['polygrad/async', true],
      ['polygrad/browser/async', true]
    ]
    for (const [spec, isAsync] of cases) {
      for (const mode of ['import', 'require']) {
        const slug = `${mode}-${spec.replace(/\//g, '_')}`
        const ext = mode === 'import' ? 'mjs' : 'cjs'
        const entry = path.join(tmp, `${slug}.${ext}`)
        const bundle = path.join(tmp, `${slug}.bundle.js`)
        const source = mode === 'import'
          ? (isAsync
            ? `import { createAsync } from '${spec}'; const pg = await createAsync({core:'wasm'}); console.log(new pg.Tensor([1,2,3]).mul(2).toArray()[0]); pg.dispose();\n`
            : `import { Tensor } from '${spec}'; console.log(new Tensor([1,2,3]).mul(2).toArray()[0]);\n`)
          : (isAsync
            ? `const { createAsync } = require('${spec}'); createAsync({core:'wasm'}).then(pg => { console.log(new pg.Tensor([1,2,3]).mul(2).toArray()[0]); pg.dispose(); });\n`
            : `const { Tensor } = require('${spec}'); console.log(new Tensor([1,2,3]).mul(2).toArray()[0]);\n`)
        fs.writeFileSync(entry, source)
        const format = mode === 'import' ? '--format=esm' : '--format=iife'
        run(esbuild, [entry, '--bundle', '--platform=browser', format, `--outfile=${bundle}`])
        const text = fs.readFileSync(bundle, 'utf8')
        const expectedCore = isAsync ? 'core.async.js' : 'core.sync.js'
        const forbiddenCore = isAsync ? 'core.sync.js' : 'core.async.js'
        const expectedMarker = isAsync ? 'async-only' : 'sync-only'
        assertIncludes(text, expectedCore, `${mode} ${spec}`)
        assertIncludes(text, expectedMarker, `${mode} ${spec}`)
        assertExcludes(text, forbiddenCore, `${mode} ${spec}`)
      }
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
}

function testEnvironmentPrecedence() {
  for (const core of ['native', 'wasm']) {
    for (const [env, device, expected] of [
      [{DEV: 'iNtErP'}, undefined, 'interp'],
      [{DEV: 'INTERP', POLY_DEV: 'CPU'}, undefined, 'cpu'],
      [{DEV: 'CPU', POLY_DEV: 'INTERP'}, undefined, 'interp'],
      [{POLY_DEV: 'CPU;CUDA'}, 'cpu', 'cpu'],
      [{POLY_DEV: 'INTERP'}, 'cpu', 'cpu'],
    ]) {
      const out = nodeEval(`
        const rt = require('polygrad').create(${JSON.stringify({core, device})});
        console.log(rt.device); rt.dispose();
      `, [], {DEV: '', POLY_DEV: '', DEBUG: '0', POLY_DEBUG: '0', ...env})
      // Public selection keeps the CPU alias; execution remains C/Wasm.
      assert.strictEqual(out, expected)
    }
    for (const target of ['CUDA:0', 'CUDA:1', 'CPU;CUDA', 'CPU:CUDA', 'CPU:X86:arch', 'NV+CUDA']) {
      const out = nodeEval(`
        const assert = require('assert');
        assert.throws(() => require('polygrad').create({core:${JSON.stringify(core)}}), /Unsupported.*target/);
        console.log('rejected');
      `, [], {DEV: '', POLY_DEV: target, DEBUG: '0', POLY_DEBUG: '0'})
      assert.strictEqual(out, 'rejected')
    }
  }
}

function testEnvironmentCompilerControls() {
  const overridden = nodeEval(`
    const rt = require('polygrad').create({core:'wasm',env:{BEAM_COMPARE:'0'}});
    console.log(rt.beamCompare); rt.dispose();
  `, [], {BEAM_COMPARE:'invalid', POLY_DEBUG:'0'})
  assert.strictEqual(overridden, '0')
  for (const core of ['native', 'wasm']) {
    const rejected = nodeEval(`
      const assert = require('assert');
      assert.throws(() => require('polygrad').create({core:${JSON.stringify(core)}}), /BEAM must be a decimal int32/);
      console.log('rejected');
    `, [], {BEAM:'0x10', POLY_DEBUG:'0'})
    assert.strictEqual(rejected, 'rejected')
    for (const async of [false, true]) {
      const create = async ? 'await pg.createAsync' : 'pg.create'
      const out = nodeEval(`
      (async () => {
      const pg = require('polygrad');
      const rt = ${create}({core:${JSON.stringify(core)}, device:'interp'});
      console.log(rt.beam, rt.noopt);
      rt.beam = 0; rt.noopt = 0;
      const other = ${create}({core:${JSON.stringify(core)}, device:'interp'});
      console.log(rt.beam, other.beam, rt.noopt, other.noopt);
      await other.dispose(); await rt.dispose();
      })().catch(e => {console.error(e); process.exitCode = 1});
    `, [], {BEAM:'2', NOOPT:'1', POLY_DEBUG:'0'})
      // Async Wasm creates independent modules; native and sync Wasm share policy.
      assert.strictEqual(out, core === 'wasm' && async ? '2 1\n0 2 0 1' : '2 1\n0 0 0 0')
    }
  }
}

function testModelFileIO() {
  for (const core of ['native', 'wasm']) {
    const out = nodeEval(`
      (async () => {
        const fs = require('node:fs'), path = require('node:path'), os = require('node:os')
        const pg = require('polygrad')
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'polygrad-model-files-'))
        const file = path.join(dir, 'linear.pgb')
        const rt = pg.create({core: ${JSON.stringify(core)}, device:'interp'})
        let model, restored, asyncRuntime
        try {
          model = new rt.Model(({x}) => ({prediction:x.mul(2)}), {inputs:{x:rt.Tensor.empty([1])}})
          const bytes = model.save(file, {includeOptimizer:false})
          if (!(bytes instanceof Uint8Array) || !fs.readFileSync(file).equals(Buffer.from(bytes))) throw new Error('save did not write bundle')
          restored = rt.Model.load(file)
          if (restored.forward({x:[3]}).prediction[0] !== 6) throw new Error('path load failed')
          restored.dispose(); restored = null
          await model.saveAsync(file, {includeOptimizer:false})
          asyncRuntime = await pg.createAsync({core:${JSON.stringify(core)}, device:'interp'})
          restored = asyncRuntime.Model.load(file)
          if (restored.forward({x:[4]}).prediction[0] !== 8) throw new Error('async runtime lacks file adapter')
          let rejected = false
          try { model.save(path.join(dir,'absent','model.pgb')) } catch (e) { rejected = e.code === 'ENOENT' }
          if (!rejected || model.forward({x:[5]}).prediction[0] !== 10) throw new Error('file failure destroyed Model')
          console.log('model files pass')
        } finally {
          if (restored) await restored.dispose()
          if (model) await model.dispose()
          if (asyncRuntime) await asyncRuntime.dispose()
          await rt.dispose()
          fs.rmSync(dir, {recursive:true, force:true})
        }
      })().catch(e => { console.error(e); process.exitCode=1 })
    `)
    assert.strictEqual(out, 'model files pass')
  }
}

function main() {
  const tests = [
    ['native install parallelism', testNativeBuildJobs],
    ['source build preserves packaged sources beside a src dependency', testInstalledSourceSync],
    ['Linux prebuild selection', testPrebuildSelection],
    ['verify addon before installation', testPrebuildProbe],
    ['automatic CPU without compiler', testCompilerlessNode],
    ['Model filesystem roundtrip', testModelFileIO],
    ['environment precedence', testEnvironmentPrecedence],
    ['environment compiler controls', testEnvironmentCompilerControls],
    ['training imports and default runtime', testTrainingExports],
    ['node cjs root', testNodeCjsRoot],
    ['node esm root', testNodeEsmRoot],
    ['browser condition sync root', testBrowserConditionSync],
    ['browser condition sync subpath', testBrowserSubpathSync],
    ['browser condition async root', testBrowserConditionAsync],
    ['browser async subpath', testBrowserAsyncSubpath],
    ['browser cjs exports', testBrowserCjsExports],
    ['esbuild bundle selection', testEsbuildBundleSelection]
  ]
  let failed = 0
  console.log('== Package exports ==')
  for (const [name, fn] of tests) {
    try {
      fn()
      console.log(`  [PASS] ${name}`)
    } catch (e) {
      failed++
      console.log(`  [FAIL] ${name}: ${e.message}`)
    }
  }
  if (failed) process.exit(1)
}

main()
