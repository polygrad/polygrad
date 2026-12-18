'use strict'

const assert = require('assert')
const polygrad = require('..')
const { checkLogicalRuntimeOption, runTensorTests } = require('./test_tensor')
const { runModelRuntimeTests } = require('./test_model_runtime')
const { runJitTests } = require('./test_jit')
const { runOptimTests } = require('./test_optim')
const { runModelTests } = require('./test_model')
const { runSyncContractTests } = require('./test_sync_contract')
const { runLifecycleTests } = require('./test_lifecycle')

async function expectNativeDeviceReject(device) {
  let threw = false
  try {
    const pg = await polygrad.create({ core: 'native', device })
    await pg.dispose()
  } catch (e) {
    threw = String(e.message || e).includes('unsupported native device') ||
      String(e.message || e).includes('unknown native device')
  }
  assert(threw, `expected native device '${device}' to be rejected`)
}

async function runNativeDeviceSelectionSmoke() {
  const pg = await polygrad.create({ core: 'native', device: 'interp' })
  try {
    assert.strictEqual(pg.core, 'native')
    assert.strictEqual(pg.device, 'interp')
    assert(pg.canRun({ op: 'add', dtype: 'float32', shape: [4] }))
    const y = await new pg.Tensor([1, 2, 3]).add(1).realize()
    assert.deepStrictEqual(Array.from(await y.toArray()), [2, 3, 4])
  } finally {
    await pg.dispose()
  }
  await expectNativeDeviceReject('bogus')
  await expectNativeDeviceReject('webgpu')
}

async function runNativeCrossContextEinsumReject() {
  const pgA = await polygrad.create({ core: 'native', device: 'cpu' })
  const pgB = await polygrad.create({ core: 'native', device: 'cpu' })
  try {
    const a = new pgA.Tensor([1, 2, 3])
    const b = new pgB.Tensor([4, 5, 6])
    assert.throws(
      () => pgA.Tensor.einsum('i,i->', a, b),
      /same Polygrad context/
    )
  } finally {
    await pgA.dispose()
    await pgB.dispose()
  }
}

async function runNativeTensorUOpContextOwnership() {
  const pgA = await polygrad.create({ core: 'native', device: 'cpu' })
  const pgB = await polygrad.create({ core: 'native', device: 'cpu' })
  try {
    const source = new pgA.Tensor([-2, 0, 3])
    const wrapped = new pgA.Tensor(source.uop)
    assert.strictEqual(wrapped._ctx, source._ctx)
    assert.strictEqual(wrapped.constLike(1)._ctx, wrapped._ctx)
    assert.deepStrictEqual(Array.from(await wrapped.sign().toArray()), [-1, 0, 1])
    assert.throws(
      () => new pgA.Tensor(source.uop, { _ctx: pgB._core.ctx }),
      /same Polygrad context/
    )

    const foreign = new pgB.Tensor([-2, 0, 3])
    assert.throws(
      () => new pgA.Tensor(foreign.uop),
      /same Polygrad context/
    )
  } finally {
    await pgA.dispose()
    await pgB.dispose()
  }
}

async function runNativeNapiCleanupErrors(pg) {
  const binding = require('../build/Release/polygrad_napi.node')
  assert.throws(
    () => binding.poly_hf_load_into(Buffer.from('{}'), ['not-a-buffer'], 1, 1, 0, pg._core.ctx),
    /Buffer|expected/
  )
  assert.throws(
    () => binding.poly_detokenize(null, ['not-an-int']),
    /integer|number|expected/
  )
  const x = new pg.Tensor([1])
  try {
    const candidates = [x._tensor, null]
    Object.defineProperty(candidates, 1, {get() { throw new Error('failed to read candidate') }})
    assert.throws(() => binding.poly_tensor_gradient_targets(pg._core.ctx, x._tensor, candidates),
      /failed to read candidate/)
  } finally { x.dispose() }
  console.log('  [PASS] native N-API rejects invalid array elements cleanly')
}

async function checkDiagnosticPendingException(pg) {
  assert.throws(() => pg._core.ffi.poly_ctx_error_copy(), /context/)
  assert.throws(() => pg._core.ffi.poly_ctx_error_copy({}))
  const sentinel = new Error('array getter failed')
  const inputs = []
  Object.defineProperty(inputs, 0, {get() { throw sentinel }})
  let error
  try { pg._core.ffi.poly_realize_tensors(pg._core.ctx, inputs) } catch (e) { error = e }
  assert.strictEqual(error, sentinel)
  assert.deepStrictEqual(Array.from(new pg.Tensor([2]).add(1).toArray()), [3])
}

async function main() {
  await checkLogicalRuntimeOption(polygrad, 'native')
  await runNativeDeviceSelectionSmoke()
  await runNativeCrossContextEinsumReject()
  await runNativeTensorUOpContextOwnership()
  const pg = await polygrad.create({ core: 'native' })
  await runNativeNapiCleanupErrors(pg)
  await runDiskCopy(pg)
  await checkDiagnosticPendingException(pg)
  const syncResult = await runSyncContractTests(polygrad, pg, { core: 'native' })
  const tensorResult = await runTensorTests(pg, () => polygrad.create({ core: 'native', device: pg.device }))
  const instanceResult = await runModelRuntimeTests(pg, (opts = {}) => polygrad.create({ core: 'native', device: pg.device, ...opts }))
  const jitResult = await runJitTests(pg, '', opts => polygrad.create({core:'native', device:pg.device, ...opts}))
  const lifecycleResult = await runLifecycleTests(opts => polygrad.create({core:'native', device:pg.device, ...opts}))
  const optimResult = await runOptimTests(pg)
  const modelResult = await runModelTests(pg)
  await pg.dispose()
  const failed = syncResult.failed + tensorResult.failed + instanceResult.failed + jitResult.failed +
    optimResult.failed + modelResult.failed + lifecycleResult.failed
  if (failed > 0) process.exit(1)
}

async function runDiskCopy(pg) {
  const fs = require('fs'), os = require('os'), path = require('path')
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'polygrad-Disk-'))
  const firstPath = path.join(directory, 'First.bin'), secondPath = path.join(directory, 'Second.bin')
  try {
    const source = new pg.Tensor([1, 2, 3, 4], {dtype:'float32'})
    const first = await source.to(`DISK:${firstPath}`).realize()
    const second = await first.to(`DISK:${secondPath}`).realize()
    assert.deepStrictEqual(Array.from(await first.toArray()), [1, 2, 3, 4])
    assert.deepStrictEqual(Array.from(await second.toArray()), [1, 2, 3, 4])
    const bytes = fs.readFileSync(secondPath)
    assert.deepStrictEqual([0, 4, 8, 12].map(offset => bytes.readFloatLE(offset)), [1, 2, 3, 4])
    const matrix = first.reshape(2, 2)
    const transpose = await matrix.transpose(0, 1).to('CPU').realize()
    const padded = await matrix.pad([[1, 0], [0, 0]]).to('CPU').realize()
    assert.deepStrictEqual(Array.from(await transpose.toArray()), [1, 3, 2, 4])
    assert.deepStrictEqual(Array.from(await padded.toArray()), [0, 0, 1, 2, 3, 4])
    assert.deepStrictEqual(fs.readFileSync(firstPath), bytes)
    padded.dispose()
    transpose.dispose()
    matrix.dispose()
    source.dispose()
    first.dispose()
    second.dispose()
    console.log('  [PASS] native DISK copy preserves named files and values')
  } finally {
    fs.rmSync(directory, {recursive:true, force:true})
  }
}

main().catch(e => { console.error(e); process.exit(1) })
