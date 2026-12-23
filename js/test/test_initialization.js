'use strict'

const assert = require('node:assert/strict')
const Module = require('node:module')
const {createRuntime, createRuntimeAsync} = require('../src/runtime')
const {createNativeCore} = require('../src/core/native')
const {createWasmCoreFromModule} = require('../src/core/wasm_common')
const {DIAGNOSTIC_SIZE, readDiagnostic, writeDiagnostic} = require('../src/core/generated_diagnostic')

async function main() {
  let passed = 0, failed = 0
  async function test(name, fn) {
    try { await fn(); passed++; console.log('  [PASS] initialization: ' + name) }
    catch (e) { failed++; console.error('  [FAIL] initialization: ' + name + ': ' + e.stack) }
  }
  await test('diagnostic decoder honors a byte subview', () => {
    const backing = new Uint8Array(DIAGNOSTIC_SIZE + 32)
    const bytes = backing.subarray(16, 16 + DIAGNOSTIC_SIZE)
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    view.setUint32(0, 1, true)
    view.setUint32(4, DIAGNOSTIC_SIZE, true)
    const record = readDiagnostic(bytes, 0)
    assert.equal(record.version, 1)
    assert.equal(record.size, DIAGNOSTIC_SIZE)
    assert.equal(record.native_code, 0)
    assert.equal(record.native_domain, '')
    assert.equal(record.device, '')
  })
  await test('diagnostic writer bounds UTF-8 and preserves the first cause', () => {
    const backing = new Uint8Array(DIAGNOSTIC_SIZE + 32).fill(91)
    const bytes = backing.subarray(16, 16 + DIAGNOSTIC_SIZE)
    bytes.fill(0)
    writeDiagnostic(bytes, 0, {version:1, size:DIAGNOSTIC_SIZE, severity:2,
      code:'WEBGPU_VALIDATION_FAILED', phase:'compile.webgpu', native_code:127,
      message:'é'.repeat(250), details:'owned', node_index:-1, range_kind:-1})
    const first = readDiagnostic(bytes, 0)
    assert.equal(first.message, 'é'.repeat(191))
    assert.equal(first.truncated, 1)
    assert.equal(first.native_code, 127)
    assert(backing.subarray(0,16).every(n => n === 91))
    assert(backing.subarray(16 + DIAGNOSTIC_SIZE).every(n => n === 91))
    writeDiagnostic(bytes, 0, {severity:2, message:'cleanup'})
    assert.deepEqual(readDiagnostic(bytes, 0), first)
  })
  for (const [mode, create] of [['sync', createRuntime], ['async', createRuntimeAsync]]) {
    await test(`${mode} rejects logical options before resolving a core`, async () => {
      let resolutions = 0
      for (let i = 0; i < 2; i++) {
        await assert.rejects(async () => create({logical:'bad'}, () => { resolutions++; throw Error('core resolved') }), /logical policy/)
      }
      assert.equal(resolutions, 0)
    })
    for (const failure of ['policy', 'namespace', 'uop_namespace', 'tensor_namespace']) {
      await test(`${mode} cleans up failed ${failure} construction`, async () => {
        let destroyed = 0
        const error = Error('initialization failure')
        const binding = {
          ctx: {},
          ffi: {poly_ctx_set_kernel_policy() { if (failure === 'policy') throw error; return 0 }},
          caps: {core:'native', device:'cpu'},
          get dtypeIds() {
            if (failure === 'namespace' || (failure === 'tensor_namespace' && this.ffi.__polygradLifetimes?.size)) throw error
            return {}
          },
          get ops() { if (failure === 'uop_namespace') throw error; return {} },
          destroy: mode === 'async' ? async () => { await Promise.resolve(); destroyed++ } : () => { destroyed++ }
        }
        await assert.rejects(async () => create({kernels:true}, () => binding), e => e === error)
        assert.equal(destroyed, 1, 'cleanup must finish before asynchronous creation rejects')
        assert.equal(binding.ffi.__polygradLifetimes?.size || 0, 0, 'abandoned frontend lifetime')
      })
    }
  }
  for (const failure of ['abi', 'revision', 'device']) {
    await test(`native ${failure} failure preserves ownership`, () => {
      const calls = []
      let fail = true
      const marker = Error('device setup failed')
      const binding = new Proxy({}, {get: (_, name) => (...args) => {
        calls.push(name)
        if (name === 'poly_abi_version') return fail && failure === 'abi' ? 110 : 109
        if (name === 'poly_frontend_revision') return fail && failure === 'revision' ? 1 : 2
        if (name === 'poly_device_name') return 'cpu'
        if (name === 'poly_op_count') return 0
        if (name === 'poly_ctx_new') return {}
        if (name === 'poly_ctx_set_preferred_device' && fail && failure === 'device') throw marker
        return 1
      }})
      const load = Module._load
      Module._load = function(request) {
        if (request.endsWith('/polygrad_napi.node')) return binding
        return load.apply(this, arguments)
      }
      try {
        for (let i = 0; i < 2; i++) assert.throws(() => createNativeCore('cpu'),
          failure === 'abi' ? /ABI mismatch/ : failure === 'revision' ? /revision mismatch/ : e => e === marker)
        if (failure === 'abi') assert.deepEqual(calls, ['poly_abi_version', 'poly_abi_version'])
        else if (failure === 'revision') assert(!calls.includes('poly_ctx_new'))
        else assert.equal(calls.filter(x => x === 'poly_ctx_destroy').length, 2)
        fail = false
        const core = createNativeCore('cpu')
        core.destroy()
        assert.equal(calls.filter(x => x === 'poly_ctx_new').length,
          calls.filter(x => x === 'poly_ctx_destroy').length)
      } finally { Module._load = load }
    })
  }
  const wasm = require('../../build/core.sync.js')
  for (const failure of ['diagnostic_allocation', 'null_context', 'constructor_exception', 'scratch_allocation', 'device']) {
    await test(`Wasm ${failure} failure frees all initialization allocations`, () => {
      const original = Object.fromEntries(['_malloc','_free','_poly_ctx_new_checked','_poly_ctx_destroy','_poly_ctx_set_preferred_device'].map(k => [k,wasm[k]]))
      const allocations = new Set(), contexts = new Set()
      let afterContext = false, scratch = 0
      const marker = Error('device setup failed')
      wasm._malloc = n => {
        if (failure === 'diagnostic_allocation' && n === DIAGNOSTIC_SIZE) return 0
        if (failure === 'scratch_allocation' && afterContext && ++scratch === 3) return 0
        const ptr = original._malloc(n); if (ptr) allocations.add(ptr); return ptr
      }
      wasm._free = ptr => { allocations.delete(ptr); return original._free(ptr) }
      wasm._poly_ctx_new_checked = (out, size) => {
        afterContext = true
        if (failure === 'constructor_exception') throw marker
        // Inject a null constructor result without a detail payload. The C
        // allocation test separately verifies a real OUT_OF_MEMORY record.
        if (failure === 'null_context') { wasm.HEAPU8.fill(0, out, out + size); return 0 }
        const ptr = original._poly_ctx_new_checked(out, size)
        if (ptr) contexts.add(ptr)
        return ptr
      }
      wasm._poly_ctx_destroy = ptr => { contexts.delete(ptr); return original._poly_ctx_destroy(ptr) }
      wasm._poly_ctx_set_preferred_device = (...args) => {
        if (failure === 'device') throw marker
        return original._poly_ctx_set_preferred_device(...args)
      }
      try {
        for (let i=0;i<2;i++) {
          afterContext=false; scratch=0
          assert.throws(() => createWasmCoreFromModule(wasm,'cpu'),
            failure === 'device' || failure === 'constructor_exception' ? e => e === marker
              : /polygrad operation failed|scratch.*alloc|diagnostic buffer allocation failed/i)
          assert.equal(contexts.size, 0, 'abandoned C context')
          assert.equal(allocations.size, 0, 'abandoned Wasm scratch or lookup allocation')
        }
      } finally {
        Object.assign(wasm, original)
        for (const ctx of contexts) original._poly_ctx_destroy(ctx)
        for (const ptr of allocations) original._free(ptr)
      }
      const core = createWasmCoreFromModule(wasm,'cpu')
      assert(core.ctx)
      core.destroy()
    })
  }
  console.log(JSON.stringify({passed, failed}))
  if (failed) process.exitCode = 1
}
main().catch(e => {console.error(e); process.exitCode=1})
