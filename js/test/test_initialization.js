'use strict'

const assert = require('node:assert/strict')
const Module = require('node:module')
const {createRuntime, createRuntimeAsync} = require('../src/runtime')
const {createNativeCore} = require('../src/core/native')
const {createWasmCoreFromModule} = require('../src/core/wasm_common')

async function main() {
  let passed = 0, failed = 0
  async function test(name, fn) {
    try { await fn(); passed++; console.log('  [PASS] initialization: ' + name) }
    catch (e) { failed++; console.error('  [FAIL] initialization: ' + name + ': ' + e.stack) }
  }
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
  for (const failure of ['abi', 'device']) {
    await test(`native ${failure} failure preserves ownership`, () => {
      const calls = []
      let fail = true
      const marker = Error('device setup failed')
      const binding = new Proxy({}, {get: (_, name) => (...args) => {
        calls.push(name)
        if (name === 'poly_abi_version') return fail && failure === 'abi' ? 109 : 108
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
          failure === 'abi' ? /ABI mismatch/ : e => e === marker)
        if (failure === 'abi') assert.deepEqual(calls, ['poly_abi_version', 'poly_abi_version'])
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
  for (const failure of ['null_context', 'scratch_allocation', 'device']) {
    await test(`Wasm ${failure} failure frees all initialization allocations`, () => {
      const original = Object.fromEntries(['_malloc','_free','_poly_ctx_new','_poly_ctx_destroy','_poly_ctx_set_preferred_device'].map(k => [k,wasm[k]]))
      const allocations = new Set(), contexts = new Set()
      let afterContext = false, scratch = 0
      const marker = Error('device setup failed')
      wasm._malloc = n => {
        if (failure === 'scratch_allocation' && afterContext && ++scratch === 3) return 0
        const ptr = original._malloc(n); if (ptr) allocations.add(ptr); return ptr
      }
      wasm._free = ptr => { allocations.delete(ptr); return original._free(ptr) }
      wasm._poly_ctx_new = () => {
        afterContext = true
        const ptr = failure === 'null_context' ? 0 : original._poly_ctx_new()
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
            failure === 'device' ? e => e === marker : /poly_ctx_new failed|scratch.*alloc/i)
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
