'use strict'
module.exports = async function checkExtensionMethods(pg, source, create) {
  const assert = (ok, message) => { if (!ok) throw Error(message) }
  const reject = (fn, pattern) => { try { fn() } catch (e) { if(pattern.test(e.message))return;throw e } throw Error('expected rejection') }
  const author = await pg.loadExtension(source), second = await pg.loadExtension(source)
  const m = author.methods
  let x, y, model, restored, a, b
  try {
    const input = new Float32Array([99, 1, -2, 3, 99]), output = new Float32Array(5).fill(-9)
    m.example_span_copy(input.subarray(1, 4), output.subarray(1, 4), 3, .5, 0)
    assert(String(output) === '-9,1.5,-1.5,3.5,-9', 'span subview write or guards')
    assert(String(input) === '99,1,-2,3,99', 'span input mutated')
    output.fill(-9)
    reject(() => m.example_span_copy(input.subarray(1, 4), output.subarray(1, 4), 3, .5, 1), /failed.*-2/)
    assert(String(output) === '-9,1.5,-9,-9,-9', 'span partial failure differs across transports')
    const indices = new BigInt64Array([9007199254740993n, -9007199254740993n, 0n])
    m.example_span_indices(indices, 3)
    assert(String(indices) === '9007199254740994,-9007199254740992,1', 'int64 span lost precision')
    const bytes = new Uint8Array([1, 2, 255])
    m.example_span_bytes(bytes, 3)
    assert(String(bytes) === '241,242,15', 'byte span')
    assert(m.example_span_sum(new Float64Array([1, 2**-40]), 2) === 1 + 2**-40, 'float64 span precision')
    m.example_span_copy(new Float32Array(0), new Float32Array(0), 0, 0, 0)
    for (const bad of [new Float64Array(3), new Int32Array(3), [1, 2, 3], new DataView(new ArrayBuffer(12))])
      reject(() => m.example_span_copy(bad, output.subarray(1, 4), 3, 0, 0), /span requires Float32Array/)
    for (const count of [0, 2, 4, -1])
      reject(() => m.example_span_copy(input.subarray(1, 4), output.subarray(1, 4), count, 0, 0), /span length/)
    reject(() => m.example_span_copy(output.subarray(0, 3), output.subarray(1, 4), 3, 0, 0), /overlap/)
    m.example_span_copy(output.subarray(0, 2), output.subarray(3), 2, 0, 0)
    if (typeof SharedArrayBuffer !== 'undefined')
      reject(() => m.example_span_bytes(new Uint8Array(new SharedArrayBuffer(3)), 3), /fixed ArrayBuffer/)
    if (typeof structuredClone === 'function') {
      const detached = new Uint8Array(3)
      structuredClone(detached.buffer, {transfer: [detached.buffer]})
      reject(() => m.example_span_bytes(detached, 0), /attached/)
    }
    if (typeof ArrayBuffer.prototype.resize === 'function')
      reject(() => m.example_span_bytes(new Uint8Array(new ArrayBuffer(3, {maxByteLength: 6})), 3), /fixed ArrayBuffer/)
    if (pg.core === 'native') {
      const method = JSON.parse(source.manifest()).methods.findIndex(m => m.name === 'example_span_copy')
      const rawInput = new Float32Array([1, 2, 3]), rawOutput = new Float32Array(3)
      const raw = (handles, values) => source.invoke(pg._core.ctx, method, handles, Array(5).fill(null), values)
      raw([rawInput, rawOutput, null, null, null], [999, 999, 3, .5, 0])
      assert(String(rawOutput) === '1.5,2.5,3.5', 'native span length must come from the actual buffer')
      reject(() => raw([new Int32Array(3), rawOutput, null, null, null], [3, 3, 3, 0, 0]), /failed/)
      reject(() => raw([rawInput.subarray(0, 2), rawOutput, null, null, null], [3, 3, 3, 0, 0]), /failed/)
      reject(() => raw([rawInput, rawInput, null, null, null], [3, 3, 3, 0, 0]), /failed/)
      const values = [3, 3, 3, 0, 0]
      Object.defineProperty(values, 2, {get() {
        structuredClone(rawInput.buffer, {transfer: [rawInput.buffer]})
        return 3
      }})
      reject(() => raw([rawInput, rawOutput, null, null, null], values), /failed/)
    }
    if (pg.core === 'wasm') {
      const largeInput = new Float32Array(6 * 1024 * 1024).fill(2)
      const largeOutput = new Float32Array(largeInput.length)
      m.example_span_copy(largeInput, largeOutput, largeInput.length, .5, 0)
      assert(largeOutput.every(v => v === 2.5), 'span transport across heap growth')
      reject(() => m.example_span_bytes(pg._core.Module.HEAPU8.subarray(0, 3), 3), /host-owned/)
    }
    assert(m.example_dtype('int32')===pg._core.dtypeIds.int32,'imported dtype string')
    assert(m.example_dtype('int64')===pg._core.dtypeIds.int64,'imported int64 string')
    assert(m.example_dtype('')===-1&&m.example_dtype('invalid')===-1,'unknown dtype string')
    assert(m.example_dtype_pointer(0)===-1,'nullable dtype string')
    if(pg.core==='wasm') {
      reject(()=>m.example_dtype_pointer(1),/invalid string argument/)
      reject(()=>m.example_dtype_pointer(2),/unterminated string argument/)
      assert(m.example_dtype('float32')===pg._core.dtypeIds.float32,'string failure recovery')
      const M=pg._core.Module,original=M._poly_dtype_id_by_name
      let failing
      try {
        M._poly_dtype_id_by_name=()=>{throw Error('dtype provider failure')}
        failing=await pg.loadExtension(source)
        reject(()=>failing.methods.example_dtype('int32'),/dtype provider failure/)
      }finally{M._poly_dtype_id_by_name=original;if(failing)await failing.dispose()}
      const malloc=M._malloc,free=M._free,owned=new Set()
      try {
        M._malloc=n=>{const p=malloc(n);if(p)owned.add(p);return p}
        M._free=p=>{owned.delete(p);return free(p)}
        assert(m.example_dtype('x'.repeat(20*1024*1024))===-1,'string after author heap growth')
        assert(m.example_dtype('int32')===pg._core.dtypeIds.int32,'string after heap growth')
        assert(owned.size===0,'temporary string copies released')
        M._malloc=()=>0
        reject(()=>m.example_dtype('int32'),/marshalling allocation failed/)
      }finally{M._malloc=malloc;M._free=free}
    }
    const shaped = pg.Tensor.empty([2, 3]), scalar = new pg.Tensor(1)
    assert(Number(m.example_static_dim(shaped, 0)) === 2, 'static first extent')
    assert(Number(m.example_static_dim(shaped, 1)) === 3, 'static second extent')
    assert(Number(m.example_static_dim(shaped, 2)) === -1, 'invalid axis')
    assert(Number(m.example_static_dim(shaped, -1)) === -1, 'negative axis')
    assert(Number(m.example_static_dim(scalar, 0)) === -1, 'scalar has no axis')
    const large = pg.Tensor.empty(2**34), empty = pg.Tensor.empty([0, 3])
    const dynamic = pg.Tensor.empty([pg.uop.variable('author_shape', 1, 8).bind(3), 2])
    assert(m.example_static_dim(large, 0) === 2**34, 'int64 extent lost across SDK')
    assert(m.example_static_dim(empty, 0) === 0, 'empty extent')
    assert(m.example_static_dim(dynamic, 0) === -1, 'variable extent accepted as static')
    assert(m.example_static_dim(dynamic, 1) === 2, 'static axis of symbolic shape')
    if (pg.core === 'wasm') {
      const M=pg._core.Module, original=M._poly_tensor_static_dim
      let failing
      try {
        M._poly_tensor_static_dim=()=>{throw Error('shape probe failure')}
        failing=await pg.loadExtension(source)
        reject(()=>failing.methods.example_static_dim(shaped,0), /shape probe failure/)
      } finally {M._poly_tensor_static_dim=original;if(failing)await failing.dispose()}
    }
    shaped.dispose(); scalar.dispose(); large.dispose(); empty.dispose(); dynamic.dispose()
    // Managed authors must compose with both async JIT warmup and capture.
    const jitInput = pg.Tensor.empty(1), authored = pg.jit.async(input => {
      const term = author.build([input])[0], builder = m.example_new(term, 'jit');
      try { return m.example_finish(builder) }
      finally { builder.dispose(); term.dispose() }
    })
    try {
      for (const value of [1, 2, 3]) {
        await jitInput.copyFromAsync(new Float32Array([value]))
        const pending = authored(jitInput)
        if (pg.device === 'webgpu') reject(() => m.example_live(), /idle runtime|execution during JIT capture/)
        const output = await pending
        assert(Math.abs(Number(await output.itemAsync()) - Math.exp(value)) < 3e-5, 'managed author JIT replay')
      }
      assert(authored.stats().replayCount === 1, 'managed author did not replay')
    } finally { await authored.dispose(); await jitInput.dispose() }
    const boundaryInput = pg.Tensor.empty(1)
    let calls = 0
    const boundary = pg.jit.async(async input => {
      const output = input.add(1)
      if (++calls === 2) {
        const pending = output.realizeAsync()
        if (pg.device === 'webgpu') reject(() => m.example_live(), /idle runtime/)
        await pending
        reject(() => m.example_live(), /execution during JIT capture/)
        reject(() => author.build([input]), /execution during JIT capture/)
      }
      return output
    })
    try {
      await boundaryInput.copyFromAsync(new Float32Array([1]))
      await boundary(boundaryInput); await boundary(boundaryInput)
      assert(Number(await (await boundary(boundaryInput)).itemAsync()) === 2, 'author boundary rejection poisoned JIT')
    } finally { await boundary.dispose(); await boundaryInput.dispose() }
    m.example_reset()
    x = pg.Tensor.empty(1); await x.copyFromAsync(new Float32Array([1]))
    const stale = m.example_new(x, 'old generation')
    const firstClose = stale.dispose(), repeatedClose = stale.dispose()
    assert(firstClose === repeatedClose, 'object disposal lost pending completion')
    await repeatedClose
    const next = m.example_new(x, 'new generation')
    reject(()=>m.example_name(stale), /live object/)
    await next.dispose(); m.example_reset()
    a = m.example_new(x, 'μ'); b = m.example_new(x, 'second')
    assert(m.example_name(a) === 'μ' && m.example_name_copy(a) === 'μ', 'string ownership')
    reject(()=>second.methods.example_finish(a), /extension instance/)
    reject(()=>m.example_finish(1), /extension instance/)
    reject(()=>m.example_new(x, 'bad\0name'), /NUL/)
    reject(()=>m.example_add(a, x, 'fail'), /failed.*\(-1\)/)
    if (pg.device === 'webgpu') {
      const pending = x.toArrayAsync()
      let closing
      try { reject(()=>m.example_finish(a), /idle runtime/); closing = b.dispose() }
      finally { await pending; await closing }
      reject(()=>m.example_name(b), /live object/)
    }
    m.example_add(a, x, 'ok')
    await x.dispose(); x = null; await pg.collect()
    y = m.example_finish(a)
    const parameter = m.example_input(a)
    try { model = await pg.Model.fromTensors({params:{x:parameter}, outputs:{y}}) }
    finally { await parameter.dispose() }
    assert(m.example_model_buffers(model) === model.bufCount, 'borrowed Model admission')
    reject(()=>m.example_model_buffers(x), /live Model/)
    model.setMetadata('example', {name:'μ', schema:1})
    await y.dispose(); y = null
    await author.dispose()
    reject(()=>m.example_finish(a), /disposed/)
    await a.dispose(); await b.dispose()
    // Native addons share module state; Wasm instances intentionally do not.
    if(pg.core === 'native') {
      assert(second.methods.example_order() === 21, 'not reverse creation order')
      assert(second.methods.example_live() === 0, 'objects leaked')
    }
    restored = await pg.Model.load(await model.saveAsync())
    const result = await restored.callAsync('forward', {})
    assert(Math.abs(result.y[0] - Math.exp(2)) < 2e-6, 'retained graph changed')
    assert(restored.getMetadata('example').name === 'μ', 'application metadata lost')
    if (create) {
      const rt = await create({core:pg.core, device:pg.device==='wasm'?'cpu':pg.device, logical:'always'})
      const ext = await rt.loadExtension(source), t = rt.Tensor.empty(1)
      await t.copyFromAsync(new Float32Array([0]))
      const o = ext.methods.example_new(t, 'runtime owned')
      reject(()=>ext.methods.example_model_buffers(model), /live Model/)
      reject(()=>second.methods.example_new(t,'foreign'), /runtime/)
      await rt.dispose()
      reject(()=>ext.methods.example_finish(o), /disposed/)
      await o.dispose()
      if(pg.core === 'native') assert(second.methods.example_live() === 0, 'runtime did not close objects')
    }
    // C collection does not drain JavaScript finalizers. Isolate this count
    // from wrappers left by earlier checks that can retire across an await.
    const ownershipRuntime = await create({core:pg.core, device:pg.device==='wasm'?'cpu':pg.device})
    let leakAuthor, term
    try {
      leakAuthor = await ownershipRuntime.loadExtension(source)
      await ownershipRuntime.collect()
      const baseline = ownershipRuntime.stats().coreStats.tensorRecords
      term = ownershipRuntime.Tensor.empty(1)
      const held = leakAuthor.methods.example_new(term, 'retained until close')
      await term.dispose(); await ownershipRuntime.collect()
      assert(ownershipRuntime.stats().coreStats.tensorRecords === baseline + 1, 'fixture did not retain its Tensor')
      await leakAuthor.dispose(); await ownershipRuntime.collect()
      reject(()=>leakAuthor.methods.example_name(held), /disposed/)
      assert(ownershipRuntime.stats().coreStats.tensorRecords === baseline, 'author leaked core Tensors')
    } finally {
      if (term) await term.dispose()
      if (leakAuthor) await leakAuthor.dispose()
      await ownershipRuntime.dispose()
    }
    if (create) {
      const rt = await create({core:pg.core, device:pg.device==='wasm'?'cpu':pg.device})
      const ext = await rt.loadExtension(source), term = rt.Tensor.empty(1)
      ext.methods.example_new(term, 'close despite earlier error')
      const failing = {dispose() { throw Error('fixture close failure') }}
      rt._extensions.add(failing)
      let error
      try {
        try { await rt.dispose() } catch(e) { error=e }
        assert(error && /fixture close failure/.test(error.message), 'close error lost')
        assert(rt._core === null && !rt._lifetime.alive, 'close error stranded runtime')
      } finally {
        rt._extensions.delete(failing)
        if (rt._core) { rt._disposePromise=null; await rt.dispose() }
      }
    }
    return {methods:Object.keys(m).length, ownership:true, metadata:true, spans:true}
  } finally {
    await author.dispose(); await second.dispose()
    if(restored)await restored.dispose();if(model)await model.dispose()
    if(y)await y.dispose();if(x)await x.dispose()
  }
}
