'use strict'

async function checkModelAuthorStateOwnership(pg) {
  const x = pg.Tensor.empty(2), weight = pg.Tensor.empty(2).is_param_(true)
  let first, second
  try {
    await weight.copyFromAsync(Float32Array.of(2, 3))
    const author = ({x}) => x.mul(weight)
    first = await pg.Model.fromCallableAsync(author, {inputs:{x}, params:{weight}})
    second = await pg.Model.fromCallableAsync(author, {inputs:{x}, params:{weight}})
    await weight.copyFromAsync(new Float32Array(2))
    assertClose((await first.callAsync('forward', {x:Float32Array.of(10,20)})).output, [20,60], 0)
    await first.writeBufferAsync('weight', Float32Array.of(4,5))
    assertClose((await second.callAsync('forward', {x:Float32Array.of(10,20)})).output, [20,60], 0)
    assertClose(await weight.toArrayAsync(), [0,0], 0)
  } finally {
    if (first) await first.dispose()
    if (second) await second.dispose()
    await weight.dispose(); await x.dispose()
  }
}

const onnxFixture = require('../../test/fixtures/onnx.json')
const embeddingGemma2Fixture = require('../../test/fixtures/embeddinggemma2.json')
const embeddingGemma2ImageFixture = require('../../test/fixtures/embeddinggemma2_image.json')
const embeddingGemma2AudioFixture = require('../../test/fixtures/embeddinggemma2_audio.json')
const torchFixture = require('../../test/fixtures/torch.json')
const qwen35Fixture = require('../../test/fixtures/qwen35.json')
const qwen35ImageFixture = require('../../test/fixtures/qwen35_image.json')
const {composeTokenEmbeddings} = require('../examples/late_embeddings')

async function checkIncrementalHF(pg) {
  const f = qwen35ImageFixture, bytes = Uint8Array.from(atob(f.weights), v => v.charCodeAt(0))
  const reads = []
  const source = { size: bytes.length, async read(offset, length) {
    reads.push(length)
    return bytes.subarray(offset, offset + length)
  } }
  const config = JSON.stringify(f.config)
  const model = await pg.Model.fromHFAsync(config, [source], {maxSeqLen:7})
  try {
    const inputs = Object.fromEntries(Object.entries(f.inputs).filter(([k]) => k !== 'attention_mask')
      .map(([k,v]) => [k, k === 'pixel_values' ? Float32Array.from(v) : Int32Array.from(v)]))
    assertClose((await model.callAsync('prefill_image', inputs)).logits_prefill_image, f.expected[0], 8e-5)
    assert(Math.max(...reads) < bytes.length, 'checkpoint was read as one allocation')
  } finally { await model.dispose() }
  const headerEnd = 8 + Number(new DataView(bytes.buffer).getBigUint64(0, true))
  for (const mode of ['short', 'throw', 'abort']) {
    const controller = new AbortController()
    const bad = {size:bytes.length, async read(offset, length) {
      if (offset >= headerEnd) {
        if (mode === 'throw') throw new Error('range unavailable')
        if (mode === 'short') return bytes.subarray(offset, offset + length - 1)
        controller.abort()
      }
      return bytes.subarray(offset, offset + length)
    } }
    let error
    try { const m = await pg.Model.fromHFAsync(config, [bad], {maxSeqLen:7, signal:controller.signal}); await m.dispose() }
    catch (e) { error = e }
    assert(error && /short|range unavailable|abort/i.test(error.message), `failed ${mode} admission`)
    const t = pg.Tensor.ones([1]).add(2)
    try { assert((await t.toArrayAsync())[0] === 3, 'runtime unusable after aborted import') }
    finally { t.dispose() }
  }
  const fetch = globalThis.fetch
  try {
    for (const mode of ['valid', 'whole-file', 'changed', 'oversized']) {
      let requests = 0
      globalThis.fetch = async (_url, options) => {
        requests++
        const [,lo,hi] = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range)
        const start = Number(lo), end = Number(hi)
        const data = mode === 'oversized' ? new Uint8Array(end-start+2) : bytes.slice(start,end+1)
        return new Response(data, {status:mode === 'whole-file' ? 200 : 206, headers:{
          'Content-Range':`bytes ${start}-${end}/${bytes.length}`,
          ETag:mode === 'changed' && requests > 1 ? '"new"' : '"original"'
        }})
      }
      let error, imported
      try { imported = await pg.Model.fromHFAsync(config, ['/checkpoint'], {maxSeqLen:7}) }
      catch (e) { error = e }
      finally { if (imported) await imported.dispose() }
      assert(mode === 'valid' ? !error : error && /Content-Range|oversized/.test(error.message), `HTTP range contract ${mode}: ${error}`)
    }
  } finally { globalThis.fetch = fetch }
  for (const row of qwen35Fixture.models) {
    const c = row.cases[0]
    const checkpoint = Uint8Array.from(atob(row.weights), v => v.charCodeAt(0))
    const m = await pg.Model.fromHFAsync(JSON.stringify({...qwen35Fixture.config, is_causal:c.causal}),
      [checkpoint], {maxBatch:2, maxSeqLen:5})
    try {
      const inputs = Object.fromEntries(Object.entries(qwen35Fixture.inputs).map(([k,v]) => [k, Int32Array.from(v)]))
      assertClose((await m.forwardAsync(inputs)).last_hidden_state, c.expected, row.dtype === 'bfloat16' ? .04 : 5e-5)
      assert(m.bindings().filter(b => b.role === pg.Model.ROLE_PARAM).every(b => b.dtype === row.dtype), 'incremental dtype changed')
    } finally { await m.dispose() }
  }
  await checkVisionModels(pg, true)
  await checkEmbeddingGemma2(pg, true)
  await checkWhisperCaches(pg, true)
  await checkTorchCheckpoint(pg)
}

async function checkIncrementalHFDisposal(createRuntime) {
  const f = qwen35ImageFixture, bytes = Uint8Array.from(atob(f.weights), v => v.charCodeAt(0))
  const headerEnd = 8 + Number(new DataView(bytes.buffer).getBigUint64(0, true))
  for (const phase of ['header', 'weights']) for (const mode of ['success', 'throw', 'abort']) {
    const rt = await createRuntime(), core = rt._core, events = []
    const controller = new AbortController()
    let resume, entered, destroyed = false, paused = false
    const waiting = new Promise(resolve => { entered = resolve })
    const unblock = new Promise(resolve => { resume = resolve })
    const destroy = core.destroy.bind(core), free = core.model.hfImportFree.bind(core.model)
    core.destroy = () => { destroyed = true; events.push('destroy'); return destroy() }
    core.model.hfImportFree = handle => { events.push('free'); return free(handle) }
    const source = {size:bytes.length, async read(offset, length) {
      if (!paused && (phase === 'header' ? offset === 0 : offset >= headerEnd)) {
        paused = true; entered(); await unblock
        // Stop the old implementation before calling C with the freed context.
        if (destroyed) throw Error('context destroyed before source read completed')
        if (mode === 'throw') throw Error('source failed')
        if (mode === 'abort') controller.abort()
      }
      return bytes.subarray(offset, offset + length)
    }}
    const load = rt.Model.fromHFAsync(JSON.stringify(f.config), [source], {maxSeqLen:7, signal:controller.signal})
      .then(model => ({model}), error => ({error}))
    await waiting
    const disposal = rt.dispose(), repeated = rt.dispose()
    const premature = destroyed
    resume()
    const result = await load
    await disposal
    if (result.model) await result.model.dispose()
    assert(!premature, `${phase}/${mode}: destroyed context during suspended input`)
    assert(disposal === repeated, 'pending disposal must be idempotent')
    assert(result.error && /disposed|source failed|abort/i.test(result.error.message), 'closing import published a Model')
    assert(events.join(',') === 'free,destroy', `import cleanup order: ${events}`)
    assert(rt._pendingAsync === 0 && rt._activeAsync === 0 && !rt._core, 'import lease or runtime leaked')
  }
}

async function checkApplicationMetadata(pg) {
  const x = new pg.Tensor([2]), y = x.add(1)
  const model = await pg.Model.fromTensors({params:{x}, outputs:{y}})
  let restored
  try {
    model.setMetadata('polyprob', {schema:1, sites:['μ', 'scale']})
    const value = model.getMetadata('polyprob'); value.sites.push('not stored')
    assert(model.getMetadata('polyprob').sites.length === 2, 'metadata was not copied')
    for (const key of ['transformer', 'polygrad', 'polygrad.future', '', 'a\0b']) {
      let error; try { model.setMetadata(key, {}) } catch (e) { error = e }
      assert(error, 'reserved/invalid metadata accepted')
    }
    for (const value of [{x:'a\0b'}, {'a\0b':1}, {x:Infinity}]) {
      let error; try { model.setMetadata('polyprob', value) } catch (e) { error = e }
      assert(error, 'invalid metadata accepted')
    }
    model.setMetadata('other', {text:'\\u0000'})
    const numbers = [0.1+0.2, 1.0000000000000002, 2**53, -(2**53), Number.MAX_VALUE, Number.MIN_VALUE]
    model.setMetadata('numbers', numbers)
    assert(model.getMetadata('numbers').every((v,i)=>v===numbers[i]), 'metadata numbers changed')
    const bundle = await model.saveAsync()
    restored = await pg.Model.load(bundle)
    assert(restored.getMetadata('numbers').every((v,i)=>v===numbers[i]), 'saved metadata numbers changed')
    assert(JSON.stringify(restored.getMetadata('polyprob')) === JSON.stringify(model.getMetadata('polyprob')), 'metadata roundtrip')
    assert(restored.getMetadata('other').text === '\\u0000', 'literal escape changed')
    for (const json of ['{"application":{"s":"a\\u0000b"}}', '{"application":{"n":1e400}}',
      '{"application":{}} trailing', '{"application":{}}\0hidden',
      '{"application":{"a":[{"n":1,"\\u006e":2}]}}']) {
      const meta = new TextEncoder().encode(json)
      const view = new DataView(bundle.buffer, bundle.byteOffset, bundle.byteLength)
      const chunks = [bundle.slice(0, 20)]
      let pos = 20
      for (let i = 0; i < view.getUint32(16, true); i++) {
        const kind = view.getUint32(pos, true), size = view.getUint32(pos+4, true)
        const payload = kind === 3 ? meta : bundle.slice(pos+8, pos+8+size)
        const header = new Uint8Array(8), hv = new DataView(header.buffer)
        hv.setUint32(0, kind, true); hv.setUint32(4, payload.length, true)
        chunks.push(header, payload); pos += 8 + size
      }
      const bytes = new Uint8Array(chunks.reduce((n, c) => n+c.length, 0))
      let offset = 0
      for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length }
      let error, invalid
      try { invalid = await pg.Model.load(bytes) } catch (e) { error = e }
      finally { if (invalid) await invalid.dispose() }
      assert(error, 'bundle admitted lossy or ambiguous metadata')
    }
    model.setMetadata('polyprob', null)
    assert(model.getMetadata('polyprob') === null, 'metadata not cleared')
    assert(model.getMetadata('other').text === '\\u0000', 'another owner changed')
  } finally { if (restored) await restored.dispose(); await model.dispose(); y.dispose(); x.dispose() }
}

async function checkQwen35Image(pg) {
  const f = qwen35ImageFixture
  const inputs = Object.fromEntries(Object.entries(f.inputs).filter(([k]) => k !== 'attention_mask')
    .map(([k,v]) => [k, k === 'pixel_values' ? Float32Array.from(v) : Int32Array.from(v)]))
  const model = pg.Model.fromHF(new TextEncoder().encode(JSON.stringify(f.config)),
    [Uint8Array.from(atob(f.weights),v => v.charCodeAt(0))], {maxSeqLen:7})
  let restored
  try {
    const first = (await model.callAsync('prefill_image',inputs)).logits_prefill_image
    assertClose(first,f.expected[0],8e-5)
    for (let i=0;i<2;i++) {
      const got = await model.callAsync('decode',{tokens_decode:Int32Array.of(5+i)}, {controls:{start_pos:7+i}})
      assertClose(got.logits_decode,f.expected[i+1],8e-5)
    }
    restored = pg.Model.load(await model.saveAsync())
    await model.resetTransientAsync()
    for (const candidate of [model,restored]) {
      let error
      const bad = {...inputs,input_ids:inputs.input_ids.slice()}; bad.input_ids[1]=2
      try { await candidate.callAsync('prefill_image',bad) } catch(e) { error=e }
      assert(error && /image.*slots/.test(error.message),'mismatched image slots accepted')
      assertClose((await candidate.callAsync('prefill_image',inputs)).logits_prefill_image,first,0)
      const result = await candidate.callAsync('decode_sample',
        {tokens_decode:Int32Array.of(5),'sampling.temperature':Float32Array.of(0)}, {controls:{start_pos:7}})
      assert(result['sampling.decode_token'][0] === f.expected[1].indexOf(Math.max(...f.expected[1])),
        'image-conditioned greedy sample')
    }
  } finally { if(restored) await restored.dispose(); await model.dispose() }
}

async function checkLateEmbeddings(pg) {
  const inputs = Object.fromEntries(['input_ids','attention_mask','position_ids']
    .map(k=>[k,pg.Tensor.empty([1,4],{dtype:'int32'})]))
  const projection = new pg.Tensor([[1,0],[0,1],[1,1]],{dtype:'float32'})
  const child = await pg.Model.fromCallableAsync(({input_ids}) => {
    const x = input_ids.cast('float32')
    return {last_hidden_state:pg.Tensor.stack([x,x.mul(2)],{dim:-1})}
  }, {inputs})
  const model = await composeTokenEmbeddings(pg,child,projection,inputs,[2])
  await child.dispose()
  try {
    for (const exclude of [0,1]) {
      const out = await model.forwardAsync({input_ids:Int32Array.of(1,2,3,0),
        attention_mask:Int32Array.of(1,1,1,0),position_ids:Int32Array.of(0,1,2,3),
        exclude_tokens:Int32Array.of(exclude)})
      assertClose(out.token_mask,[1,exclude ? 0 : 1,1,0],0)
      const expected = [1,2,3,1,2,3,1,2,3].map(v=>v/Math.sqrt(14)).concat([0,0,0])
      assertClose(out.token_embeddings,expected,1e-6)
    }
  } finally { await model.dispose(); for(const t of Object.values(inputs)) t.dispose(); projection.dispose() }
}

async function checkQwen35Text(pg) {
  const f = qwen35Fixture
  const inputs = Object.fromEntries(Object.entries(f.inputs).map(([k,v]) => [k, Int32Array.from(v)]))
  for (const row of f.models) for (const c of row.cases) {
    const config = new TextEncoder().encode(JSON.stringify({...f.config, is_causal:c.causal}))
    const weights = Uint8Array.from(atob(row.weights), v => v.charCodeAt(0))
    const model = pg.Model.fromHF(config, [weights], {maxBatch:2, maxSeqLen:5})
    let restored
    try {
      const params = model.bindings().filter(b => b.role === pg.Model.ROLE_PARAM)
      assert(params.length > 0 && params.every(b => b.dtype === row.dtype), 'checkpoint weight dtype preserved')
      const result = (await model.forwardAsync(inputs)).last_hidden_state
      assertClose(result, c.expected, row.dtype === 'bfloat16' ? 0.04 : 5e-5)
      restored = pg.Model.load(await model.saveAsync())
      assertClose((await restored.forwardAsync(inputs)).last_hidden_state, result, 0)
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
    }
  }
}

async function checkQwen35Cache(pg, dtype) {
  const f = qwen35Fixture
  const row = f.models.find(m => m.dtype === dtype)
  const config = new TextEncoder().encode(JSON.stringify({...f.config, is_causal:true, cache_capacity:8}))
  const weights = Uint8Array.from(atob(row.weights), v => v.charCodeAt(0))
  const model = pg.Model.fromHF(config, [weights], {maxBatch:1, maxSeqLen:2})
  let restored
  const tol = dtype === 'bfloat16' ? 0.04 : 7e-5
  try {
    const outputs = []
    for (const pos of [0,2,4,5]) {
      const entry = pos < 4 ? 'prefill' : 'decode'
      const tokens = Int32Array.from(f.cached_inputs.slice(pos, pos + (pos < 4 ? 2 : 1)))
      const got = await model.callAsync(entry, {[`tokens_${entry}`]:tokens}, {controls:{start_pos:pos}})
      outputs.push(...got[`hidden_${entry}`])
    }
    assertClose(outputs, row.cached.expected, tol)
    const states = new Map()
    for (const b of model.bindings().filter(b => b.name.includes('.cache.'))) {
      const raw = await model.readBufferAsync(b.name)
      states.set(b.name, raw.slice())
      const values = b.dtype === 'bfloat16'
        ? new Float32Array(Uint32Array.from(raw, v => v * 65536).buffer) : raw
      // KV capacity is eight; the reference has only the six populated tokens.
      const active = b.name.endsWith('.kv')
        ? [...values.slice(0,48), ...values.slice(64,112)] : values
      assertClose(active, row.cached.states[b.name], tol)
    }
    assert(states.size === 3, 'conv, delta and KV caches are model state')
    let error
    try {
      await model.callAsync('prefill', {tokens_prefill:new Int32Array([1,2])}, {controls:{start_pos:7}})
    } catch (e) { error = e }
    assert(error, 'cache overflow must reject before writing state')
    for (const [name, raw] of states) assertClose(await model.readBufferAsync(name), raw, 0)
    restored = pg.Model.load(await model.saveAsync())
    await model.resetTransientAsync()
    for (const candidate of [model, restored]) {
      for (const [name, raw] of states)
        assertClose(await candidate.readBufferAsync(name), new raw.constructor(raw.length), 0)
      const got = await candidate.callAsync('prefill',
        {tokens_prefill:Int32Array.from(f.cached_inputs.slice(0,2))}, {controls:{start_pos:0}})
      assertClose(got.hidden_prefill, outputs.slice(0,32), 0)
    }
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
}

async function checkQwen35Generation(pg) {
  const f = qwen35Fixture
  for (const row of f.models) {
    // Reuse the reference's text weights under the composite checkpoint names.
    // The explicitly disabled vision tower does not need checkpoint storage.
    const original = Uint8Array.from(atob(row.weights), v => v.charCodeAt(0))
    const n = new DataView(original.buffer).getUint32(0, true)
    const old = JSON.parse(new TextDecoder().decode(original.subarray(8, 8 + n)))
    const renamed = Object.fromEntries(Object.entries(old).map(([k,v]) =>
      [k === '__metadata__' ? k : `model.language_model.${k}`, v]))
    const header = new TextEncoder().encode(JSON.stringify(renamed))
    const aligned = Math.ceil(header.length / 8) * 8
    const bytes = new Uint8Array(8 + aligned + original.length - 8 - n)
    new DataView(bytes.buffer).setUint32(0, aligned, true)
    bytes.fill(32, 8, 8 + aligned); bytes.set(header, 8)
    bytes.set(original.subarray(8 + n), 8 + aligned)
    const config = new TextEncoder().encode(JSON.stringify({
      ...f.composite_config, modalities:['text'], cache_capacity:8}))
    const model = pg.Model.fromHF(config, [bytes], {maxBatch:1, maxSeqLen:2})
    let restored
    const tol = row.dtype === 'bfloat16' ? .04 : 7e-5
    try {
      const forward = await model.forwardAsync({input_ids:new Int32Array([1,2]),
        attention_mask:new Int32Array([1,1]), position_ids:new Int32Array([0,1])})
      assertClose(forward.logits, row.generation.slice(0,64), tol)
      const logits = []
      for (const pos of [0,2,4]) {
        const entry = pos === 4 ? 'decode' : 'prefill'
        const tokens = Int32Array.from(f.cached_inputs.slice(pos, pos + (pos === 4 ? 1 : 2)))
        const out = await model.callAsync(entry, {[`tokens_${entry}`]:tokens}, {controls:{start_pos:pos}})
        logits.push(...out[`logits_${entry}`])
      }
      assertClose(logits, row.generation, tol)
      restored = pg.Model.load(await model.saveAsync())
      await model.resetTransientAsync()
      for (const candidate of [model, restored]) for (let pos = 0; pos < 5; pos++) {
        const out = await candidate.callAsync('decode_sample', {
          tokens_decode:Int32Array.of(f.cached_inputs[pos]), 'sampling.temperature':Float32Array.of(0)
        }, {controls:{start_pos:pos}})
        const values = row.generation.slice(pos*32,(pos+1)*32)
        assert(out['sampling.decode_token'][0] === values.indexOf(Math.max(...values)), 'fused greedy token')
      }
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
    }
  }
}

async function checkWhisperCaches(pg, incremental = false) {
  const config = {d_model:8, num_mel_bins:4,
    max_source_positions:4, max_target_positions:8, max_seq_len:3, vocab_size:16,
    encoder_layers:1, decoder_layers:1, encoder_attention_heads:2, decoder_attention_heads:2,
    encoder_ffn_dim:16, decoder_ffn_dim:16}
  let model = await pg.models.WhisperAsync(config)
  let restored, phase = 'weights'
  try {
    const header = {}, payloads = []
    let payloadBytes = 0
    for (const b of model.bindings()) if (b.role === pg.Model.ROLE_PARAM) {
      const values = Float32Array.from({length:b.shape.reduce((a,v)=>a*v,1)},
        (_,i)=>b.name.includes('layer_norm.weight') ? 1 : ((i*7)%19-9)/64)
      await model.writeBufferAsync(b.name, values)
      // A Hugging Face checkpoint contains model weights, not Polygrad's
      // runtime sampling state exported by Model.exportWeights.
      if (b.name.startsWith('model.')) {
        header[b.name] = {dtype:'F32', shape:b.shape, data_offsets:[payloadBytes, payloadBytes+values.byteLength]}
        payloads.push(new Uint8Array(values.buffer)); payloadBytes += values.byteLength
      }
    }
    if (incremental) {
      const json = new TextEncoder().encode(JSON.stringify(header))
      const checkpoint = new Uint8Array(8+json.length+payloadBytes)
      new DataView(checkpoint.buffer).setBigUint64(0, BigInt(json.length), true)
      checkpoint.set(json,8)
      let offset=8+json.length
      for (const bytes of payloads) { checkpoint.set(bytes,offset); offset+=bytes.length }
      const imported = await pg.Model.fromHFAsync(JSON.stringify({...config, model_type:'whisper'}),
        [checkpoint], {maxSeqLen:3})
      await model.dispose(); model = imported
    }
    const features = Float32Array.from({length:32}, (_,i)=>(i-16)/32)
    const tokens = new Int32Array([1,5,7])
    phase = 'forward'
    const expected = (await model.forwardAsync({input_features:features, decoder_input_ids:tokens})).logits
    phase = 'encode'
    await model.callAsync('encode', {input_features:features})
    for (let pos=0;pos<3;pos++) {
      phase = `decode ${pos}`
      const got = await model.callAsync('decode', {tokens_decode:tokens.slice(pos,pos+1)}, {controls:{start_pos:pos}})
      assertClose(got.logits_decode, expected.slice(pos*16,(pos+1)*16), 3e-5)
    }
    phase = 'bounds'
    const cache = await model.readBufferAsync('model.decoder.layers.0.self_cache')
    let error
    try { await model.callAsync('prefill', {tokens_prefill:tokens}, {controls:{start_pos:7}}) }
    catch (e) { error=e }
    assert(error && /view bounds/.test(error.message), 'Whisper cache overflow must reject')
    assertClose(await model.readBufferAsync('model.decoder.layers.0.self_cache'), cache, 0)
    phase = 'round trip'
    restored = pg.Model.load(await model.saveAsync())
    assertClose(await restored.readBufferAsync('model.decoder.layers.0.self_cache'), new Float32Array(cache.length), 0)
    await restored.callAsync('encode', {input_features:features})
    phase = 'sample'
    const sample = await restored.callAsync('decode_sample', {tokens_decode:tokens.slice(0,1),
      'sampling.temperature':new Float32Array([0])}, {controls:{start_pos:0}})
    let best=0
    for(let i=1;i<16;i++) if(expected[i]>expected[best]) best=i
    assertClose(sample['sampling.decode_token'], [best], 0)
  } catch (error) {
    throw new Error(`Whisper ${phase}: ${error.stack || error.message}`)
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
}

async function checkTorchCheckpoint(pg) {
  for (const row of require('../../test/fixtures/hf_plan.json')) {
    if (row.error) {
      let error
      try { pg.Model.planHF(row.files, row.index) } catch (e) { error = e }
      assert(error && error.message.includes(row.error), `HF plan rejection: ${row.error}`)
    } else {
      assert(JSON.stringify(pg.Model.planHF(row.files, row.index)) === JSON.stringify(row.expected), 'shared HF plan')
    }
  }
  const f = torchFixture.model
  const bytes = Uint8Array.from(atob(f.archive), c => c.charCodeAt(0))
  const config = new TextEncoder().encode(JSON.stringify(f.config))
  const model = pg.Model.fromHF(config, [bytes], {maxSeqLen: 4})
  let restored, reference, streamed
  try {
    const header = {}, payload = []
    for (const t of f.tensors) {
      const start = payload.length
      payload.push(...t.hex.match(/../g).map(x => parseInt(x, 16)))
      header[t.name] = {dtype: 'F32', shape: t.shape, data_offsets: [start, payload.length]}
    }
    const encoded = new TextEncoder().encode(JSON.stringify(header))
    const safe = new Uint8Array(8 + encoded.length + payload.length)
    new DataView(safe.buffer).setUint32(0, encoded.length, true)
    safe.set(encoded, 8); safe.set(payload, 8 + encoded.length)
    reference = pg.Model.fromHF(config, [safe], {maxSeqLen: 4})
    streamed = await pg.Model.fromHFAsync(config, [safe], {maxSeqLen: 4})
    // GPT-2's builder transposes Conv1D weights in both formats. Compare the
    // canonical Model state, not the raw checkpoint orientation.
    for (const t of f.tensors) {
      const name = t.name.replace('transformer.', '')
      assertClose(await model.readBufferAsync(name), await reference.readBufferAsync(name), 0)
      assertClose(await streamed.readBufferAsync(name), await reference.readBufferAsync(name), 0)
    }
    const inputs = {x: new Int32Array([1, 2, 3, 4]), positions: new Int32Array([0, 1, 2, 3])}
    const expected = (await reference.forwardAsync(inputs)).output
    assertClose((await streamed.forwardAsync(inputs)).output, expected, 0)
    assertClose((await model.forwardAsync(inputs)).output, expected, 0)
    restored = pg.Model.load(await model.saveAsync())
    assertClose((await restored.forwardAsync(inputs)).output, expected, 0)
    for (const invalid of [bytes.slice(0, -1), bytes.slice(0, 30)]) {
      let error
      try { pg.Model.fromHF(config, [invalid], {maxSeqLen: 4}) } catch (e) { error = e }
      assert(error && error.message.includes('PyTorch checkpoint'), 'checkpoint rejection must preserve C error')
    }
    assertClose((await model.forwardAsync(inputs)).output, expected, 0)
  } finally {
    if (restored) await restored.dispose()
    if (reference) await reference.dispose()
    if (streamed) await streamed.dispose()
    await model.dispose()
  }
}

async function checkEmbeddingGemma2(pg, incremental = false) {
  for (const f of [embeddingGemma2Fixture, embeddingGemma2ImageFixture, embeddingGemma2AudioFixture]) {
    const weights = Uint8Array.from(atob(f.weights), c => c.charCodeAt(0))
    const config = new TextEncoder().encode(JSON.stringify(f.config))
    const options = {maxBatch: 2, maxSeqLen: f.config.max_seq_len || 6}
    const m = incremental ? await pg.Model.fromHFAsync(config, [weights], options) : pg.Model.fromHF(config, [weights], options)
    let restored
    try {
      restored = pg.Model.load(await m.saveAsync())
      for (const c of f.cases) {
        const raw = c.inputs || {input_ids:c.input_ids, attention_mask:c.attention_mask}
        const inputs = Object.fromEntries(Object.entries(raw).map(([k,v]) =>
          [k, ['pixel_values','input_features'].includes(k) ? Float32Array.from(v.flat(Infinity)) : Int32Array.from(v.flat(Infinity))]))
        for (const model of [m, restored]) {
          const result = await model.forwardAsync(inputs)
          assertClose(result.last_hidden_state, c.last_hidden_state.flat(2), 2e-5)
          assertClose(result.sentence_embedding, c.sentence_embedding.flat(), 2e-5)
          if (c.image_hidden_states) {
            const width=f.config.text_config.hidden_size, selected=[]
            for (let i=0;i<result.image_attention_mask.length;i++) {
              if(result.image_attention_mask[i]) selected.push(...result.image_hidden_states.slice(i*width,(i+1)*width))
            }
            assertClose(selected,c.image_hidden_states.flat(),2e-5)
          }
          if (c.audio_hidden_states) {
            const width=f.config.text_config.hidden_size, selected=[]
            for (let i=0;i<result.audio_attention_mask.length;i++) {
              if(result.audio_attention_mask[i]) selected.push(...result.audio_hidden_states.slice(i*width,(i+1)*width))
            }
            assertClose(selected,c.audio_hidden_states.flat(),2e-5)
          }
          for (const [label, token] of [['image', f.config.image_token_id], ['audio', f.config.audio_token_id]]) {
            if (!Number.isInteger(token) || !f.config[label === 'image' ? 'vision_config' : 'audio_config']) continue;
            for (const delta of [-1, 1]) {
              const bad = {...inputs, input_ids: inputs.input_ids.slice()}
              const at = bad.input_ids.findIndex(v => delta < 0 ? v === token : v !== token)
              bad.input_ids[at] = delta < 0 ? 1 : token
              let error
              try { await model.forwardAsync(bad) } catch (e) { error = e }
              assert(error && error.message.includes(label + ' features and token slots do not match'),
                     'invalid ' + label + ' slot count must reject: ' + error)
              assertClose(await model.readBufferAsync('input_ids'), inputs.input_ids, 0)
              assertClose((await model.forwardAsync(inputs)).sentence_embedding, result.sentence_embedding, 0)
            }
          }
        }
      }
    } finally {
      if (restored) await restored.dispose()
      await m.dispose()
    }
  }
  const config = {...embeddingGemma2AudioFixture.config, modalities: ['text']}
  delete config.audio_seq_len
  const weights = Uint8Array.from(atob(embeddingGemma2AudioFixture.weights), c => c.charCodeAt(0))
  const text = pg.Model.fromHF(new TextEncoder().encode(JSON.stringify(config)), [weights],
                             {maxBatch: 2, maxSeqLen: config.max_seq_len})
  let restored
  try {
    restored = pg.Model.load(await text.saveAsync())
    const ones = new Int32Array(2 * config.max_seq_len).fill(1)
    const inputs = {input_ids: ones, attention_mask: ones}
    const expected = await text.forwardAsync(inputs)
    assert(!('audio_hidden_states' in expected), 'text selection must omit the audio tower')
    assertClose((await restored.forwardAsync(inputs)).sentence_embedding, expected.sentence_embedding, 0)
  } finally {
    if (restored) await restored.dispose()
    await text.dispose()
  }
}

async function checkIntervalSum(createRuntime) {
  for (const kernels of [false,true]) {
    const pg=await createRuntime({kernels,logical:'always'})
    let model,restored
    try {
      const n=17,width=3,starts=[0,0,3,8,-5,17,2147483647,-2147483648],stops=[0,3,8,3,26,17,-2147483648,2147483647]
      const x=pg.Tensor.empty(n,width),lo=pg.Tensor.empty(8,1,1,{dtype:'int32'}),hi=pg.Tensor.empty(8,1,1,{dtype:'int32'})
      const i=pg.Tensor.arange(n,{dtype:'int32'}).reshape(1,n,1)
      // Existing C AND constructor, also used by separately compiled authors.
      const y=i.ge(lo)._binop(i.lt(hi),'AND').where(x.reshape(1,n,width),0).sum(1)
      const [dx]=y.sum().gradient(x)
      model=await pg.Model.fromTensors({inputs:{x,lo,hi},outputs:{y,dx}})
      const saved=await model.saveAsync()
      const values=Float32Array.from({length:n*width},(_,j)=>(j%13-6)/8)
      const expected=new Float32Array(8*width),gradient=new Float32Array(n*width)
      for(let s=0;s<8;s++)for(let row=0;row<n;row++)if(row>=starts[s]&&row<stops[s])for(let c=0;c<width;c++) {
        expected[s*width+c]+=values[row*width+c];gradient[row*width+c]++
      }
      const inputs={x:values,lo:Int32Array.from(starts),hi:Int32Array.from(stops)}
      for(let repeat=0;repeat<2;repeat++) {
        const got=await model.forwardAsync(inputs)
        assertClose(got.y,expected,0);assertClose(got.dx,gradient,0)
      }
      const program=new TextDecoder().decode(await model.exportProgramAsync())
      assert(program.includes('segment_sum')===kernels,'interval reduction provider selection')
      restored=pg.Model.load(saved)
      const got=await restored.forwardAsync(inputs)
      assertClose(got.y,expected,0);assertClose(got.dx,gradient,0)
    } finally {
      if(restored)await restored.dispose()
      if(model)await model.dispose()
      await pg.dispose()
    }
  }
}

async function checkPortableGradient(pg) {
  const x = new pg.Tensor(new Float32Array([1,2,3])).is_param_(false)
  const square = x.square(), loss = square.sum()
  const [grad] = loss.gradient(x), sum = grad.sum(), [second] = sum.gradient(x)
  let model, restored
  try {
    assert(x.grad == null, 'targeted gradient must not change .grad')
    model = await pg.Model.fromTensors({params:{x}, outputs:{gradient:grad, second}})
    restored = pg.Model.load(await model.saveAsync())
    for (const current of [model, restored]) for (const values of [[1,2,3], [-4,0,7]]) {
      await current.writeBufferAsync('x', new Float32Array(values))
      const result = await current.forwardAsync({})
      assertClose(result.gradient, values.map(x => 2*x), 0)
      assertClose(result.second, [2,2,2], 0)
    }
    const hidden = new pg.Tensor(new Float32Array([3,4,5]))
    const invalid = x.add(hidden)
    try {
      let error
      try { await pg.Model.fromTensors({params:{x}, outputs:{invalid}}) }
      catch (e) { error = e }
      assert(error && /unbound storage BUFFER/.test(error.message), `lost Model error: ${error}`)
    } finally { invalid.dispose(); hidden.dispose() }
  } finally {
    if (restored) await restored.dispose()
    if (model) await model.dispose()
    for (const t of [second,sum,grad,loss,square,x]) t.dispose()
  }
}

async function checkPackedGemmModel(pg, gpuTile = false, provider = null) {
  const rows = gpuTile ? 32 : 2, kdim = gpuTile ? 32 : 7, ncols = gpuTile ? 192 : 48
  const a = Float32Array.from({length:2*rows*kdim}, (_, i) => (i % 9 - 4) / 11)
  const b = Float32Array.from({length:kdim*ncols}, (_, i) => (i % 13 - 6) / 17)
  const x = pg.Tensor.empty([2, rows, kdim]), w = new pg.Tensor(b).reshape(kdim, ncols)
  await w.realize()
  const model = await pg.Model.fromCallableAsync(({x}) => x.add(1).permute(1, 0, 2).reshape(2*rows, kdim).dot(w), {inputs:{x}, params:{w}})
  let restored
  try {
    for (const scale of [1, -0.75]) {
      const weight = Float32Array.from(b, v => v * scale), expected = new Float32Array(2*rows*ncols)
      for (let m = 0; m < 2*rows; m++) for (let n = 0; n < ncols; n++) {
        let value = 0
        const row = (m % 2) * rows + Math.floor(m / 2)
        for (let k = 0; k < kdim; k++) value += Math.fround(a[row*kdim+k] + 1) * weight[k*ncols+n]
        expected[m*ncols+n] = value
      }
      await model.writeBufferAsync('w', weight)
      assertClose((await model.forwardAsync({x:a})).output, expected, 2e-5)
    }
    restored = pg.Model.load(await model.saveAsync())
    assertClose((await restored.forwardAsync({x:a})).output, (await model.forwardAsync({x:a})).output, 2e-5)
    if (provider) {
      // Bound exports contain the programs that actually ran, unlike portable
      // bundles, which intentionally preserve the generic authoring graph.
      const program = new TextDecoder().decode(await model.exportProgramAsync())
      assert(program.includes(provider), `expected ${provider} in executed program; generic fallback used`)
    }
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
    x.dispose(); w.dispose()
  }
}

async function checkWasmGemmNumerics(createRuntime, k, n) {
  if (k == null) {
    for (const [inner, cols] of [[768,8], [767,19], [17,3]])
      await checkWasmGemmNumerics(createRuntime, inner, cols)
    return
  }
  const rt = await createRuntime({kernels:true})
  let model, columns, restored, x, w, wc
  try {
    if (rt.core !== 'wasm' || rt.device === 'webgpu' || rt.device === 'interp') return
    const values = new Float32Array(k).fill(1)
    x = rt.Tensor.empty([1,k]); w = new rt.Tensor(new Float32Array(n*k)).reshape(n,k)
    wc = new rt.Tensor(new Float32Array(n*k)).reshape(k,n)
    await w.realizeAsync()
    await wc.realizeAsync()
    model = await rt.Model.fromCallableAsync(({x}) => x.dot(w.transpose()), {inputs:{x}, params:{w}})
    columns = await rt.Model.fromCallableAsync(({x}) => x.dot(wc), {inputs:{x}, params:{w:wc}})
    let seed = 0x35c12a97
    const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return ((seed >>> 0) % 65536 - 32768) / 32768 }
    for (const pattern of ['serial-exact','striped-exact','paired','random','dynamic']) {
      const weights = new Float32Array(n*k), columnWeights = new Float32Array(n*k)
      const expected = new Float32Array(n), serial = new Float32Array(n)
      for (let j=0;j<n;j++) {
        const sums=[0,0,0,0]; let reference=0, scale=0
        for (let r=0;r<k;r++) {
          const v = pattern==='serial-exact' ? ([2**25,-(2**25),1,0][r] || 0) :
            pattern==='striped-exact' ? ([2**25,1,-(2**25),0][r] || 0) :
            pattern==='paired' ? (r%2 ? -1024+2**-12 : 1024) :
            random() * (pattern==='dynamic' ? 2**(r%17-8) : 1)
          const p = weights[j*k+r] = Math.fround(v)
          columnWeights[r*n+j] = p
          serial[j] = Math.fround(serial[j]+p)
          reference += p; scale += Math.abs(p)
          sums[r%4] = Math.fround(sums[r%4]+p)
        }
        expected[j] = Math.fround(Math.fround(sums[0]+sums[2])+Math.fround(sums[1]+sums[3]))
        // Conditioning-aware error, not a promise to dominate serial FP32.
        // These dyadic reference sums are exact in binary64. Also pin the
        // actual operation order below so a permissive bound cannot hide drift.
        const u=2**-24, length=Math.ceil(k/4)+3, gamma=length*u/(1-length*u)
        assert(Math.abs(expected[j]-reference) <= gamma*scale, `striped error bound ${pattern}`)
        if (pattern==='random' || pattern==='dynamic')
          assert(Math.abs(expected[j]-reference) <= 1e-5 + 2e-6*Math.abs(reference), `ordinary GEMM accuracy ${pattern}`)
      }
      await model.writeBufferAsync('w', weights)
      await columns.writeBufferAsync('w', columnWeights)
      for (let repeat=0;repeat<3;repeat++) {
        const before=rt.stats().coreStats
        const result=(await model.forwardAsync({x:values})).output
        assertClose(result,expected,0)
        const after=rt.stats().coreStats
        // GEMM plus Model's output-slot copy: read each input once in the
        // schedule's estimate, then write/read/write the output values.
        const parts = n > 4 && n%4 ? 2 : 1
        assert(after.kernelCount-before.kernelCount===parts+1, 'unexpected Model GEMM kernel count')
        assert(after.globalMem-before.globalMem===(k*n+parts*k+3*n)*4, 'ordinary GEMM added packing traffic')
        assertClose((await columns.forwardAsync({x:values})).output,serial,0)
      }
    }
    const program = new TextDecoder().decode(await model.exportProgramAsync())
    assert(program.includes('wasm_gemm'), 'opt-in Wasm did not select UOp GEMM')
    assert(new TextDecoder().decode(await columns.exportProgramAsync()).includes('wasm_gemm'),
      'column-contiguous weights missed UOp GEMM')
    restored = rt.Model.load(await model.saveAsync())
    assertClose((await restored.forwardAsync({x:values})).output,(await model.forwardAsync({x:values})).output,0)
  } finally {
    if(restored)await restored.dispose(); if(model)await model.dispose(); if(columns)await columns.dispose()
    x?.dispose(); w?.dispose(); wc?.dispose(); await rt.dispose()
  }
  const disabled = await createRuntime({kernels:false})
  try {
    const a = disabled.Tensor.empty([1,32])
    const b = new disabled.Tensor(new Float32Array(8*32).fill(1)).reshape(8,32)
    await b.realizeAsync()
    const m = await disabled.Model.fromCallableAsync(({a})=>a.dot(b.transpose()),{inputs:{a},params:{b}})
    try {
      assertClose((await m.forwardAsync({a:new Float32Array(32).fill(1)})).output,new Float32Array(8).fill(32),0)
      assert(!new TextDecoder().decode(await m.exportProgramAsync()).includes('wasm_gemm'),'kernels:false ignored')
    } finally {await m.dispose();a.dispose();b.dispose()}
  } finally {await disabled.dispose()}
}

async function checkPortableGemmModel(createRuntime) {
  const rt = await createRuntime({kernels:true})
  try {
    await checkPackedGemmModel(rt)
    const strict = typeof process !== 'undefined' && process.env.POLY_REQUIRE_KERNELS === '1'
    const provider = rt.device === 'interp' ? null : rt.device === 'webgpu' ? 'webgpu_gemm' : rt.core === 'wasm' ? 'wasm_gemm' :
      strict ? 'avx2_gemm' : null
    await checkPackedGemmModel(rt, true, provider)
    assert(rt._core.ffi.poly_ctx_set_kernel_policy(rt._core.ctx, 0) === -1,
      'kernel policy changed after compilation')
    // More than one workgroup, transposed weights, then an incomplete tile
    // that must keep the generic path. Gradients use the same generic authoring graph.
    for (const [m,k,n] of [[32,32,64], [64,96,128], [32,48,64], [64,17,64], [8,31,48], [3,7,17],
      [1,128,64], [2,128,32], [5,64,40], [2,31,16]]) {
      const a=Float32Array.from({length:m*k},(_,i)=>(i%13-6)/32)
      const b=Float32Array.from({length:n*k},(_,i)=>(i%17-8)/32)
      const x=new rt.Tensor(a).reshape(m,k), w=new rt.Tensor(b).reshape(n,k).transpose()
      const y=x.dot(w), loss=y.sum(), expected=new Float32Array(m*n)
      for(let i=0;i<m;i++) for(let j=0;j<n;j++) for(let r=0;r<k;r++)
        expected[i*n+j]+=a[i*k+r]*b[j*k+r]
      try {
        assertClose(await y.toArrayAsync(),expected,2e-5)
        await loss.backward()
        const dx=x.grad, dw=w.grad
        try {
          const gx=new Float32Array(m*k), gw=new Float32Array(k*n)
          for(let i=0;i<m;i++) for(let r=0;r<k;r++) for(let j=0;j<n;j++) gx[i*k+r]+=b[j*k+r]
          for(let r=0;r<k;r++) for(let j=0;j<n;j++) for(let i=0;i<m;i++) gw[r*n+j]+=a[i*k+r]
          assertClose(await dx.toArrayAsync(),gx,2e-5)
          assertClose(await dw.toArrayAsync(),gw,2e-5)
        } finally {dx.dispose();dw.dispose()}
      } finally {loss.dispose();y.dispose();x.dispose();w.dispose()}
    }
  } finally { await rt.dispose() }
}

async function checkCpuAttentionModel(pg) {
  const scores = Float32Array.from({length:56}, (_, i) => i % 7 === 6 ? -Infinity : (i % 13 - 6) / 11)
  const values = Float32Array.from({length:112}, (_, i) => (i % 17 - 8) / 19)
  const x = pg.Tensor.empty([2, 4, 7]), v = new pg.Tensor(values).reshape(2, 7, 8)
  await v.realize()
  const model = await pg.Model.fromCallableAsync(({x}) => x.softmax(-1).dot(v), {inputs:{x}, params:{v}})
  let restored
  try {
    const expected = new Float32Array(64)
    for (let h = 0; h < 2; h++) for (let m = 0; m < 4; m++) {
      const weights = Array.from(scores.slice((h*4+m)*7, (h*4+m+1)*7), Math.exp)
      const sum = weights.reduce((a,b) => a+b, 0)
      for (let n = 0; n < 8; n++) for (let k = 0; k < 7; k++) expected[(h*4+m)*8+n] += weights[k] / sum * values[(h*7+k)*8+n]
    }
    for (let i = 0; i < 2; i++) assertClose((await model.forwardAsync({x:scores})).output, expected, 2e-5)
    restored = pg.Model.load(await model.saveAsync())
    assertClose((await restored.forwardAsync({x:scores})).output, expected, 2e-5)
  } finally {
    if (restored) await restored.dispose()
    await model.dispose(); x.dispose(); v.dispose()
  }
}

async function checkOnnxImport(pg) {
  const bytes = str => Uint8Array.from(typeof atob === 'function' ? atob(str) : Buffer.from(str, 'base64').toString('binary'), c => c.charCodeAt(0))
  async function forward(model, inputs, name) {
    const state = pg._core.Module && pg._core.Module.__polygradWebGpuState
    if (!state || name !== 'encoder') return model.forwardAsync(inputs)
    const queue = state.device.queue, submit = queue.submit
    let submissions = 0
    queue.submit = function(...args) { submissions++; return submit.apply(this, args) }
    try {
      const result = await model.forwardAsync(inputs)
      assert(submissions > 0, 'imported ONNX encoder submitted no WebGPU work')
      return result
    } finally { queue.submit = submit }
  }
  for (const item of onnxFixture.cases) {
    const source = bytes(item.onnx)
    const external = Object.fromEntries(Object.entries(item.external).map(([k,v]) => [k, bytes(v)]))
    const model = pg.Model.fromONNX(source, { dimensions: item.dimensions, externalData: external })
    let restored
    try {
      source.fill(0)
      for (const data of Object.values(external)) data.fill(0)
      const inputs = Object.fromEntries(Object.entries(item.inputs).map(([k,v]) => [k, new Float32Array(v.values)]))
      const first = await forward(model, inputs, item.name)
      for (const [name, value] of Object.entries(item.outputs)) assertClose(first[name], value.values, 2e-5)
      restored = pg.Model.load(await model.saveAsync())
      const result = await forward(restored, inputs, item.name)
      for (const [name, value] of Object.entries(item.outputs)) assertClose(result[name], value.values, 2e-5)
      const maps = model.bindings().filter(b => b.name.startsWith('%onnx_scatter_'))
      if (item.name.startsWith('scatter_grid_') || item.name === 'scatter_computed_budget' || item.name === 'scatter_dilated_conv')
        assert(maps.length === 0, 'ScatterND grid or computed-index budget must avoid source maps')
      if (item.name.startsWith('scatter_pair_')) {
        const constant = item.name.endsWith('_constant')
        assert(maps.length === (constant ? 1 : 0), 'ScatterND lowering selection')
        if (constant) {
          const row = onnxFixture.cases.find(c => c.name === item.name.replace('_constant', '_dynamic'))
          const fallback = pg.Model.fromONNX(bytes(row.onnx))
          try {
            const changed = Object.fromEntries(Object.entries(inputs).map(([k,v]) =>
              [k, Float32Array.from(v, x => -2*x)]))
            const expected = await fallback.forwardAsync({...changed,
              index_input: new Float32Array(row.inputs.index_input.values)})
            assertClose((await model.forwardAsync(changed)).y, expected.y, 0)
            assertClose((await restored.forwardAsync(changed)).y, expected.y, 0)
          } finally { await fallback.dispose() }
        }
      }
      if (['scatter_nd_add', 'scatter_nd_mul', 'scatter_nd_min', 'scatter_nd_max',
           'scatter_nd_batched_indices', 'scatter_nd_duplicate_overwrite'].includes(item.name))
        assert(maps.length === 0, 'ScatterND fallback must not freeze indices')
      assert(!(model instanceof pg.models.Transformer), 'ONNX imported as Transformer')
    } catch (error) {
      throw new Error(`ONNX fixture ${item.name}: ${error.message}`, {cause:error})
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
    }
  }
  // Closed vector/matrix carries must checkpoint without freezing named state.
  // Fixtures use py/tests/test_onnx.py:_loop_counter, with stop=3.
  for (const item of require('../../test/fixtures/onnx_loop_carries.json')) {
    const model = pg.Model.fromONNX(bytes(item.onnx))
    let restored
    try {
      restored = pg.Model.load(await model.saveAsync())
      const size = item.shape.reduce((a, b) => a * b, 1)
      for (const current of [model, restored]) {
        assertClose((await current.forwardAsync({})).y, new Int32Array(size).fill(3), 0)
        if (!item.literal) {
          await current.writeBufferAsync('counter0', new Int32Array(size).fill(10))
          await current.writeBufferAsync('one', new Int32Array([2]))
          assertClose((await current.forwardAsync({})).y, new Int32Array(size).fill(16), 0)
        }
      }
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
    }
  }
  let rejected = false
  try { pg.Model.fromONNX(new Uint8Array([0x80])) } catch (e) { rejected = /ONNX/.test(e.message) }
  assert(rejected, 'truncated ONNX accepted')
  rejected = false
  const external = onnxFixture.cases.find(item => item.name === 'external')
  try { pg.Model.fromONNX(bytes(external.onnx)) } catch (e) { rejected = /was not supplied/.test(e.message) }
  assert(rejected, 'missing external weights accepted')
}

const llamaFixture = require('../../test/fixtures/llama.json')
const componentFixture = require('../../test/fixtures/model_components.json')
const componentOracle = require('../../test/fixtures/model_components_expected.json')

async function checkCachedLlama(pg) {
  async function appendRestored(model, tokens) {
    const state = pg._core.Module && pg._core.Module.__polygradWebGpuState
    if (!state) return model.appendTokensAsync(tokens)
    const queue = state.device.queue, submit = queue.submit, wait = queue.onSubmittedWorkDone
    let submissions = 0, waits = 0
    queue.submit = function(...args) { submissions++; return submit.apply(this, args) }
    queue.onSubmittedWorkDone = function(...args) { waits++; return wait.apply(this, args) }
    try {
      const result = await model.appendTokensAsync(tokens)
      assert(submissions > 0, 'restored WebGPU append submitted no GPU work')
      assert(waits === 0, 'ordinary WebGPU dispatch waited for the entire GPU queue')
      return result
    } finally { queue.submit = submit; queue.onSubmittedWorkDone = wait }
  }
  for (const item of llamaFixture.cases) {
    const config = {...item.config, max_seq_len:5}
    const plain = await pg.models.LlamaAsync(config)
    pg.Tensor.manual_seed(0)
    const cached = await pg.models.LlamaAsync({...config, cache_capacity:5, prefill_chunk_size:4})
    let restored
    try {
      for (const [name, shape] of Object.entries(item.weights)) {
        const offset = Array.from(name).reduce((s,c)=>s+c.charCodeAt(0),0)
        const values = Float32Array.from({length:shape.reduce((a,b)=>a*b,1)},(_,i)=>
          (shape.length===1?1:0)+((i*7+offset)%23-11)*0.017)
        await plain.writeBufferAsync(name, values)
        await cached.writeBufferAsync(name, values)
      }
      assert(cached instanceof pg.Model && cached instanceof pg.models.Transformer, 'cached factory did not specialize')
      assert(typeof plain.appendTokens === 'undefined', 'generic Model exposes generation')
      const tokens = new Int32Array([1,4,7,2,9]), vocab = config.vocab_size
      const expected = (await plain.forwardAsync({tokens})).logits
      const initial = await cached.saveAsync()
      for (const n of [1,3,2,4]) {
        await cached.resetTransientAsync()
        const out = await cached.callAsync('prefill', {tokens_prefill: tokens.slice(0,n)},
          {controls: {start_pos:0}})
        assertClose(out.logits_prefill, expected.slice((n-1)*vocab,n*vocab), 3e-5)
      }
      for (const chunks of [[5], [1,3,1], [2,2,1], [1,1,1,1,1]]) {
        await cached.resetTransientAsync()
        let pos = 0
        for (const n of chunks) {
          const result = await cached.appendTokensAsync(tokens.slice(pos,pos+n))
          pos += n
          assert(cached.decodePosition === pos, 'incorrect committed decoder position')
          assertClose(result, expected.slice((pos-1)*vocab,pos*vocab), 3e-5)
        }
        let error
        try { await cached.appendTokensAsync(tokens.slice(0,1)) } catch (e) { error=e }
        assert(error && /capacity/.test(error.message), 'capacity overflow accepted')
      }
      const saved = await cached.saveAsync()
      assert(saved.length === initial.length && saved.every((x,i)=>x===initial[i]), 'cache history was exported')
      restored = pg.Model.load(saved)
      assert(typeof restored.appendTokens === 'undefined', 'generic load specialized implicitly')
      const resaved = await restored.saveAsync()
      assert(saved.length === resaved.length && saved.every((x,i)=>x===resaved[i]), 'generic load lost metadata')
      assert(pg.models.Transformer.fromModel(restored) === restored, 'specialization created a second owner')
      assert(restored.decodePosition === 0, 'imported decoder has stale position')
      assertClose(await appendRestored(restored, tokens.slice(0,2)), expected.slice(vocab,2*vocab), 3e-5)
      const before = await restored.readBufferAsync('model.layers.0.cache_kv')
      let overflow
      try {
        await restored.callAsync('prefill', {tokens_prefill:tokens.slice(0,3)},
          {controls:{start_pos:3}})
      } catch (e) { overflow = e }
      assert(overflow && /view bounds.*start_pos=3.*tokens_prefill\[1\]=3/.test(overflow.message),
        'combined position/width overflow must report its bound values')
      assertClose(await restored.readBufferAsync('model.layers.0.cache_kv'), before, 0)
      // A read must not perform deferred placement and invalidate a live decoder.
      await restored.readBufferAsync('model.layers.0.cache_kv')
      assert(restored.decodePosition === 2, 'readback changed restored decoder placement')
      assertClose(await restored.appendTokensAsync(tokens.slice(2)), expected.slice(-vocab), 3e-5)
      await restored.dispose()
      restored = pg.models.Transformer.load(saved)
      assert(typeof restored.reset === 'function' && typeof restored.resetAsync === 'function',
        'Transformer must expose reset in both frontend styles')
      await restored.resetAsync()
      assertClose(await appendRestored(restored, tokens.slice(0,2)), expected.slice(vocab,2*vocab), 3e-5)
      await restored.readBufferAsync('model.layers.0.cache_kv')
      assert(restored.decodePosition === 2, 'reset failed to establish restored placement')
      await cached.resetTransientAsync()
      await cached.appendTokensAsync(tokens)
      for (const prompt of [tokens, tokens.slice(0,3), new Int32Array([1,4,3]), new Int32Array([9])]) {
        await restored.resetTransientAsync()
        const reference = await restored.appendTokensAsync(prompt)
        assertClose(await cached.prefillTokensAsync(prompt), reference, 3e-5)
        assert(cached.decodePosition === prompt.length, 'prefix reuse cursor mismatch')
      }
      const cache = await cached.readBufferAsync('model.layers.0.cache_kv')
      cached.rewind(0)
      assertClose(await cached.readBufferAsync('model.layers.0.cache_kv'), cache, 0)
      let badRewind
      try { cached.rewind(1) } catch (error) { badRewind = error }
      assert(badRewind && /prefix/.test(badRewind.message), 'invalid rewind accepted')
      const prompt = new Int32Array([1,4]), generated = [], teacher = [1,4]
      for (let step = 0; step < 3; step++) {
        const padded = new Int32Array(5)
        padded.set(teacher)
        const values = (await plain.forwardAsync({tokens:padded})).logits.slice((teacher.length-1)*vocab,teacher.length*vocab)
        teacher.push(values.indexOf(Math.max(...values)))
      }
      await restored.resetTransientAsync()
      let retiredBaseline
      for await (const token of restored.generate(prompt, {temperature:0, maxTokens:99})) {
        if (generated.length === 2)
          assert(pg.stats().coreStats.memUsed <= retiredBaseline, 'decode retained dropped storage')
        generated.push(token)
        if (generated.length === 2) {
          retiredBaseline = pg.stats().coreStats.memUsed
          const scratch = pg.Tensor.empty([1 << 20])
          try {
            await scratch.toArrayAsync()
            assert(pg.stats().coreStats.memUsed >= (4 << 20), 'scratch storage was not allocated')
          } finally { await scratch.dispose() }
        }
      }
      assert(JSON.stringify(generated) === JSON.stringify(teacher.slice(2)), 'generated tokens differ from uncached teacher')
      assert(restored.decodePosition === 4, 'last generated token should not be consumed yet')
      await restored.dispose()
      restored = pg.models.Transformer.load(saved)
      // No read/save/reset before generation: those would hide missing deferred placement.
      const gpu = pg._core.Module && pg._core.Module.__polygradWebGpuState
      const queue = gpu && gpu.device.queue, submit = queue && queue.submit
      let submissions = 0
      if (queue) queue.submit = function(...args) { submissions++; return submit.apply(this,args) }
      try {
        const cold = []
        for await (const token of restored.generate(prompt, {maxTokens:1})) cold.push(token)
        assert(cold.length === 1 && cold[0] === teacher[2], 'cold restored generation mismatch')
        if (queue) assert(submissions > 0, 'cold restored generation submitted no WebGPU work')
      } finally { if (queue) queue.submit = submit }
      if (vocab === 11) {
        // Freshly loaded RNG starts at the checkpoint, not at a conversation reset.
        await restored.dispose()
        restored = pg.models.Transformer.load(initial)
        await restored.resetAsync()
        const draws = []
        for (let i = 0; i < 16; i++) {
          if (i === 8) await restored.resetAsync()
          const out = await restored.callAsync('sample', {
            'sampling.logits':Float32Array.from({length:11},(_,j)=>-1+j/5),
            'sampling.temperature':new Float32Array([0.7])})
          draws.push(out['sampling.token'][0])
        }
        assert(JSON.stringify(draws) === '[10,10,10,10,9,10,7,5,6,6,2,0,0,10,10,10]',
          'conversation reset must not rewind pinned Gumbel draws')
      }
    } finally {
      if (restored) await restored.dispose()
      await cached.dispose()
      await plain.dispose()
    }
  }
}

async function checkIntegerControls(pg) {
  const invalidPosition = pg.uop.variable('invalid_position', 0, 3)
  const invalidInput = pg.Tensor.empty([1]), target = pg.Tensor.empty([1])
  try {
    for (const usesControl of [false, true]) {
      let authorCalls = 0, model, error
      try {
        model = await pg.Model.fromCallableAsync(({x, pos}) => {
          authorCalls++
          if (!usesControl) return x.add(1)
          const scalar = new pg.Tensor(pos)
          try { return x.add(scalar) } finally { scalar.dispose() }
        }, {inputs:{x:invalidInput}, targets:{y:target}, controls:{pos:invalidPosition},
            loss:(out,{y})=>out.sub(y).square().mean()})
      } catch (e) { error=e }
      finally { if (model) await model.dispose() }
      assert(error && /training.*controls/.test(error.message), 'controlled training accepted')
      assert(authorCalls === 0, 'unsupported training invoked the author')
    }
    let model, error
    try {
      model = await pg.Model.fromCallableAsync(({x})=>x.add(1),
        {inputs:{x:invalidInput}, controls:{pos:invalidPosition}})
    } catch (e) { error=e }
    finally { if (model) await model.dispose() }
    assert(error && /control.*pos.*not used/.test(error.message), 'unused control accepted')
  } finally {
    await target.dispose(); await invalidInput.dispose(); invalidPosition.dispose()
  }
  const position = pg.uop.variable('model_position', 0, 11)
  const x = pg.Tensor.empty([1])
  let model, restored
  try {
    model = await pg.Model.fromCallableAsync(({x, position}) => {
      const scalar = new pg.Tensor(position)
      try { return x.add(scalar) } finally { scalar.dispose() }
    },
      {inputs:{x}, controls:{position}})
    restored = pg.Model.load(await model.saveAsync())
    for (const m of [model, restored]) {
      for (const p of [0, 5, 11, 2]) {
        const out = await m.callAsync('forward', {x:new Float32Array([3])}, {controls:{position:p}})
        assertClose(out.output, [3+p], 0)
      }
      const input = new pg.Tensor(new Float32Array([3]))
      let result
      try {
        result = (await m.callAsync('forward', {x:input}, {controls:{position:5}})).output
        await m.callAsync('forward', {x:new Float32Array([9])}, {controls:{position:2}})
        assertClose(await result.toArrayAsync(), [8], 0)
      } finally {
        if (result) await result.dispose()
        await input.dispose()
      }
      for (const controls of [{}, {unknown:1}, {position:-1}, {position:12}, {position:1.5}]) {
        let error
        try { await m.callAsync('forward', {x:new Float32Array([9])}, {controls}) } catch (e) { error=e }
        assert(error && /control/.test(error.message), 'invalid control accepted')
      }
    }
  } finally {
    if (restored) await restored.dispose()
    if (model) await model.dispose()
    await x.dispose()
    position.dispose()
  }
  const offset = pg.uop.variable('read_position', 0, 7), width = pg.uop.constant(2)
  const values = new pg.Tensor(new Float32Array([0,1,2,3,4,5,6,7]))
  const readInput = pg.Tensor.empty([2])
  let reader, readerCopy
  try {
    await values.realizeAsync()
    reader = await pg.Model.fromCallableAsync(({x, p}) => {
      // Tensor.shrink currently takes static bounds in JS. Use its existing
      // symbolic UOp interface to exercise Model admission on both JS cores.
      const roots = [values.uopLogical, values.uopPhysical]
      const views = roots.map(root => pg._core.ffi.poly_uop_shrink_symbolic(
        root.ctx, root.raw, [p.raw], [width.raw], 1))
      const view = values._makeResultFromCore(values._coreCreateWithRoots(views[0], views[1], 0))
      try { return x.mul(view) } finally { view.dispose(); roots.forEach(root => root.dispose()) }
    }, {inputs:{x:readInput}, params:{buf:values}, controls:{p:offset}})
    readerCopy = pg.Model.load(await reader.saveAsync())
    for (const m of [reader, readerCopy]) {
      let error
      try {
        await m.callAsync('forward', {x:new Float32Array([1,1])}, {controls:{p:7}})
      } catch (e) { error=e }
      assert(error && /view bounds.*p=7/.test(error.message), 'out-of-bounds read accepted')
      assertClose((await m.callAsync('forward', {x:new Float32Array([1,1])}, {controls:{p:6}})).output, [6,7], 0)
    }
  } finally {
    if (readerCopy) await readerCopy.dispose()
    if (reader) await reader.dispose()
    await readInput.dispose(); await values.dispose(); width.dispose(); offset.dispose()
  }
  const p = pg.uop.variable('local_position', 0, 4)
  const input = pg.Tensor.empty([1]), scalar = new pg.Tensor(p), plain = input.add(1), shifted = input.add(scalar)
  let local, imported
  try {
    local = await pg.Model.fromTensors({inputs:{x:input}, outputs:{plain,shifted}, controls:{position:p},
      entrypoints:[{name:'plain', inputs:['x'], outputs:['plain'], controls:{}},
                   {name:'shift', inputs:['x'], outputs:['shifted']}]})
    imported = pg.Model.load(await local.saveAsync())
    for (const m of [local, imported]) {
      assertClose((await m.callAsync('plain', {x:new Float32Array([2])})).plain, [3], 0)
      assertClose((await m.callAsync('shift', {x:new Float32Array([2])}, {controls:{position:3}})).shifted, [5], 0)
    }
  } finally {
    if (imported) await imported.dispose()
    if (local) await local.dispose()
    await shifted.dispose(); await plain.dispose(); await scalar.dispose(); await input.dispose(); p.dispose()
  }
}

async function checkBoundedComponents(pg) {
  const model = await pg.models.GraphAsync(componentFixture)
  let restored
  try {
    await model.writeBufferAsync('nodes.embedding.weight', new Float32Array(componentOracle.table.flat()))
    await model.writeBufferAsync('nodes.head.weight', new Float32Array(componentOracle.linear.flat()))
    for (const batch of [3, 1]) {
      const tokens = Int32Array.from({length:batch*3}, (_,i)=>i%4)
      const result = await model.forwardAsync({tokens})
      const expected = componentOracle.cases.find(c=>c.batch===batch)
      assertClose(result.prediction, expected.prediction.flat(2), 2e-5)
      assertClose(result.mean, [expected.mean], 2e-5)
    }
    const bytes = await model.saveAsync()
    restored = pg.Model.load(bytes)
    const saved = await restored.saveAsync()
    assert(saved.length===bytes.length && saved.every((b,i)=>b===bytes[i]), 'component round trip is not canonical')
    assertClose((await restored.forwardAsync({tokens:new Int32Array([0,1,2])})).prediction,
      componentOracle.cases[0].prediction.flat(2), 2e-5)
    let error
    try { await model.forwardAsync({tokens:new Int32Array(12)}) } catch (e) { error=e }
    assert(error && /bound|extent/.test(error.message), 'out-of-bound component input was accepted')
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
  const mean = await pg.models.SequentialAsync({
    input:{name:'x',dtype:'int32',shape:[{name:'n',min:1,max:4},2]},
    layers:[{name:'avg',type:'mean'}],output:'y'
  })
  try {
    for (const rows of [4,1,3]) {
      const x = Int32Array.from({length:rows*2},(_,i)=>i)
      assertClose((await mean.forwardAsync({x})).y, [(rows*2-1)/2], 1e-6)
    }
  } finally { await mean.dispose() }
}

async function checkModelContractErrors(pg) {
  const model = pg.models.MLP({layers:[2,1]})
  let cause, snapshot
  try {
    assert(model.lastError() === null, 'new Model has stale diagnostics')
    let message = ''
    try { await model.forwardAsync({x:new Int32Array([1,2])}) } catch (e) { message = e.message }
    assert(/x.*expected float32.*int32/.test(message), `dtype diagnostic: ${message}`)
    const first = model.lastError()
    assert(first instanceof Error && first.code && first.phase && first.diagnostic.operation_id, 'lost Model error')
    snapshot = JSON.stringify(first.diagnostic)
    first.diagnostic.message = ''
    cause = model.lastError()
    assert(cause.message === message && JSON.stringify(cause.diagnostic) === snapshot, 'shared diagnostic record')
    message = ''
    try { await model.trainStepAsync({x:new Float32Array([1,2])}) } catch (e) { message = e.message }
    assert(/objective/.test(message), `objective diagnostic: ${message}`)
    await model.forwardAsync({x:new Float32Array([1,2])})
    assert(model.lastError() === null, 'successful call kept a stale error')
    const bytes = await model.saveAsync({includeOptimizer:false})
    const imported = pg.Model.load(bytes)
    try {
      const saved = await imported.saveAsync({includeOptimizer:false})
      assert(saved.length === bytes.length && saved.every((b,i)=>b===bytes[i]), 'noncanonical round trip')
    } finally { await imported.dispose() }
  } finally { await model.dispose() }
  assert(JSON.stringify(cause.diagnostic) === snapshot, 'snapshot changed after disposal')
  let disposed = false
  try { model.lastError() } catch (e) { disposed = /disposed/.test(e.message) }
  assert(disposed, 'queried a disposed Model')
}

async function checkFamilyRegistry(pg) {
  const types = Object.fromEntries(pg.models.list().map(type => [type.name, type]))
  assert(types.GPT2.constructible && types.GPT2.hf && types.GPT2.gguf, 'GPT2 capabilities')
  assert(types.Llama.hf && !types.Llama.gguf, 'Llama capabilities')
  assert(types.Qwen3.gguf && !types.Qwen3.hf && !types.Qwen3.constructible, 'Qwen3 capabilities')
  let importMessage = ''
  try { pg.models.Qwen3({}) } catch (e) { importMessage = e.message }
  assert(/Qwen3 is import-only; use Model.fromGGUF/.test(importMessage), importMessage)
  importMessage = ''
  try { await pg.models.Qwen3Async({}) } catch (e) { importMessage = e.message }
  assert(/Qwen3 is import-only; use Model.fromGGUF/.test(importMessage), importMessage)
  const configs = {MLP:{layers:[2,1]}, TabM:{layers:[2,1],n_ensemble:2},
    NAM:{n_features:2,hidden_sizes:[2]}, GPT2:{vocab_size:8,n_embd:4,n_head:2,n_layer:1,n_positions:2},
    DistilGPT2:{vocab_size:8,n_embd:4,n_head:2,n_positions:2}}
  for (const [family, config] of Object.entries(configs)) {
    assert(typeof pg.models[family] === 'function', `missing ${family}`)
    const tagged = {format:'poly.modeldef@1',type:family.toLowerCase(),...config}
    const model = pg.device === 'webgpu' ? await pg.models[family+'Async'](tagged) : new pg.Model(tagged)
    try {
      assert(model.bindings().length > 0, `empty ${family}`)
      if (family === 'DistilGPT2') {
        const explicit = await pg.models.GPT2Async({...config,n_layer:6})
        try {
          assert(model.paramCount === 76 && explicit.paramCount === 76, 'six-block preset')
          for (let i = 0; i < model.paramCount; i++) {
            const name = model.paramName(i)
            const count = model.paramShape(i).reduce((a,b)=>a*b,1)
            const values = Float32Array.from({length:count},(_,j)=>(j%11-5)/16)
            await model.writeBufferAsync(name,values)
            await explicit.writeBufferAsync(name,values)
          }
          const a = await model.saveAsync(), b = await explicit.saveAsync()
          assert(a.length === b.length && a.every((v,i)=>v===b[i]), 'preset changed bundle bytes')
          const inputs = {x:new Int32Array([1,2]),positions:new Int32Array([0,1])}
          assertClose((await model.forwardAsync(inputs)).output,
            (await explicit.forwardAsync(inputs)).output,0)
        } finally { await explicit.dispose() }
      }
    }
    finally { await model.dispose() }
  }
  let message = ''
  try { await pg.models.TabMAsync({layers:[2,1],n_ensemble:0}) } catch(e) { message=e.message }
  assert(/n_ensemble/.test(message), `missing factory diagnostic: ${message}`)
}

async function checkQwenRotaryState(pg) {
  const fixture = require('../../test/fixtures/qwen3.json')
  const bytes = Uint8Array.from(atob(fixture.gguf), c => c.charCodeAt(0))
  const model = pg.Model.fromGGUF(bytes, { maxSeqLen: 4 })
  let restored
  try {
    assert(JSON.stringify(model.entrypoints()[0].inputs) === '["x"]', 'Qwen accepts only tokens')
    for (const name of ['rope_cos', 'rope_sin']) {
      const binding = model.bindings().find(b => b.name === name)
      assert(binding && binding.role === pg.Model.ROLE_AUX && !binding.trainable, `${name} must be AUX`)
      assert(JSON.stringify(binding.shape) === '[1,1,4,4]', `${name} broadcast shape`)
      assertClose(await model.readBufferAsync(name), fixture[name].flat(), 2e-7)
    }
    const bundle = await model.saveAsync()
    let loadError = ''
    try { pg.models.Transformer.load(bundle).dispose() }
    catch (error) { loadError = error.message }
    assert(/Transformer/.test(loadError), 'uncached bundle accepted as Transformer')
    assert(pg._activeAsync === 0, 'failed bundle adoption left asynchronous cleanup behind')
    restored = pg.Model.load(bundle)
    const saved = await restored.saveAsync()
    assert(bundle.length === saved.length && bundle.every((v, i) => v === saved[i]), 'Qwen canonical round trip')
    const x = new Int32Array(fixture.tokens.flat())
    for (const current of [model, restored]) {
      assert(JSON.stringify(current.entrypoints()[0].inputs) === '["x"]', 'round trip preserves signature')
      assertClose((await current.forwardAsync({ x })).output, fixture.logits.flat(2), 3e-5)
    }
    const before = await model.readBufferAsync('rope_cos')
    await restored.writeBufferAsync('rope_cos', new Float32Array(before.length))
    assertClose(await model.readBufferAsync('rope_cos'), before, 0)
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
  const cached = pg.models.Transformer.fromGGUF(bytes,
    { maxSeqLen: 4, cacheCapacity: 4, prefillChunkSize: 2 })
  assert(cached instanceof pg.models.Transformer, 'GGUF loader did not specialize')
  let loaded
  try {
    const tokens = new Int32Array(fixture.tokens.flat())
    for (let i = 0; i < tokens.length; i++)
      assertClose(await cached.appendTokensAsync(tokens.slice(i, i + 1)), fixture.logits[0][i], 3e-5)
    let message = ''
    try { await cached.appendTokensAsync(tokens.slice(0, 1)) } catch (error) { message = error.message }
    assert(/capacity/.test(message), message)
    loaded = pg.models.Transformer.load(await cached.saveAsync())
    assert(loaded.decodePosition === 0, 'import starts with an empty cache')
    assertClose(await loaded.prefillTokensAsync(tokens), fixture.logits[0][3], 3e-5)
  } finally {
    if (loaded) await loaded.dispose()
    await cached.dispose()
  }
  let adoptionError = ''
  try { pg.models.Transformer.fromGGUF(bytes).dispose() }
  catch (error) { adoptionError = error.message }
  assert(/Transformer/.test(adoptionError), 'uncached GGUF accepted as Transformer')
  assert(pg._activeAsync === 0, 'failed adoption left asynchronous cleanup behind')
  for (const opts of [{cacheCapacity: -1}, {cacheCapacity: 4, prefillChunkSize: 5},
                      {prefillChunkSize: 2}, {cacheCapacity: 4, maxBatch: 2}]) {
    let message = ''
    try { pg.Model.fromGGUF(bytes, opts).dispose() } catch (error) { message = error.message }
    assert(/cache|prefill/.test(message), message)
  }
}

async function checkVisionModels(pg, incremental = false) {
  for (const packed of require('../../test/fixtures/vision.json').cases) {
    const item = await require('./vision_fixture').expandVisionCase(packed)
    const weights = item.weights
    const config = new TextEncoder().encode(JSON.stringify(item.config))
    const model = incremental ? await pg.Model.fromHFAsync(config, [weights], {maxBatch:2}) : pg.Model.fromHF(config, [weights], {maxBatch:2})
    let restored
    try {
      const inputs = Object.fromEntries(Object.entries(item.inputs).map(([k,v]) =>
        [k, k === 'input_ids' ? new Int32Array(v.flat(Infinity)) : new Float32Array(v.flat(Infinity))]))
      const outputs = await model.forwardAsync(inputs)
      for (const [k,v] of Object.entries(item.outputs)) assertClose(outputs[k], v.flat(Infinity), 1e-4)
      const bundle = await model.saveAsync()
      restored = pg.Model.load(bundle)
      const saved = await restored.saveAsync()
      assert(bundle.length === saved.length && bundle.every((v,i) => v === saved[i]), `${item.name} canonical bundle`)
      const roundtrip = await restored.forwardAsync(inputs)
      for (const [k,v] of Object.entries(item.outputs)) assertClose(roundtrip[k], v.flat(Infinity), 1e-4)
      if (item.name === 'CLIP') {
        assertClose((await model.callAsync('encode_image', {pixel_values:inputs.pixel_values})).image_embeds, outputs.image_embeds, 1e-5)
        assertClose((await model.callAsync('encode_text', {input_ids:inputs.input_ids})).text_embeds, outputs.text_embeds, 1e-5)
        for (const name of ['visual_projection.weight', 'text_projection.weight']) {
          const values = await model.readBufferAsync(name)
          await model.writeBufferAsync(name, new Float32Array(values.length))
        }
        for (const values of Object.values(await model.forwardAsync(inputs))) {
          assert(Array.from(values).every(v => v === 0), 'CLIP zero projection must normalize to finite zeros')
        }
      }
    } finally {
      if (restored) await restored.dispose()
      await model.dispose()
    }
  }
}

async function checkLlamaFamily(pg) {
  const gpu = pg.device === 'webgpu'
  for (const item of llamaFixture.cases) {
    const model = gpu ? await pg.models.LlamaAsync(item.config) : pg.models.Llama(item.config)
    let restored, imported
    try {
      for (const invoke of [() => model.forwardAsync({tokens:new Int32Array(item.tokens)}),
        () => model.saveAsync(), () => model.exportWeightsAsync(), () => model.exportIR()]) {
        let message = ''
        try { await invoke() } catch (e) { message = e.message }
        assert(/weight.*not initialized/.test(message), `unloaded Llama: ${message}`)
      }
      const header = {}, parts = []
      let offsetBytes = 0
      for (const [name, shape] of Object.entries(item.weights)) {
        const offset = Array.from(name).reduce((s,c)=>s+c.charCodeAt(0),0)
        const values = Float32Array.from({length:shape.reduce((a,b)=>a*b,1)},(_,i)=>
          (shape.length===1?1:0)+((i*7+offset)%23-11)*0.017)
        await model.writeBufferAsync(name, values)
        header[name] = {dtype:'F32',shape,data_offsets:[offsetBytes,offsetBytes+values.byteLength]}
        parts.push(new Uint8Array(values.buffer))
        offsetBytes += values.byteLength
      }
      // The real TinyStories safetensors retains the head, not the embedding.
      if (item.config.tie_word_embeddings) {
        header['lm_head.weight'] = header['model.embed_tokens.weight']
        delete header['model.embed_tokens.weight']
      }
      const headerBytes = new TextEncoder().encode(JSON.stringify(header))
      const checkpoint = new Uint8Array(8+headerBytes.length+offsetBytes)
      new DataView(checkpoint.buffer).setBigUint64(0,BigInt(headerBytes.length),true)
      checkpoint.set(headerBytes,8)
      offsetBytes = 8+headerBytes.length
      for (const part of parts) { checkpoint.set(part,offsetBytes); offsetBytes += part.length }
      imported = pg.Model.fromHF(new TextEncoder().encode(JSON.stringify(item.config)),[checkpoint],{maxSeqLen:3})
      assertClose(await model.readBufferAsync('freqs_cos'),item.freqs_cos,2e-6)
      assertClose(await model.readBufferAsync('freqs_sin'),item.freqs_sin,2e-6)
      const tokens = new Int32Array([1,4,2])
      const first = (await model.forwardAsync({tokens})).logits
      assertClose(first,item.logits,2e-5)
      assertClose((await imported.forwardAsync({tokens})).logits,item.logits,2e-5)
      const changed = (await model.forwardAsync({tokens:new Int32Array([1,4,7])})).logits
      assertClose(changed.slice(0,22),first.slice(0,22),2e-6)
      restored = pg.Model.load(await model.saveAsync({includeOptimizer:false}))
      assertClose((await restored.forwardAsync({tokens})).logits,item.logits,2e-5)
      const name = 'model.embed_tokens.weight', before = await model.readBufferAsync(name)
      await restored.writeBufferAsync(name,new Float32Array(before.length))
      assertClose(await model.readBufferAsync(name),before,0)
      if (item.config.tie_word_embeddings)
        assertClose(await restored.readBufferAsync('lm_head.weight'),new Float32Array(before.length),0)
    } finally {
      if (restored) await restored.dispose()
      if (imported) await imported.dispose()
      await model.dispose()
    }
  }
}

const compositionFixture = require('../../test/fixtures/model_definition.json')
const quantizedFixture = require('../../test/fixtures/gguf_quantized_blocks.json')

async function checkModelCheckpointReplacement(pg) {
  const model = pg.models.MLP({layers:[2,1],loss:'none',seed:3})
  try {
    const name = 'layers.0.weight'
    const original = await model.readBufferAsync(name)
    const weights = await model.exportWeightsAsync()
    await model.writeBufferAsync(name, new Float32Array(original.length))
    if (pg.device === 'webgpu') {
      let rejected = false
      try { model.importWeights(weights) } catch (e) { rejected = /Async/.test(e.message) }
      assert(rejected, 'synchronous GPU replacement must reject before entering Wasm')
    }
    const pending = model.importWeightsAsync(weights)
    weights.fill(0) // Queued imports own their input bytes.
    await pending
    assertClose(await model.readBufferAsync(name), original, 0)
    let rejected = false
    try { await model.importWeightsAsync(new Uint8Array([1,2,3])) } catch (_) { rejected = true }
    assert(rejected, 'malformed checkpoint must reject')
    assertClose(await model.readBufferAsync(name), original, 0)
  } finally { await model.dispose() }
}

async function checkPersistentCheckpointReplacement(pg) {
  function checkpoint(rows) {
    const header = {}, parts = []
    let length = 0
    for (const [name, dtype, shape, data] of rows) {
      const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
      header[name] = {dtype, shape, data_offsets:[length, length+bytes.length]}
      length += bytes.length; parts.push(bytes)
    }
    const json = new TextEncoder().encode(JSON.stringify(header))
    const result = new Uint8Array(8+json.length+length)
    new DataView(result.buffer).setUint32(0,json.length,true)
    result.set(json,8)
    let offset = 8+json.length
    for (const bytes of parts) { result.set(bytes,offset); offset += bytes.length }
    return result
  }
  const config = {inputs:{x:{shape:[1],dtype:'float32'}},
    state:{offset:{shape:[1],dtype:'float32'},bias:{shape:[1],dtype:'float32'}},
    nodes:[{name:'shifted',type:'add',inputs:['x','offset']},
      {name:'result',type:'add',inputs:['shifted','bias']}], outputs:{y:'result'}}
  const model = await pg.models.GraphAsync(config)
  const bias = ['bias','F32',[1],new Float32Array([3])]
  const offset = ['offset','F32',[1],new Float32Array([7])]
  const invalid = [
    [[bias], "missing required tensor 'offset'"],
    [[bias,offset,['typo','F32',[1],new Float32Array([9])]], "unknown checkpoint tensor 'typo'"],
    [[bias,['offset','F64',[1],new Float64Array([7])]], "tensor 'offset' has incompatible dtype or shape"],
    [[bias,['offset','F32',[1,1],new Float32Array([7])]], "tensor 'offset' has incompatible dtype or shape"],
  ]
  const complete = checkpoint([bias,offset])
  let restored
  try {
    const methods = pg.device === 'webgpu' ? ['importWeightsAsync'] : ['importWeights','importWeightsAsync']
    for (const method of methods) {
      await model.writeBufferAsync('offset',new Float32Array([5]))
      await model.writeBufferAsync('bias',new Float32Array([2]))
      for (const [rows,message] of invalid) {
        let error
        try { await model[method](checkpoint(rows)) } catch (e) { error = e }
        assert(error && error.message.includes(message), `checkpoint rejection: ${error && error.message}`)
        assertClose((await model.forwardAsync({x:new Float32Array([1])})).y,[8],0)
      }
      await model[method](complete)
      assertClose((await model.forwardAsync({x:new Float32Array([1])})).y,[11],0)
    }
    restored = pg.Model.load(await model.saveAsync())
    assertClose((await restored.forwardAsync({x:new Float32Array([1])})).y,[11],0)
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
}

async function checkModelStatefulCapture(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const net = {bn:new pg.nn.BatchNorm(2), forward({x}) { return {prediction:this.bn.call(x)} }}
  const mode = pg.Tensor.training
  const opts = {inputs:{x:pg.Tensor.empty([2,2])},targets:{y:pg.Tensor.empty([2,2])},
    loss:(out,{y})=>out.prediction.sub(y).square().mean()}
  const model = gpu ? await pg.Model.fromCallableAsync(net,opts) : new pg.Model(net,opts)
  let restored
  try {
    assert(pg.Tensor.training === mode,'capture changed authoring mode')
    assertClose(await model.readBufferAsync('bn.runningMean'),[0,0],0)
    assert(Number((await model.readBufferAsync('bn.numBatchesTracked'))[0])===0)
    model.setOptimizer('sgd',0.01)
    const x = new Float32Array([1,2,3,6]), y = new Float32Array(4)
    await model.trainStepAsync({x,y})
    assertClose(await model.readBufferAsync('bn.runningMean'),[0.2,0.4],1e-6)
    assertClose(await model.readBufferAsync('bn.runningVar'),[1.1,1.7],1e-6)
    assert(Number((await model.readBufferAsync('bn.numBatchesTracked'))[0])===1)
    assertClose(await net.bn.runningMean.toArrayAsync(),[0,0],0)
    const weight = await model.readBufferAsync('bn.weight'), bias = await model.readBufferAsync('bn.bias')
    const expected = Array.from(x,(v,i)=>(v-[0.2,0.4][i%2])/Math.sqrt([1.1,1.7][i%2]+1e-5)*weight[i%2]+bias[i%2])
    assertClose((await model.forwardAsync({x})).prediction,expected,1e-5)
    assert(Number((await model.readBufferAsync('bn.numBatchesTracked'))[0])===1)
    restored = pg.Model.load(await model.saveAsync())
    restored.setOptimizer('sgd',0.01)
    const a = await model.trainStepAsync({x,y:x}), b = await restored.trainStepAsync({x,y:x})
    assert(Math.abs(a-b)<1e-5,'restored training diverged')
    assert(Number((await restored.readBufferAsync('bn.numBatchesTracked'))[0])===2)
  } finally {
    if(restored) await restored.dispose()
    await model.dispose()
    for(const tensor of Object.values(net.bn)) if(tensor && tensor.dispose) await tensor.dispose()
    for(const tensor of [...Object.values(opts.inputs),...Object.values(opts.targets)]) await tensor.dispose()
  }
}

async function checkModelCaptureRng(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  pg.Tensor.manual_seed(123)
  const controlTensor = pg.Tensor.rand(16)
  const control = await controlTensor.toArrayAsync()
  await controlTensor.dispose()
  pg.Tensor.manual_seed(123)
  const weight = new pg.Tensor([1.0], {dtype:'float32'}), input = pg.Tensor.empty(16), target = pg.Tensor.empty(16)
  const opts = {inputs:{x:input},targets:{y:target},params:{weight,alias:weight},loss:(out,{y})=>out.sub(y).square().mean()}
  const author = ({x})=>x.mul(weight).dropout(0.5)
  const model = gpu ? await pg.Model.fromCallableAsync(author,opts) : new pg.Model(author,opts)
  let restored, sibling, roundtripped
  try {
    const after = pg.Tensor.rand(16)
    try { assertClose(await after.toArrayAsync(),control,0) } finally { await after.dispose() }
    const counters = Array.from({length:model.bufCount},(_,i)=>model.bufName(i))
      .filter(name=>name.startsWith('__rng.') && name.endsWith('.counter'))
    assert(counters.length===1,'capture must own one RNG counter')
    const counter = counters[0]
    assertClose(await model.readBufferAsync(counter),[0,0],0)
    model.setOptimizer('sgd',0.01)
    const x = new Float32Array(16).fill(1), y = new Float32Array(16)
    await model.trainStepAsync({x,y})
    const state = await model.readBufferAsync(counter)
    assert(state.some(v=>v!==0),'training did not advance RNG')
    await model.forwardAsync({x})
    assertClose(await model.readBufferAsync(counter),state,0)
    const bytes = await model.saveAsync()
    restored = pg.Model.load(bytes)
    sibling = pg.Model.load(bytes)
    roundtripped = pg.Model.load(await restored.saveAsync())
    const siblingWeight = await sibling.readBufferAsync('weight')
    for (const copy of [restored,roundtripped]) copy.setOptimizer('sgd',0.01)
    for(let i=0;i<2;i++) {
      const a=await model.trainStepAsync({x,y})
      for (const copy of [restored,roundtripped]) {
        const b=await copy.trainStepAsync({x,y})
        assert(Math.abs(a-b)<1e-5,'checkpoint changed RNG continuation')
        assertClose(await model.readBufferAsync(counter),await copy.readBufferAsync(counter),0)
        assertClose(await model.readBufferAsync('weight'),await copy.readBufferAsync('weight'),0)
        assertClose(await copy.readBufferAsync('alias'),await copy.readBufferAsync('weight'),0)
      }
      assertClose(await sibling.readBufferAsync(counter),state,0)
      assertClose(await sibling.readBufferAsync('weight'),siblingWeight,0)
    }
    await restored.writeBufferAsync('alias',new Float32Array([71]))
    assertClose(await restored.readBufferAsync('weight'),[71],0)
    assertClose(await sibling.readBufferAsync('weight'),siblingWeight,0)
    await restored.dispose()
    pg.clearScheduleCache(); pg.collect()
    assertClose(await sibling.readBufferAsync(counter),state,0)
    assertClose((await sibling.forwardAsync({x})).output,Array(16).fill(siblingWeight[0]),0)
  } finally {
    if(roundtripped) await roundtripped.dispose()
    if(sibling) await sibling.dispose()
    if(restored) await restored.dispose()
    await model.dispose()
    for(const tensor of [weight,input,target]) await tensor.dispose()
  }
}

async function checkModelCaptureFailure(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const x = pg.Tensor.empty(1), state = new pg.Tensor([0.0]).is_param_(false)
  const options = {inputs:{x},params:{state}}
  const mode = pg.Tensor.training
  const attempt = async author => {
    let model
    try {
      model = gpu ? await pg.Model.fromCallableAsync(author,options) : new pg.Model(author,options)
      return false
    } catch { return true }
    finally { if(model) await model.dispose() }
  }
  try {
    assert(await attempt(({x})=>{ state.assign(state.add(1)); throw new Error('author failed') }))
    assert(pg.Tensor.training===mode)
    assertClose(await state.toArrayAsync(),[0],0)
    state.is_param_(true)
    assert(await attempt(({x})=>{state.assign(state.add(1)); return x}), 'parameter assignment escaped capture')
    assertClose(await state.toArrayAsync(),[0],0)
    state.is_param_(false)
    let pending
    const rejected = await attempt(({x})=>{
      pending = state.toArrayAsync().catch(()=>{})
      return x
    })
    await pending
    assert(rejected,'capture allowed asynchronous execution to escape its scope')
  } finally { await x.dispose(); await state.dispose() }
}

async function checkWebGPUReadbackStaging(createRuntime) {
  const rt = await createRuntime({logical:'always'})
  const x = rt.Tensor.empty(3), y = x.mul(2), mask = x.gt(2)
  let model, st, create, cached, destroy
  try {
    model = await rt.Model.fromTensors({inputs:{x},outputs:{y,mask}})
    const first = await model.forwardAsync({x:new Float32Array([1,2,3])})
    st = rt._core.Module.__polygradWebGpuState
    cached = st.readbackStaging
    assert(cached && cached.mapState==='unmapped','readback did not retain idle staging')
    // A checked host-output call must queue its map before waiting for the
    // execution scopes. Hold their completion without relying on GPU timing.
    const popScope = st.device.popErrorScope, mapEarly = cached.mapAsync
    let releaseChecks, checksReleased = false, mappedBeforeChecks = false
    const checksGate = new Promise(resolve => { releaseChecks = resolve })
    const timer = setTimeout(() => { checksReleased = true; releaseChecks() }, 100)
    st.device.popErrorScope = function() { return popScope.call(this).then(async error => {
      await checksGate; return error
    }) }
    cached.mapAsync = function(...args) {
      mappedBeforeChecks = !checksReleased
      releaseChecks()
      return mapEarly.apply(this, args)
    }
    try {
      assertClose((await model.forwardAsync({x:new Float32Array([1,2,3])})).y,[2,4,6],0)
      assert(mappedBeforeChecks,'Model waited for validation before queuing output mapping')
    } finally {
      clearTimeout(timer); releaseChecks()
      st.device.popErrorScope = popScope; cached.mapAsync = mapEarly
    }
    create = st.device.createBuffer
    let allocations = 0, destroyed = 0, maps = 0
    const map = cached.mapAsync.bind(cached)
    cached.mapAsync = (...args) => {maps++;return map(...args)}
    st.device.createBuffer = function(desc) {
      if (desc.usage & GPUBufferUsage.MAP_READ) allocations++
      return create.call(this,desc)
    }
    for (const values of [[4,5,6],[7,8,9]])
      assertClose((await model.forwardAsync({x:new Float32Array(values)})).y,values.map(x=>x*2),0)
    assert(allocations===0,'warm readback allocated staging')
    assert(maps===2,'multi-output collection must map once per call')
    assertClose(first.y,[2,4,6],0)
    assertClose(first.mask,[0,0,1],0)
    // Mapping rejection must discard the allocation and leave the runtime usable.
    cached.mapAsync = async () => {throw new Error('injected readback mapping failure')}
    let rejected = false
    try {await model.forwardAsync({x:new Float32Array([7,8,9])})} catch (_) {rejected=true}
    assert(rejected && !st.readbackStaging,'failed mapping kept staging or returned stale data')
    assertClose(await model.readBufferAsync('y'),[14,16,18],0)
    const randomInput = rt.Tensor.empty(4)
    let randomModel
    try {
      randomModel = await rt.Model.fromCallableAsync(({x}) => ({y:x.add(rt.Tensor.rand(4))}),
        {inputs:{x:randomInput}})
      const values = {x:new Float32Array(4)}
      await randomModel.forwardAsync(values)
      const counter = Array.from({length:randomModel.bufCount},(_,i)=>randomModel.bufName(i))
        .find(name => name.startsWith('__rng.') && name.endsWith('.counter'))
      const before = Number((await randomModel.readBufferAsync(counter))[0])
      st.readbackStaging.mapAsync = async () => {throw new Error('injected stateful readback failure')}
      let failure
      try { await randomModel.forwardAsync(values) } catch (error) { failure = error }
      assert(failure?.code === 'WEBGPU_VALIDATION_FAILED', 'stateful readback lost cause: ' + failure)
      assert(failure.message === 'injected stateful readback failure', 'mapping detail was replaced')
      assert(failure.diagnostic.phase === 'buffer.webgpu.read' && failure.diagnostic.outcome === 3,
        'readback failure must retain completed execution')
      assert(Number((await randomModel.readBufferAsync(counter))[0])===before+4,
        'read failure rolled back or replayed successful state update')
      await randomModel.readBufferAsync('y')
      assert(Number((await randomModel.readBufferAsync(counter))[0])===before+4,
        'read-only retry advanced RNG')
    } finally { if (randomModel) await randomModel.dispose(); await randomInput.dispose() }
    cached = st.readbackStaging
    destroy = cached.destroy.bind(cached)
    cached.destroy = () => {destroyed++;destroy()}
    const pending = model.forwardAsync({x:new Float32Array([2,3,4])})
    const closing = rt.dispose()
    assertClose((await pending).y,[4,6,8],0)
    await closing
    assert(!st.readbackStaging && destroyed===1,'queued disposal leaked staging')
    assertClose(first.y,[2,4,6],0)
  } finally {
    if (st && create) st.device.createBuffer=create
    if (model) await model.dispose()
    await mask.dispose();await y.dispose();await x.dispose();await rt.dispose()
  }
}

async function checkModelOutputMetadata(pg) {
  const n = pg.uop.variable('metadata_batch', 1, 8), bound = n.bind(3)
  const x = pg.Tensor.empty([bound, 2]), weight = new pg.Tensor(new Float32Array([2]))
  const value = x.mul(weight), mask = x.gt(2)
  const model = await pg.Model.fromTensors({inputs:{x}, params:{weight}, outputs:{value,mask},
    entrypoints:[{name:'both',inputs:['x'],outputs:['value','mask']},
      {name:'mask_only',inputs:['x'],outputs:['mask']}]})
  const api = pg._core.model, originals = {}, counts = {}
  let restored
  try {
    for (const name of ['entrypointOutputCount','entrypointOutputName','bufCount','bufName','bufData','bufDataMany',
      ...(api.callAndCollect ? ['callAndCollect'] : [])]) {
      originals[name] = api[name]
      api[name] = function(...args) {
        counts[name] = (counts[name] || 0) + 1
        return originals[name].apply(this, args)
      }
    }
    const data = Float32Array.from({length:6},(_,i)=>i)
    const first = await model.callAsync('both',{x:{data,shape:[3,2]}})
    for (const key of Object.keys(counts)) delete counts[key]
    for (const batch of [5,3]) {
      const current = Float32Array.from({length:batch*2},(_,i)=>i)
      const result = await model.callAsync('both',{x:{data:current,shape:[batch,2]}})
      assertClose(result.value, Array.from(current,v=>v*2),0)
      assertClose(result.mask, Array.from(current,v=>Number(v>2)),0)
    }
    const collector = api.callAndCollect ? 'callAndCollect' : 'bufDataMany'
    assert(JSON.stringify(counts)===JSON.stringify({[collector]:2}), `unexpected collection calls: ${JSON.stringify(counts)}`)
    assertClose(first.value, Array.from(data,v=>v*2),0)
    assert(Object.keys(await model.callAsync('mask_only',{x:data})).join(',')==='mask')
    await model.writeBufferAsync('weight',new Float32Array([3]))
    assertClose((await model.callAsync('both',{x:data})).value,Array.from(data,v=>v*3),0)
    assertClose(first.value,Array.from(data,v=>v*2),0)
    const before = await model.readBufferAsync('x')
    for (const [entry, input] of [['missing',data],['both',new Float32Array(18)]]) {
      let rejected = false
      try { await model.callAsync(entry,{x:input}) } catch (_) { rejected = true }
      assert(rejected, 'invalid call accepted')
    }
    assertClose(await model.readBufferAsync('x'),before,0)
    restored = await pg.Model.load(await model.saveAsync())
    assertClose((await restored.callAsync('both',{x:data})).value,Array.from(data,v=>v*3),0)
    for (const key of Object.keys(counts)) delete counts[key]
    await restored.callAsync('both',{x:data})
    assert(JSON.stringify(counts)===JSON.stringify({[collector]:1}),'loaded Model rediscovered output schema')
  } finally {
    Object.assign(api,originals)
    if (restored) await restored.dispose()
    await model.dispose()
    for (const tensor of [value,mask,weight,x]) await tensor.dispose()
    bound.dispose(); n.dispose()
  }
}

async function checkModelVariableShapes(pg) {
  await checkModelMultipleAxes(pg)
  await checkModelSingletonTraining(pg)
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const n = pg.uop.variable('model_batch', 1, 32), bound = n.bind(17)
  const x = pg.Tensor.empty([bound, 2]), y = pg.Tensor.empty([bound, 2])
  const options = {inputs:{x,y}}
  const author = ({x,y}) => ({prediction:x.mul(2).add(y)})
  const model = gpu ? await pg.Model.fromCallableAsync(author, options) : new pg.Model(author, options)
  let restored, first
  const a = Float32Array.from({length:34}, (_,i)=>i)
  const input = new pg.Tensor(a).reshape(17,2)
  try {
    const pending = model.forwardAsync({x:input,y:{data:a,shape:[17,2]}})
    if (gpu) {
      for (const query of [() => model.bufCurrentShape(0), () => model.bufShapeBounds(0)]) {
        let rejected = false
        try { query() } catch (e) { rejected = /active async work/.test(e.message) }
        assert(rejected, 'metadata query entered suspended Wasm')
      }
    }
    first = (await pending).prediction
    assert(JSON.stringify(first.shape)==='[17,2]', 'result shape must be concrete')
    assertClose(await first.toArrayAsync(), Array.from(a,v=>v*3), 0)
    const small = a.slice(0,6)
    const result = await model.forwardAsync({x:small,y:{data:small,shape:[3,2]}})
    assertClose(result.prediction, Array.from(small,v=>v*3),0)
    assert(JSON.stringify(model.bufCurrentShape(model.findBuf('prediction')))==='[3,2]')
    assert(JSON.stringify(model.bufShapeBounds(model.findBuf('x')))==='[[1,32],[2,2]]')
    const before = await model.readBufferAsync('x')
    let rejected = false
    try { await model.forwardAsync({x:a,y:small}) } catch { rejected=true }
    assert(rejected, 'shared shape variable must reject inconsistent inputs')
    assertClose(await model.readBufferAsync('x'),before,0)
    const bytes = await model.saveAsync({includeOptimizer:false})
    restored = pg.Model.load(bytes)
    const roundtripped = pg.Model.load(await restored.saveAsync({includeOptimizer:false}))
    try {
      for (const copy of [restored,roundtripped]) {
        assert(JSON.stringify(copy.bufShapeBounds(copy.findBuf('x')))==='[[1,32],[2,2]]')
        for (const size of [17,3,11]) {
          const values=Float32Array.from({length:size*2},(_,i)=>i)
          assertClose((await copy.forwardAsync({x:values,y:values})).prediction,Array.from(values,v=>v*3),0)
        }
      }
    } finally { await roundtripped.dispose() }
    await model.dispose()
    pg.clearScheduleCache(); pg.collect()
    assertClose(await first.toArrayAsync(),Array.from(a,v=>v*3),0)
    const w = new pg.Tensor([0.0], {dtype:'float32'})
    const trainingOptions = {inputs:{x:pg.Tensor.empty([bound,1])},
      targets:{y:pg.Tensor.empty([bound,1])}, params:{w},
      loss:(out,{y})=>out.sub(y).square().mean()}
    const trainAuthor=({x})=>x.mul(w)
    const training=gpu ? await pg.Model.fromCallableAsync(trainAuthor,trainingOptions)
      : new pg.Model(trainAuthor,trainingOptions)
    try {
      training.setOptimizer('sgd',0.01)
      let expected=0
      for (const size of [17,3,11]) {
        const values=Float32Array.from({length:size},(_,i)=>i+1)
        const meanSquare=values.reduce((sum,v)=>sum+v*v,0)/size
        const loss=await training.trainStepAsync({x:values,y:values.map(v=>v*2)})
        const wanted=(expected-2)**2*meanSquare
        assert(Math.abs(loss-wanted)<=1e-5*Math.max(1,wanted), 'loss used a stale batch extent')
        expected-=0.02*(expected-2)*meanSquare
        assertClose(await training.readBufferAsync('w'),[expected],1e-4)
      }
    } finally { await training.dispose(); await w.dispose() }
  } finally {
    if(restored) await restored.dispose()
    if(first) await first.dispose()
    await input.dispose(); await model.dispose()
    await x.dispose(); await y.dispose(); bound.dispose(); n.dispose()
  }
}

async function checkModelSingletonTraining(pg) {
  const n = pg.uop.variable('singleton_training_batch', 1, 7), bound = n.bind(1)
  const bias = new pg.Tensor([[1,2,3]], {dtype:'float32'})
  const x = pg.Tensor.empty([bound,3]), y = pg.Tensor.empty([bound,3])
  const options = {inputs:{x}, targets:{y}, params:{bias},
    loss:(out,{y})=>out.sub(y).square().mean()}
  const author = ({x})=>x.add(bias)
  let model
  try {
    model = String(pg.device).toLowerCase()==='webgpu'
      ? await pg.Model.fromCallableAsync(author,options) : new pg.Model(author,options)
    model.setOptimizer('sgd',0.01)
    const expected = [1,2,3]
    for (const size of [1,3,7,1]) {
      const values = Float32Array.from({length:size*3},(_,i)=>i/10)
      const wanted = values.reduce((s,v,i)=>s+(v+expected[i%3])**2,0)/values.length
      const loss = await model.trainStepAsync({x:values,y:new Float32Array(values.length)})
      assert(Math.abs(loss-wanted)<1e-5*Math.max(1,wanted),'singleton capture lost batch reduction')
      for (let j=0;j<3;j++) {
        let gradient=0
        for (let i=j;i<values.length;i+=3) gradient+=2*(values[i]+expected[j])/values.length
        expected[j]-=0.01*gradient
      }
      assertClose(await model.readBufferAsync('bias'),expected,1e-5)
    }
  } finally {
    if (model) await model.dispose()
    await bias.dispose(); await x.dispose(); await y.dispose(); bound.dispose(); n.dispose()
  }
}

async function checkModelMultipleAxes(pg) {
  const n = pg.uop.variable('matrix_rows', 1, 4), m = pg.uop.variable('matrix_cols', 1, 5)
  const nb = n.bind(2), mb = m.bind(3)
  const x = pg.Tensor.empty([nb, mb]), y = x.mul(2).add(1)
  let model, restored
  try {
    model = await pg.Model.fromTensors({inputs:{x}, outputs:{out:y}})
    restored = pg.Model.load(await model.saveAsync())
    for (const target of [model, restored]) {
      for (const [rows, cols] of [[2,3],[3,2],[1,4]]) {
        const data = Array.from({length:rows}, (_,i)=>Array.from({length:cols}, (_,j)=>i*cols+j))
        const value = new pg.Tensor(data, {dtype:'float32'})
        let output
        try {
          output = (await target.callAsync('forward', {x:value})).out
          assertClose(await output.toArrayAsync(), data.flat().map(v=>2*v+1), 0)
          assertClose(await target.readBufferAsync('out'), data.flat().map(v=>2*v+1), 0)
          const host = await target.callAsync('forward', {x:{data:Float32Array.from(data.flat()), shape:[rows,cols]}})
          assertClose(host.out, data.flat().map(v=>2*v+1), 0)
        } finally {if(output) await output.dispose(); await value.dispose()}
      }
      let error
      try {await target.callAsync('forward', {x:new Float32Array(6)})} catch(e) {error=e}
      assert(error && /shape/.test(error.message), 'ambiguous flat input needs explicit shape')
    }
  } finally {
    if(restored) await restored.dispose()
    if(model) await model.dispose()
    await y.dispose(); await x.dispose(); nb.dispose(); mb.dispose(); n.dispose(); m.dispose()
  }
}

function checkTokenizerJSON(pg) {
  for (const config of [
    {model:{type:'BPE',vocab:{a:0}}},
    {model:{type:'WordPiece',vocab:{a:0}}},
    {model:{type:'Unigram',vocab:[['a',0]]}}, {}
  ]) {
    let error, unexpected
    try {unexpected = pg.Tokenizer.fromJSON(JSON.stringify(config))} catch(e) {error=e}
    finally {if (unexpected) unexpected.free()}
    assert(error && /BPE|pre-tokenizer/.test(error.message), 'JSON tokenizer must explain the unsupported pipeline')
  }

  const config = JSON.parse(JSON.stringify(require('../../test/fixtures/tokenizer_byte_bpe.json')))
  const jsonTok = pg.Tokenizer.fromJSON(JSON.stringify(config))
  try {
    assertClose(jsonTok.encode('abc ab'), [97,257,32,256], 0)
    assert(jsonTok.decode(jsonTok.encode('é e\u0301')) === 'é e\u0301', 'JSON byte roundtrip')
    for (const {text, ids} of require('../../test/fixtures/tokenizer_text_cases.json')) {
      assert(jsonTok.decode(ids) === text, 'tokenizer decode ' + JSON.stringify(text))
      assertClose(jsonTok.encode(text), ids, 0)
    }
    assert(jsonTok.bosId === -1 && jsonTok.eosId === -1, 'JSON must not guess special-token roles')
  } finally {jsonTok.free()}
  config.normalizer = {type:'NFC'}
  let error
  try { pg.Tokenizer.fromJSON(JSON.stringify(config)) } catch(e) { error = e }
  assert(error && /NFC/.test(error.message), 'strict JSON import must reject NFC')
  assert(error.code === 'TOKENIZER_IMPORT' && error.diagnostic.phase === 'tokenizer.import', 'lost structured tokenizer failure')
  const records = []
  const withHandler = pg.Tokenizer.fromJSON(JSON.stringify(config), {strict:false, onWarning: d => records.push(d)})
  withHandler.free()
  assert(records.length === 1 && records[0].code === 'TOKENIZER_NORMALIZATION_SKIPPED', 'lost warning code')
  assert(records[0].severity === 1 && records[0].outcome === 3, 'warning changed operation result')
  const sentinel = new Error('warning handler failed')
  let handlerError
  try { pg.Tokenizer.fromJSON(JSON.stringify(config), {strict:false, onWarning: () => { throw sentinel }}) }
  catch (e) { handlerError = e }
  assert(handlerError === sentinel, 'warning callback error was replaced')
  const warn = console.warn, warnings = []
  console.warn = message => warnings.push(message)
  try {
    const approximate = pg.Tokenizer.fromJSON(JSON.stringify(config), {strict:false})
    try {
      assert(approximate.decode(approximate.encode('e\u0301')) === 'e\u0301', 'only NFC is skipped')
      assert(warnings.length === 1 && /NFC normalization skipped/.test(warnings[0]), 'best effort must warn once')
    } finally {approximate.free()}
    config.model.type = 'WordPiece'
    error = null
    try { pg.Tokenizer.fromJSON(JSON.stringify(config), {strict:false}) } catch(e) { error = e }
    assert(error && /BPE/.test(error.message), 'best effort must still reject other algorithms')
    config.model.type = 'BPE'
    config.added_tokens = ['ab', 'abc'].map((content, i) => ({
      id:i ? 258 : 256, content, special:true, normalized:!!i,
      single_word:false, lstrip:false, rstrip:false
    }))
    error = null
    try { pg.Tokenizer.fromJSON(JSON.stringify(config), {strict:false}) } catch(e) { error = e }
    assert(error && /matching phases/.test(error.message), 'mixed added-token matching phases must reject')
  } finally {console.warn = warn}

  let malformed
  try { pg.Tokenizer.fromGGUF(new Uint8Array([0])) } catch (error) { malformed = error }
  assert(malformed?.code === 'IMPORT_PARSE' && malformed?.phase === 'import.gguf',
    'GGUF tokenizer must retain decoder cause')
  assert(malformed.diagnostic.operation === 'poly_gguf_decode', 'decoder operation was lost')

  // Minimal metadata-only GGUF exercises the public loader without a checkpoint.
  const bytes = []
  const u32 = n => { for (let i=0;i<4;i++) bytes.push((n >>> (8*i)) & 255) }
  const u64 = n => { u32(n); u32(0) }
  const str = s => { const b=new TextEncoder().encode(s); u64(b.length); bytes.push(...b) }
  bytes.push(71,71,85,70); u32(3); u64(0); u64(4)
  str('tokenizer.ggml.tokens'); u32(9); u32(8); u64(4)
  for (const token of ['a','b','ab','<end>']) str(token)
  str('tokenizer.ggml.token_type'); u32(9); u32(5); u64(4)
  for (const type of [1,1,1,3]) u32(type)
  str('tokenizer.ggml.pre'); u32(8); str('llama3')
  str('tokenizer.ggml.eos_token_id'); u32(4); u32(3)
  while(bytes.length % 32) bytes.push(0)
  const tok = pg.Tokenizer.fromGGUF(Uint8Array.from(bytes))
  try {
    assert(tok.vocabSize === 4 && tok.eosId === 3 && tok.bosId === -1, 'GGUF metadata mismatch')
    assertClose(tok.encode('ab<end>'),[2,3],0)
    const text='ab<end>'.repeat(5000), ids=tok.encode(text)
    assert(ids.length === 10000, 'long encode was silently truncated')
    assert(tok.decode(ids) === text, 'long decode was silently truncated')
    assert(tok.encode('').length === 0 && tok.decode([]) === '', 'empty tokenization')
  } finally {tok.free()}
}

async function checkModelEmptyInputAdmission(pg) {
  const n = pg.uop.variable('empty_model_batch', 0, 4), bound = n.bind(3)
  const offset = pg.Tensor.empty([1]), x = pg.Tensor.empty([bound, 2])
  const model = await pg.Model.fromCallableAsync(({offset, x}) => x.add(offset), {inputs:{offset, x}})
  try {
    await model.forwardAsync({offset:new Float32Array([7]), x:new Float32Array(6).fill(1)})
    const before = await model.readBufferAsync('offset')
    let rejected = false
    try { await model.forwardAsync({offset:new Float32Array([99]), x:new Float32Array(0)}) }
    catch { rejected = true }
    assert(rejected, 'unsupported empty Model binding must reject')
    assertClose(await model.readBufferAsync('offset'), before, 0)
  } finally {
    await model.dispose(); await offset.dispose(); await x.dispose(); bound.dispose(); n.dispose()
  }
}

async function checkModelTensorIO(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const author = ({x, y}) => ({prediction: x.mul(2).add(y)})
  const options = {inputs:{x:pg.Tensor.empty([2,2]), y:pg.Tensor.empty([2,2])}}
  const model = gpu ? await pg.Model.fromCallableAsync(author, options) : new pg.Model(author, options)
  const owned = []
  try {
    const input = new pg.Tensor([[1,2],[3,4]], {dtype:'float32'}).transpose()
    owned.push(input)
    const pending = model.forwardAsync({x:input, y:new Float32Array([1,1,1,1])})
    // The queued call owns access before explicit input release, also on Asyncify.
    const disposing = input.dispose()
    const first = (await pending).prediction
    await disposing
    owned.push(first)
    assert(first instanceof pg.Tensor, 'Tensor input must select Tensor outputs')
    assert(JSON.stringify(first.shape) === '[2,2]', 'result lost concrete shape')
    const zero = pg.Tensor.zeros([2,2])
    owned.push(zero)
    const second = (await model.forwardAsync({x:first, y:zero})).prediction
    owned.push(second)
    assertClose(await first.toArrayAsync(), [3,7,5,9], 0)
    assertClose(await second.toArrayAsync(), [6,14,10,18], 0)
    const beforeKernels = pg.stats().coreStats.kernelCount
    const queue = gpu && pg._core.Module.__polygradWebGpuState.device.queue
    const submit = queue && queue.submit
    let submissions = 0, third
    if (queue) queue.submit = function(...args) { submissions++; return submit.apply(this, args) }
    try { third = (await model.forwardAsync({x:first, y:new Float32Array(4)})).prediction }
    finally { if (queue) queue.submit = submit }
    if (gpu) assert(submissions === 1, `Model binding/compute/output split into ${submissions} submissions`)
    owned.push(third)
    assert(pg.stats().coreStats.kernelCount - beforeKernels === 3,
      'disjoint realized Tensor input must not take a preliminary snapshot')
    assertClose(await third.toArrayAsync(), [6,14,10,18], 0)
    const before = await model.readBufferAsync('x')
    let shapeRejected = false
    try {
      await model.forwardAsync({x:new Float32Array([9,9,9,9]),
        y:{data:new Float32Array([0,0,0,0]), shape:[1,4]}})
    } catch { shapeRejected = true }
    assert(shapeRejected, 'equal bytes must not admit a wrong explicit host shape')
    assertClose(await model.readBufferAsync('x'), before, 0)
    const shaped = await model.forwardAsync({x:{data:new Float32Array([1,2,3,4]), shape:[2,2]},
      y:new Float32Array([0,0,0,0])})
    assertClose(shaped.prediction, [2,4,6,8], 0)
    const detached = (await model.forwardAsync({x:zero, y:zero})).prediction
    owned.push(detached)
    detached.assign(11)
    await detached.realizeAsync()
    pg.collect()
    assertClose(await model.readBufferAsync('prediction'), [0,0,0,0], 0)
    await model.writeBufferAsync('prediction', new Float32Array([22,22,22,22]))
    assertClose(await detached.toArrayAsync(), [11,11,11,11], 0)
    const afterShape = await model.readBufferAsync('x')
    for (const bad of [pg.Tensor.zeros([4]), pg.Tensor.zeros([2,2], {dtype:'int32'})]) {
      owned.push(bad)
      let rejected = false
      try { await model.forwardAsync({x:zero, y:bad}) } catch { rejected = true }
      assert(rejected, 'Tensor signature mismatch must reject')
      assertClose(await model.readBufferAsync('x'), afterShape, 0)
    }
    const effect = pg.Tensor.ones([2,2]).contiguous()
    owned.push(effect)
    await effect.realizeAsync()
    effect.assign(effect.add(1))
    for (let i = 0; i < 2; i++) {
      const result = (await model.forwardAsync({x:effect, y:zero})).prediction
      owned.push(result)
      assertClose(await result.toArrayAsync(), [4,4,4,4], 0)
    }
    assertClose(await effect.toArrayAsync(), [2,2,2,2], 0)
    const finishing = model.forwardAsync({x:second, y:zero})
    const closing = model.dispose()
    const last = (await finishing).prediction
    owned.push(last)
    await closing
    pg.clearScheduleCache()
    pg.collect()
    assertClose(await first.toArrayAsync(), [3,7,5,9], 0)
    assertClose(await last.toArrayAsync(), [12,28,20,36], 0)
    const chained = second.add(1)
    owned.push(chained)
    assertClose(await chained.toArrayAsync(), [7,15,11,19], 0)
  } finally {
    await model.dispose()
    for (const tensor of owned) await tensor.dispose()
  }
}

async function checkModelBatchFailure(pg, chunked = false, hostOutputs = false) {
  if (String(pg.device).toLowerCase() !== 'webgpu') return
  const input = new pg.Tensor(new Float32Array([1,2,3,4]))
  const placeholder = pg.Tensor.empty([4])
  const model = await pg.Model.fromCallableAsync(({x}) => {
    if (!chunked) return {y:x.mul(2).contiguous().add(3)}
    for (let i = 0; i < 80; i++) x = x.add(1).contiguous()
    return {y:x}
  },
    {inputs:{x:placeholder}})
  let previous
  try {
    previous = (await model.forwardAsync({x:input})).y
    const device = pg._core.Module.__polygradWebGpuState.device
    const create = device.createCommandEncoder
    const submit = device.queue.submit
    let dispatches = 0, submissionsBeforeFailure = 0, failed = false, result
    const failAt = chunked ? 70 : 2
    device.queue.submit = function(...args) {
      if (dispatches < failAt) submissionsBeforeFailure++
      return submit.apply(this,args)
    }
    device.createCommandEncoder = function(...args) {
      const encoder = create.apply(this,args), begin = encoder.beginComputePass
      encoder.beginComputePass = function(...args) {
        const pass = begin.apply(this,args), dispatch = pass.dispatchWorkgroups
        pass.dispatchWorkgroups = function(...args) {
          return dispatch.apply(this, ++dispatches === failAt ? [0x7fffffff,1,1] : args)
        }
        return pass
      }
      return encoder
    }
    try { result = await model.forwardAsync({x:hostOutputs ? new Float32Array([1,2,3,4]) : input}) } catch (_) { failed = true }
    finally { device.createCommandEncoder = create; device.queue.submit = submit }
    assert(failed && !result && dispatches > 1, 'Model published outputs from an invalid batch')
    if (chunked) assert(submissionsBeforeFailure > 0, 'No earlier chunk was submitted before failure')
    failed = false
    try { await model.readBufferAsync('y') } catch (_) { failed = true }
    assert(failed, 'Model exposed its unwritten named output')
    assertClose(await previous.toArrayAsync(), chunked ? [81,82,83,84] : [5,7,9,11], 0)
    assertClose(await input.toArrayAsync(), [1,2,3,4], 0)
  } finally {
    if (previous) await previous.dispose()
    await model.dispose(); await placeholder.dispose(); await input.dispose()
  }
}

async function checkModelBoundedMinibatches(pg) {
  const n = pg.uop.variable('fit_batch', 1, 8), bound = n.bind(4)
  const owned = [], models = []
  const build = async () => {
    const w = new pg.Tensor([0], {dtype:'float32'}), x = pg.Tensor.empty([bound,2]), y = pg.Tensor.empty([bound,2])
    owned.push(w,x,y)
    const model = await pg.Model.fromCallableAsync(({x}) => x.mul(w), {inputs:{x},targets:{y},params:{w},
      loss:(out,{y}) => out.sub(y).square().mean()})
    models.push(model)
    return model
  }
  try {
    const x = Float32Array.from({length:14},(_,i)=>i/10), y = x.map(v=>v*2)
    const tx = new pg.Tensor([Array.from(x.filter((_,i)=>i%2===0)),Array.from(x.filter((_,i)=>i%2===1))],
      {dtype:'float32'}).transpose(), ty = new pg.Tensor(y).reshape(7,2)
    owned.push(tx,ty)
    const control = await build()
    control.setOptimizer('sgd',0.01)
    const expected = []
    for (let epoch=0; epoch<2; epoch++) for (let i=0; i<7; i+=3)
      expected.push(await control.trainStepAsync({x:x.subarray(i*2,(i+3)*2),y:y.subarray(i*2,(i+3)*2)}))
    for (const data of [{x,y}, {x:tx,y:ty}, {x:tx,y}]) {
      const model = await build()
      const losses = await model.fitAsync(data,{batchSize:3,remainder:'keep',epochs:2,optimizer:'sgd',lr:0.01})
      assertClose(losses,expected,1e-5)
      assertClose(await model.readBufferAsync('w'),await control.readBufferAsync('w'),1e-5)
      const before = await model.readBufferAsync('w')
      for (const opts of [{batchSize:9,remainder:'keep'}, {batchSize:3,remainder:'error'}]) {
        let rejected=false
        try { await model.fitAsync(data,{...opts,optimizer:'adam'}) } catch { rejected=true }
        assert(rejected, 'invalid batch must reject before any update')
        assertClose(await model.readBufferAsync('w'),before,0)
      }
    }
    assertClose(await tx.toArrayAsync(), x, 0)
    const model = await build(), small = new pg.Tensor(x.subarray(0,4)).reshape(2,2)
    owned.push(small)
    assert((await model.fitAsync({x:small,y:y.subarray(0,4)}, {batchSize:3,remainder:'keep',optimizer:'sgd'})).length===1)
    assertClose(await small.toArrayAsync(),x.subarray(0,4),0)
    const ffi = pg._core.ffi, shrink = ffi.poly_tensor_shrink, release = ffi.poly_tensor_release
    const train = pg._core.model.trainStep
    for (const failure of ['shrink', 'train']) {
      let allocated = [], calls = 0, rejected = false
      const injectedShrink = (...args) => {
        if (++calls === 2 && failure === 'shrink') return null
        const handle = shrink(...args)
        allocated.push(handle)
        return handle
      }
      const injectedRelease = handle => {
        const index = allocated.indexOf(handle)
        if (index >= 0) allocated.splice(index,1)
        return release(handle)
      }
      // N-API exports are read-only. Shadow them on a test-local facade rather
      // than modifying the addon object or weakening native failure coverage.
      pg._core.ffi = Object.create(ffi, {
        poly_tensor_shrink:{value:injectedShrink}, poly_tensor_release:{value:injectedRelease}
      })
      pg._core.model.trainStep = (...args) => {
        if (failure === 'train') throw new Error('train sentinel')
        return train(...args)
      }
      try {
        await model.fitAsync({x:tx,y:ty},{batchSize:3,remainder:'keep'})
      } catch(e) { rejected = /shrink failed|train sentinel/.test(e.message) }
      finally {
        pg._core.ffi = ffi
        pg._core.model.trainStep = train
      }
      assert(rejected, 'injected batch failure must propagate')
      assert(allocated.length === 0, 'batch failure leaked Tensor slice owners')
    }
    let failed=false
    try { await model.fitAsync({x:tx,y:ty},{batchSize:3,remainder:'keep',onStep:()=>{throw new Error('batch callback')}}) }
    catch(e) { failed=/batch callback/.test(e.message) }
    assert(failed, 'callback exception must clean up Tensor slices')
    const pending = model.fitAsync({x:tx,y:ty},{batchSize:3,remainder:'keep'})
    const releases = [tx.dispose(),ty.dispose(),model.dispose()]
    assert((await pending).length===3, 'queued dataset must survive caller disposal')
    await Promise.all(releases)
  } finally {
    for (const model of models) await model.dispose()
    for (const tensor of owned) await tensor.dispose()
    bound.dispose(); n.dispose()
  }
}

async function checkModelMinibatches(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const build = async () => {
    const w = new pg.Tensor([0], {dtype:'float32'})
    const opts = {inputs:{x:pg.Tensor.empty([2,1])}, targets:{y:pg.Tensor.empty([2,1])}, params:{w},
      loss:(out, {y}) => out.sub(y).square().mean()}
    return gpu ? pg.Model.fromCallableAsync(({x}) => x.mul(w), opts) : new pg.Model(({x}) => x.mul(w), opts)
  }
  const model = await build(), control = await build()
  try {
    const x = new Float32Array([1,2,3,4,5,6]), y = new Float32Array([2,4,6,8,10,12])
    const seen = []
    const losses = await model.fitAsync({x:{data:x, shape:[6,1]}, y}, {
      batchSize:2, epochs:2, optimizer:'sgd', lr:0.01, onStep:step => seen.push(step)})
    control.setOptimizer('sgd', 0.01)
    const expected = []
    for (let epoch = 0; epoch < 2; epoch++) for (let i = 0; i < 6; i += 2)
      expected.push(await control.trainStepAsync({x:x.subarray(i,i+2), y:y.subarray(i,i+2)}))
    assertClose(losses, expected, 1e-5)
    assertClose(await model.readBufferAsync('w'), await control.readBufferAsync('w'), 1e-5)
    assert(JSON.stringify(seen) === '[0,1,2,3,4,5]', 'callback step numbers must span epochs')
    const before = await model.readBufferAsync('w')
    let rejected = false
    try { await model.fitAsync({x:x.subarray(0,5), y:y.subarray(0,5)}, {batchSize:2, optimizer:'adam'}) }
    catch (e) { rejected = /remainder/.test(e.message) }
    assert(rejected, 'incomplete batch must reject before any update')
    assertClose(await model.readBufferAsync('w'), before, 0)
    rejected = false
    try { await model.fitAsync({x:x.subarray(0,5),y:y.subarray(0,5)}, {batchSize:2,remainder:'keep',optimizer:'adam'}) }
    catch(e) { rejected = /remainder/.test(e.message) }
    assert(rejected, 'keep cannot admit an extent outside the fixed signature')
    assertClose(await model.readBufferAsync('w'),before,0)
    for (const bad of [{x, y:y.subarray(0,4)}, {x, y:new Int32Array(y)},
      {x:{data:x, shape:[3,2]}, y}]) {
      let invalid = false
      try { await model.fitAsync(bad, {batchSize:2, optimizer:'adam'}) } catch { invalid = true }
      assert(invalid, 'invalid dataset must fail preflight')
      assertClose(await model.readBufferAsync('w'), before, 0)
    }
    const dropped = await model.fitAsync({x:x.subarray(0,5), y:y.subarray(0,5)}, {batchSize:2, remainder:'drop'})
    assert(dropped.length === 2, 'drop must process only explicitly selected complete batches')
    let callbackFailed = false
    try { await model.fitAsync({x,y}, {batchSize:2, onStep:() => { throw new Error('callback sentinel') }}) }
    catch (e) { callbackFailed = /callback sentinel/.test(e.message) }
    assert(callbackFailed, 'callback failure must propagate without poisoning the queue')
    const finishing = model.fitAsync({x,y}, {batchSize:2})
    const closing = model.dispose()
    assert((await finishing).length === 3, 'admitted fit must survive immediate Model disposal')
    await closing
  } finally {
    await model.dispose()
    await control.dispose()
  }
}

async function checkQuantizedModelWeights(pg) {
  for (const c of quantizedFixture.cases) {
    const bytes = []
    const u32 = n => { for (let i = 0; i < 4; i++) bytes.push((n >>> (8 * i)) & 255) }
    const u64 = n => { u32(n); u32(0) }
    const str = s => { const b = new TextEncoder().encode(s); u64(b.length); bytes.push(...b) }
    bytes.push(71, 71, 85, 70); u32(3); u64(1); u64(5)
    str('general.architecture'); u32(8); str('gpt2')
    for (const [key, value] of [['embedding_length', 32], ['attention.head_count', 2], ['block_count', 1], ['context_length', 2]]) {
      str(`gpt2.${key}`); u32(4); u32(value)
    }
    str('token_embd.weight'); u32(2); u64(32); u64(8); u32(c.type); u64(0)
    while (bytes.length % 32) bytes.push(0)
    const expected = []
    for (let i = 0; i < 256 / c.values.length; i++) { bytes.push(...c.bytes); expected.push(...c.values) }
    const model = pg.Model.fromGGUF(new Uint8Array(bytes), { maxBatch: 1, maxSeqLen: 2 })
    try { assertClose(await model.readBufferAsync('wte.weight'), expected, 0) } finally { await model.dispose() }
  }
}

async function checkModelCodecRejection(pg) {
  const invalidHeads = new TextEncoder().encode(JSON.stringify({model_type:'gpt2',
    n_embd:4, n_head:0, n_layer:1, vocab_size:8, n_positions:2}))
  let invalidRejected = false
  try { pg.Model.fromHF(invalidHeads, []).dispose() } catch (e) {
    invalidRejected = e.code === 'INVALID_ARGUMENT' && e.phase === 'model.config' && /n_head/.test(e.message)
  }
  assert(invalidRejected, 'zero attention heads must fail before division')
  const zeroHeads = [71, 71, 85, 70]
  const u32 = n => zeroHeads.push(n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255)
  const u64 = n => { u32(n); u32(0) }
  const str = s => { const bytes = new TextEncoder().encode(s); u64(bytes.length); zeroHeads.push(...bytes) }
  u32(3); u64(0); u64(2)
  str('general.architecture'); u32(8); str('qwen3')
  str('qwen3.attention.head_count'); u32(4); u32(0)
  while (zeroHeads.length % 32) zeroHeads.push(0)
  invalidRejected = false
  try { pg.Model.fromGGUF(new Uint8Array(zeroHeads)).dispose() }
  catch (e) { invalidRejected = /attention.head_count must be positive/.test(e.message) }
  assert(invalidRejected, 'GGUF zero heads must return an import error, not trap')
  const config = new TextEncoder().encode(JSON.stringify({ model_type: 'gpt2',
    n_embd: 8, n_head: 2, n_layer: 1, vocab_size: 4, n_positions: 4 }))
  const checkpoint = name => {
    const header = new TextEncoder().encode(JSON.stringify({ [name]: {
      dtype: 'F32', shape: [4, 8], data_offsets: [0, 128]
    } }))
    const bytes = new Uint8Array(8 + header.length + 128)
    new DataView(bytes.buffer).setUint32(0, header.length, true)
    bytes.set(header, 8)
    return bytes
  }
  const weight = checkpoint('transformer.wte.weight')
  for (const name of ['transformer.wte.weight', 'unused.weight', 'transformer.h.0.attn.bias']) {
    const shard = checkpoint(name)
    // WebGPU disposal holds an async runtime lease; await it before the next import.
    await pg.Model.fromHF(config, [shard]).dispose()
    let duplicate
    try { await pg.Model.fromHF(config, [shard, shard]).dispose() } catch (e) { duplicate = e }
    assert(duplicate && /duplicate weight/.test(duplicate.message), `duplicate source name must reject: ${duplicate}`)
  }
  let collision
  try { await pg.Model.fromHF(config, [weight, checkpoint('wte.weight')]).dispose() }
  catch (e) { collision = e }
  assert(collision && /duplicate weight binding/.test(collision.message), 'normalized names must not overwrite')
  await pg.Model.fromHF(config, [weight]).dispose() // Rejection must leave the runtime usable.
  const badShard = new Uint8Array([1, 0, 0, 0, 0, 0, 0, 0, 123])
  let error
  try { pg.Model.fromHF(config, [badShard]).dispose() } catch (e) { error = e }
  assert(error && /failed to decode weight file/.test(error.message),
    'Model import must reject a malformed shard before construction')
  const header = new TextEncoder().encode(JSON.stringify({ 'transformer.wte.weight': {
    dtype: 'F32', shape: [1], data_offsets: [0, 4]
  } }))
  const wrongShape = new Uint8Array(8 + header.length + 4)
  new DataView(wrongShape.buffer).setUint32(0, header.length, true)
  wrongShape.set(header, 8)
  error = null
  try { pg.Model.fromHF(config, [wrongShape]).dispose() } catch (e) { error = e }
  assert(error && /shape mismatch for 'wte.weight'/.test(error.message),
    'Model import must propagate the named checkpoint shape mismatch')
  const badGguf = new Uint8Array(64)
  badGguf.set([71, 71, 85, 70, 3])
  badGguf[16] = 1
  badGguf.fill(255, 24, 32)
  error = null
  try { pg.Model.fromGGUF(badGguf).dispose() } catch (e) { error = e }
  assert(error && /GGUF/.test(error.message), 'Model import must reject an invalid GGUF length')
  // Missing architecture is deliberate: distinguish successful byte decoding
  // followed by family rejection from rejecting malformed tensor metadata.
  for (const [type, numel, nbytes, valid] of [
    [24, 1, 1, true], [25, 1, 2, true], [26, 1, 4, true],
    [18, 1, 4, false], [8, 1, 34, false], [8, 32, 34, true]
  ]) {
    const bytes = new Uint8Array(64 + nbytes)
    bytes.set([71, 71, 85, 70, 3])
    const view = new DataView(bytes.buffer)
    view.setUint32(8, 1, true) // one tensor, no KV metadata
    view.setUint32(24, 1, true)
    bytes[32] = 120 // name x
    view.setUint32(33, 1, true)
    view.setUint32(37, numel, true)
    view.setUint32(45, type, true)
    error = null
    try { pg.Model.fromGGUF(bytes).dispose() } catch (e) { error = e }
    assert(error && (valid ? /unsupported GGUF architecture/ : /invalid or unallocatable GGUF/).test(error.message),
      `GGUF type ${type}, numel ${numel}: wrong decoder admission`)
  }
}

async function checkCompositionFactories(pg) {
  const { Model, models } = pg
  const webgpu = String(pg.device).toLowerCase() === 'webgpu'
  const spec = JSON.parse(JSON.stringify(compositionFixture))
  delete spec.type
  delete spec.format
  assert(!Model.fromDefinition, 'construction families must not be Model methods')
  if (webgpu) {
    let rejected = false
    try { models.Graph(spec) } catch (err) { rejected = err.name === 'PolyAsyncRequired' }
    assert(rejected, 'WebGPU construction requires explicit async admission')
  }
  const model = await models.GraphAsync(spec)
  let restored = null
  try {
    assert(model.paramCount === 1, 'shared calls must have one parameter')
    await model.writeBufferAsync('modules.shared.weight', new Float32Array([1, 2, 3, 4]))
    const io = { x: new Float32Array([1, 2]) }
    assertClose((await model.forward(io)).prediction, [28, 61])
    model.setOptimizer(pg.OPTIM_SGD, .1)
    const loss = await model.trainStepAsync(io)
    assert(Math.abs(loss - 89) < 1e-4, `wrong objective: ${loss}`)
    assertClose(await model.readBufferAsync('modules.shared.weight'), [.1, .1, 1.9, 1.7])
    const blob = await model.saveBundleAsync({ includeOptimizer: false })
    restored = Model.fromBundle(blob)
    assertClose((await restored.forward(io)).prediction, (await model.forward(io)).prediction)
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
  const sequential = {
    input: { name: 'x', shape: [1, 2], dtype: 'float32' },
    layers: [{ name: 'stack', type: 'repeat', count: 2,
      body: { type: 'linear', out_features: 2, activation: 'relu' } }],
    output: 'prediction', seed: 42
  }
  const a = await models.SequentialAsync(sequential)
  const b = await models.SequentialAsync(JSON.stringify(sequential))
  try {
    assert(a.paramCount === 4, 'Repeat must create fresh weights and biases')
    for (const binding of a.bindings().filter(v => v.trainable)) {
      assertClose(await a.readBufferAsync(binding.name), await b.readBufferAsync(binding.name), 0)
    }
    await a.writeBufferAsync('layers.stack.0.bias', new Float32Array([7, 8]))
    assertClose(await a.readBufferAsync('layers.stack.1.bias'), [0, 0], 0)
    assertClose(await b.readBufferAsync('layers.stack.0.bias'), [0, 0], 0)
    const io = { x: new Float32Array([1, 2]) }
    const result = (await a.forward(io)).prediction
    assert(result.length === 2 && Array.from(result).every(Number.isFinite), 'Repeat output')
  } finally { await a.dispose(); await b.dispose() }

  for (const [bad, error] of [
    ['{"type":"graph","type":"sequential"}', /duplicate/],
    [{ ...spec, type: 'sequential' }, /type: expected 'graph'/],
    [{ ...spec, format: 'poly.modeldef@99' }, /format/],
    [{ ...spec, nodes: [{ name: 'bad', type: 'add', inputs: ['later', 'x'] }] }, /forward value/]
  ]) {
    let caught = null
    try { await models.GraphAsync(bad) } catch (err) { caught = err }
    assert(caught && error.test(caught.message), `missing validation: ${caught && caught.message}`)
  }
}

async function checkCompositionCatalogue(pg) {
  const unary = {
    relu: x => Math.max(0, x), sigmoid: x => 1 / (1 + Math.exp(-x)),
    tanh: Math.tanh, silu: x => x / (1 + Math.exp(-x)),
    gelu: x => .5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x ** 3))),
    identity: x => x, square: x => x * x, exp: Math.exp, log: Math.log
  }
  for (const type of [...Object.keys(unary), 'sum', 'mean', 'reshape']) {
    const data = type === 'log' ? [1, 2] : [-1, 2]
    const layer = { name: 'op', type }
    if (type === 'reshape') layer.shape = [2, 1]
    const model = await pg.models.SequentialAsync({
      input: { name: 'x', shape: [1, 2], dtype: 'float32' },
      layers: [layer], output: 'prediction'
    })
    try {
      const expected = type === 'sum' ? [1] : type === 'mean' ? [.5]
        : type === 'reshape' ? data : data.map(unary[type])
      assertClose((await model.forward({ x: new Float32Array(data) })).prediction, expected, 2e-5)
    } finally { await model.dispose() }
  }
  for (const [type, expected] of [
    ['add', [2, 4, 4, 6]], ['sub', [0, 0, 2, 2]],
    ['mul', [1, 4, 3, 8]], ['div', [1, 1, 3, 2]]
  ]) {
    const model = await pg.models.GraphAsync({
      inputs: { x: { shape: [2, 2], dtype: 'float32' }, y: { shape: [2], dtype: 'float32' } },
      nodes: [{ name: 'op', type, inputs: ['x', 'y'] }], outputs: { prediction: 'op' }
    })
    try {
      assertClose((await model.forward({ x: new Float32Array([1, 2, 3, 4]), y: new Float32Array([1, 2]) })).prediction, expected)
    } finally { await model.dispose() }
  }
  // A target is required by the objective, not by the prediction entrypoint.
  const model = await pg.models.GraphAsync({
    inputs: { x: { shape: [2, 1], dtype: 'float32' }, y: { shape: [2, 1], dtype: 'float32', role: 'target' } },
    nodes: [
      { name: 'pred', type: 'linear', out_features: 1, bias: false, inputs: ['x'] },
      { name: 'error', type: 'sub', inputs: ['pred', 'y'] },
      { name: 'sq', type: 'square', inputs: ['error'] },
      { name: 'avg', type: 'mean', inputs: ['sq'] }
    ],
    outputs: { prediction: 'pred', cost: 'avg' },
    entrypoints: [
      { name: 'forward', inputs: ['x'], outputs: ['prediction'] },
      { name: 'loss', inputs: ['x', 'y'], outputs: ['cost'], objective: 'cost' }
    ]
  })
  try {
    const x = new Float32Array([1, 2])
    await model.writeBufferAsync('nodes.pred.weight', new Float32Array([2]))
    assertClose((await model.forward({ x })).prediction, [2, 4], 0)
    model.setOptimizer(pg.OPTIM_SGD, .1)
    assertClose([await model.trainStepAsync({ x, y: x })], [2.5], 1e-6)
    assertClose(await model.readBufferAsync('nodes.pred.weight'), [1.5], 1e-6)
  } finally { await model.dispose() }
}

async function checkDescriptionGradient(pg) {
  const model = await pg.models.GraphAsync({
    inputs: { x: { shape: [2], dtype: 'float32' } },
    nodes: [
      { name: 'sq', type: 'square', inputs: ['x'] },
      { name: 'loss', type: 'sum', inputs: ['sq'] },
      { name: 'g', type: 'gradient', inputs: ['loss', 'x'] },
      { name: 'gs', type: 'sum', inputs: ['g'] },
      { name: 'gg', type: 'gradient', inputs: ['gs', 'x'] }
    ], outputs: { loss: 'loss', gradient: 'g', second: 'gg' }
  })
  try {
    for (const x of [[.25, -.5], [1, 2]]) {
      const out = await model.callAsync('forward', { x: Float32Array.from(x) })
      assertClose(out.gradient, x.map(v => 2*v), 0)
      assertClose(out.second, [2, 2], 0)
    }
    const input = new pg.Tensor(new Float32Array([3,4]))
    try {
      await model.callAsync('forward', {x:input}, {readback:false})
      assertClose(await model.readBufferAsync('gradient'), [6,8], 0)
    } finally { input.dispose() }
  } finally { await model.dispose() }
}

async function checkDescriptionState(pg) {
  const model = await pg.models.GraphAsync(require('../../test/fixtures/model_state.json'))
  try {
    await model.writeBufferAsync('a', new Float32Array([1,2]))
    await model.writeBufferAsync('b', new Float32Array([3,4]))
    // Skipping readback must not call either frontend output collector.
    const sync = model._collectOutputsRaw, async = model._collectOutputsRawAsync
    model._collectOutputsRaw = model._collectOutputsRawAsync = () => { throw Error('unexpected readback') }
    try {
      const out = await model.callAsync('step', {}, {controls:{iteration:1},readback:false})
      assert(Object.keys(out).length === 0)
    } finally { model._collectOutputsRaw = sync; model._collectOutputsRawAsync = async }
    assertClose(await model.readBufferAsync('a'), [3,4], 0)
    assertClose(await model.readBufferAsync('b'), [2,3], 0)
    let rejected = false
    try { await model.callAsync('step', {}, {controls:{iteration:11},readback:false}) }
    catch (_) { rejected = true }
    assert(rejected, 'out-of-bounds control accepted')
    assertClose(await model.readBufferAsync('a'), [3,4], 0)
    const restored = pg.Model.load(await model.saveAsync())
    try {
      await restored.callAsync('step', {}, {controls:{iteration:2},readback:false})
      assertClose(await restored.readBufferAsync('a'), [2,3], 0)
      assertClose(await restored.readBufferAsync('b'), [5,6], 0)
    } finally { await restored.dispose() }
  } finally { await model.dispose() }
}

async function checkTiedAdamCheckpoint(pg) {
  const w = new pg.Tensor([1], { dtype: 'float32' })
  const model = await pg.Model.fromTensors({
    params: { w, tied: w }, losses: { cost: w.add(w).square().sum() }
  })
  let restored = null
  try {
    await model.placeAsync(pg.device)
    model.setTrainable('tied', false)
    assert(!model.bufTrainable(model.findBuf('w')), 'placed alias did not freeze')
    model.setTrainable('w', true)
    assert(model.bufTrainable(model.findBuf('tied')), 'placed alias did not unfreeze')
    model.setOptimizer(pg.OPTIM_ADAM, .1)
    assertClose([await model.trainStepAsync({})], [4], 0)
    assertClose(await model.readBufferAsync('w'), [.9], 1e-6)
    const names = ['optim.lr', 'optim.adam.b1_t', 'optim.adam.b2_t', 'optim.adam.m.w', 'optim.adam.v.w']
    const weights = await model.exportWeightsAsync()
    const optimizerNames = bytes => [...safetensorNames(bytes)].filter(n => n.startsWith('optim.')).sort().join(',')
    assert(optimizerNames(weights) === [...names].sort().join(','), 'duplicated tied optimizer state')
    restored = pg.Model.fromIR(model.exportIR(), weights)
    await restored.placeAsync(pg.device)
    restored.setTrainable('w', false)
    assert(!restored.bufTrainable(restored.findBuf('tied')), 'restored alias did not freeze')
    restored.setTrainable('tied', true)
    restored.setOptimizer(pg.OPTIM_ADAM, .1)
    const expectedLoss = await model.trainStepAsync({})
    assertClose([await restored.trainStepAsync({})], [expectedLoss], 0)
    for (const name of [...names, 'w', 'tied']) {
      assertClose(await restored.readBufferAsync(name), await model.readBufferAsync(name), 0)
    }
    assert(optimizerNames(await restored.exportWeightsAsync()) === [...names].sort().join(','), 'restored alias state duplicated')
  } finally {
    if (restored) await restored.dispose()
    await model.dispose()
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg || 'assertion failed')
}

function assertClose(actual, expected, tol = 1e-4) {
  if (actual.length !== expected.length) {
    throw new Error(`length mismatch: ${actual.length} vs ${expected.length}`)
  }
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

function safetensorNames(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const headerLen = Number(view.getBigUint64(0, true))
  const headerBytes = bytes.subarray(8, 8 + headerLen)
  const header = JSON.parse(new TextDecoder().decode(headerBytes))
  return new Set(Object.keys(header).filter(k => k !== '__metadata__'))
}

function testFilterFor(pg) {
  if (pg && pg.testFilter) return String(pg.testFilter)
  if (typeof globalThis !== 'undefined' && globalThis.__POLY_TEST_FILTER) {
    return String(globalThis.__POLY_TEST_FILTER)
  }
  if (typeof process !== 'undefined' && process.env && process.env.POLY_TEST_FILTER) {
    return String(process.env.POLY_TEST_FILTER)
  }
  return ''
}

async function checkTypedIntegerInput(pg, Model) {
  const x = pg.Tensor.empty([3], { dtype: 'int32' })
  const outTensor = x.cast('float32')
  const inst = await Model.fromTensors({
    inputs: { typed_x: x },
    outputs: { typed_out: outTensor }
  })
  try {
    const output = await inst.forward({ typed_x: new Int32Array([0, 1, 2]) })
    assertClose(output.typed_out, [0, 1, 2], 0)

    let rejection = ''
    try {
      await inst.forward({ typed_x: new Float32Array([0, 1, 2]) })
    } catch (e) {
      rejection = String(e && e.message)
    }
    assert(/input 'typed_x': expected int32, received float32/.test(rejection),
      `float32 bytes must not bind to an int32 Model input; received: ${rejection}`)
  } finally {
    inst.dispose()
  }
}

async function checkCallSignatureAndSelectedOutputs(pg, Model) {
  const x = pg.Tensor.empty([2])
  const y = pg.Tensor.empty([2])
  const inst = await Model.fromTensors({
    inputs: { x, y },
    outputs: { plus: x.add(y), minus: x.sub(y) },
    entrypoints: [
      { name: 'plus_ep', inputs: ['x', 'y'], outputs: ['plus'] },
      { name: 'minus_ep', inputs: ['x', 'y'], outputs: ['minus'] }
    ]
  })
  const webgpu = String(pg.device).toLowerCase() === 'webgpu'
  const call = (entrypoint, io) => webgpu
    ? inst.callAsync(entrypoint, io) : inst.call(entrypoint, io)
  try {
    const io = {
      x: new Float32Array([5, 7]),
      y: new Float32Array([2, 3])
    }
    const plus = await call('plus_ep', io)
    const minus = await call('minus_ep', io)
    assert(Object.keys(plus).join(',') === 'plus', 'plus_ep returned undeclared outputs')
    assert(Object.keys(minus).join(',') === 'minus', 'minus_ep returned undeclared outputs')
    assertClose(plus.plus, [7, 10], 0)
    assertClose(minus.minus, [3, 4], 0)

    let rejection = ''
    try {
      await call('plus_ep', { x: new Float32Array([9, 9]) })
    } catch (err) {
      rejection = String(err && err.message)
    }
    assert(/entrypoint 'plus_ep' requires input 'y' exactly once/.test(rejection),
      `missing required input must not reuse stale Model bytes; received: ${rejection}`)
  } finally {
    if (webgpu) await inst.dispose()
    else inst.dispose()
  }

  let invalidParamRejected = false
  try {
    const unexpected = await Model.fromTensors({
      inputs: { x }, outputs: { output: x.add(1) }, params: { bad: {} }
    })
    unexpected.dispose()
  } catch (err) {
    invalidParamRejected = /not a Tensor/.test(String(err && err.message))
  }
  assert(invalidParamRejected, 'invalid parameter must not be silently filtered')
}

async function checkModuleDeviceMap(pg, Model, batched = false) {
  const Tensor = pg.Tensor
  const x = Tensor.empty(batched ? [2, 2] : [2])
  const input = new Float32Array(batched ? [1, 2, 3, 4] : [1, 2])
  const webgpu = String(pg.device).toLowerCase() === 'webgpu'
  const w0 = webgpu ? null : new Tensor([3, 4], { dtype: 'float32' })
  const w1 = webgpu ? null : new Tensor([2, 3], { dtype: 'float32' })
  const hidden = webgpu ? x.add(3) : x.add(w0)
  const output = webgpu ? hidden.mul(2) : hidden.mul(w1)
  const inst = await Model.fromTensors({
    inputs: { x },
    outputs: { output },
    params: webgpu ? null : { 'layers.0.weight': w0, 'layers.1.weight': w1 },
    modules: [
      { name: 'layers.0', inputs: [x], output: hidden },
      { name: 'layers.1', inputs: [hidden], output }
    ]
  })
  const first = String(pg.device).toUpperCase()
  // Pinned Device opens only runtime/ops_* implementations (device.py:15-35).
  // Native Polygrad likewise has no WASM backend; Emscripten does. Keep the
  // test cross-device on every core without treating a graph spelling as an
  // executable runtime merely because it is a valid DEVICE name.
  const second = first === 'INTERP' ? (pg.core === 'native' ? 'CPU' : 'WASM') : 'INTERP'
  const place = async map => {
    if (webgpu) await inst.setDeviceMapAsync(map)
    else inst.setDeviceMap(map)
  }
  const forward = input => webgpu
    ? inst.forwardAsync(input) : inst.forward(input)
  const expected = webgpu ? (batched ? [8, 10, 12, 14] : [8, 10])
    : (batched ? [8, 18, 12, 24] : [8, 18])
  const present = (value, label) => {
    assert(value != null, `${label} returned null`)
    return value
  }
  const assertOptionalBytesEqual = (actual, expectedBytes, label) => {
    assert((actual == null) === (expectedBytes == null), `${label} presence changed`)
    if (actual != null) assertClose(actual, expectedBytes, 0)
  }

  try {
    const irBefore = present(inst.exportIR(), 'initial IR export')
    const weightsBefore = await inst.exportWeights()
    // Uniform placement accepts the same exact identities as module maps.
    // CPU ordinals are native-only; never silently alias them to WASM.
    const uniform = device => webgpu ? inst.placeAsync(device) : inst.place(device)
    const targets = pg.core === 'native' ? ['CPU:1', 'cpu:2', first] : [first]
    for (const device of targets) {
      await uniform(device)
      assertClose((await forward({ x: input })).output, expected)
      assertClose(inst.exportIR(), irBefore, 0)
      assertOptionalBytesEqual(await inst.exportWeights(), weightsBefore, 'uniform weights')
    }
    const invalid = ['CUDA:1', 'CPU:bad', 'AUTO']
    if (pg.core !== 'native') invalid.push('CPU:1')
    for (const device of invalid) {
      let rejected = false
      try { await uniform(device) } catch (_) { rejected = true }
      assert(rejected, `uniform placement must reject ${device}`)
      assertClose((await forward({ x: input })).output, expected)
    }
    await place({ 'layers.0': first, 'layers.1': second })
    let result = await forward({ x: input })
    assertClose(present(result.output, 'first placed output'), expected)
    assertClose(present(inst.exportIR(), 'first placed IR export'), irBefore, 0)
    assertOptionalBytesEqual(await inst.exportWeights(), weightsBefore, 'first placed weight export')

    let rejected = false
    try {
      await place({ 'layers.0': first })
    } catch (err) {
      rejected = /incomplete|device map/.test(String(err.message || err))
    }
    assert(rejected, 'expected incomplete device map to fail')

    await place({ 'layers.0': second, 'layers.1': first })
    result = await forward({ x: input })
    assertClose(present(result.output, 'replacement placed output'), expected)
    const irAfter = present(inst.exportIR(), 'replacement IR export')
    const weightsAfter = await inst.exportWeights()
    assertClose(irAfter, irBefore, 0)
    assertOptionalBytesEqual(weightsAfter, weightsBefore, 'replacement weight export')

    const restored = Model.fromIR(irAfter, weightsAfter)
    try {
      const restoredResult = webgpu
        ? await restored.forwardAsync({ x: input })
        : await restored.forward({ x: input })
      assertClose(present(restoredResult.output, 'restored output'), expected)
    } finally {
      if (webgpu) await restored.dispose()
      else restored.dispose()
    }
  } finally {
    if (webgpu) await inst.dispose()
    else inst.dispose()
  }
}

async function checkModelStorageObjectives(pg, Model) {
  const w = new pg.Tensor([2], { dtype: 'float32' })
  const a = w.mul(w).sum(), b = w.mul(w).mul(w).sum()
  const model = await Model.fromTensors({ params: { w, tied: w }, losses: { a, b }, entrypoints: [
    { name: 'a_ep', outputs: ['a'], objective: 'a' },
    { name: 'b_ep', outputs: ['a', 'b'], objective: 'b' }
  ] })
  try {
    const copied = await model.readBufferAsync('w')
    copied[0] = 100
    assertClose(await model.readBufferAsync('w'), [2], 0)
    let rejected = false
    try { await model.writeBufferAsync('w', new Int32Array([3])) } catch (_) { rejected = true }
    assert(rejected, 'write accepted a different dtype')
    const written = new Float32Array([2])
    const pendingWrite = model.writeBufferAsync('w', written)
    written[0] = 9
    await pendingWrite
    assertClose(await model.readBufferAsync('w'), [2], 0)
    model.setTrainable('tied', false)
    model.setTrainable('w', true)
    model.setOptimizer(pg.OPTIM_SGD, .1, 0, 0, 0, 0)
    rejected = false
    try { await model.trainStepAsync({}) } catch (_) { rejected = true }
    assert(rejected, 'ambiguous objective silently selected')
    assertClose([await model.trainStepAsync({}, 'b_ep')], [8], 1e-6)
    assertClose(await model.readBufferAsync('w'), [.8], 1e-6)
    assertClose(await model.readBufferAsync('b'), [8], 0)
    await model.placeAsync(pg.device)
    assertClose(await model.readBufferAsync('w'), [.8], 1e-6)
    await model.dispose()
    assertClose(copied, [100], 0)
    rejected = false
    try { await model.readBufferAsync('w') } catch (_) { rejected = true }
    assert(rejected, 'disposed Model accepted a state read')
  } finally { await model.dispose() }
}

async function checkModelTrace(pg, Model) {
  const x = pg.Tensor.empty([1]), y = pg.Tensor.empty([1])
  // Computed state exercises async snapshot execution, not only host copying.
  const w = new pg.Tensor([1], { dtype: 'float32' }).add(1)
  const offset = new pg.Tensor([1], { dtype: 'float32' }).is_param_(false)
  let calls = 0
  const trace = String(pg.device).toLowerCase() === 'webgpu' ? Model.fromCallableAsync.bind(Model) : Model.fromCallable.bind(Model)
  const model = await trace(({ x }) => { calls++; return x.mul(w).add(offset) }, {
    inputs: { x }, targets: { y }, params: { w, offset },
    loss: (out, { y }) => ({ mse: out.sub(y).square().mean() })
  })
  try {
    assert(calls === 2, 'loss capture must construct evaluation and training forwards')
    model.setOptimizer(pg.OPTIM_SGD, .1, 0, 0, 0, 0)
    assertClose([await model.trainStepAsync({ x: new pg.Tensor([1], {dtype:'float32'}),
      y: new pg.Tensor([0], {dtype:'float32'}) })], [9], 1e-6)
    assertClose(await model.readBufferAsync('w'), [1.4], 1e-6)
    assertClose(await model.readBufferAsync('offset'), [1], 0)
    assert(model.bindings().some(row => row.name === 'offset' && row.role === 4), 'AUX role lost')
    const saved = await model.exportWeightsAsync({ includeOptimizer: false })
    assert(safetensorNames(saved).has('offset'), 'model-only export lost persistent AUX')
    assert(calls === 2, 'training re-invoked authoring code after train/eval capture')
    const objective = model.entrypoints().find(row => row.name === 'loss')
    assert(objective.objective === 'mse' && objective.inputs.join(',') === 'x,y', 'objective signature lost')
  } finally { await model.dispose() }
}

async function checkModelConstructor(pg, Model) {
  class Net {
    constructor() {
      this.weight = new pg.Tensor([2], { dtype: 'float32' })
      this.alias = this.weight
      this.offset = new pg.Tensor([1], { dtype: 'float32' }).is_param_(false)
    }
    forward({ x }) { return x.mul(this.weight).add(this.offset) }
  }
  const net = new Net()
  const options = { inputs: { x: pg.Tensor.empty([1]) }, targets: { y: pg.Tensor.empty([1]) },
    loss: (out, { y }) => out.sub(y).square().mean() }
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const model = gpu ? await Model.fromCallableAsync(net, options) : new Model(net, options)
  try {
    const roles = Object.fromEntries(model.bindings().map(b => [b.name, b.role]))
    assert(roles.weight === 0 && roles.alias === 0 && roles.offset === 4, 'constructor state roles')
    model.setOptimizer('sgd', .1)
    assertClose([await model.trainStepAsync({ x: [1], y: [0] })], [9], 1e-6)
    assertClose(await model.readBufferAsync('weight'), [1.4], 1e-6)
    assertClose(await net.weight.toArrayAsync(), [2], 0)
    const bytes = gpu ? await model.saveAsync({ includeOptimizer: false }) : model.save({ includeOptimizer: false })
    assert(bytes instanceof Uint8Array && bytes.length > 0, 'bundle save')
  } finally { await model.dispose() }
}

async function checkModelDispatch(pg, Model) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  for (const config of [compositionFixture, {
    format: 'poly.modeldef@1', type: 'sequential', seed: 42,
    input: { name: 'x', shape: [1, 2], dtype: 'float32' },
    layers: [{ name: 'dense', type: 'linear', out_features: 2 }], output: 'prediction'
  }]) {
    const factory = config.type === 'graph' ? 'Graph' : 'Sequential'
    let automatic, explicit
    try {
      if (gpu) {
        let rejected = false
        try { new Model(config) } catch (e) { rejected = /Async/.test(e.message) }
        assert(rejected, 'WebGPU constructor must identify the explicit async factory')
        automatic = await pg.models[factory + 'Async'](config)
      } else automatic = new Model(config)
      explicit = await pg.models[factory + (gpu ? 'Async' : '')](config)
      assert(JSON.stringify(automatic.bindings()) === JSON.stringify(explicit.bindings()), 'configuration bindings differ')
      const a = await automatic.forwardAsync({ x: new Float32Array([1, 2]) })
      const b = await explicit.forwardAsync({ x: new Float32Array([1, 2]) })
      for (const key of Object.keys(a)) assertClose(a[key], b[key], 0)
    } finally {
      if (automatic) await automatic.dispose()
      if (explicit) await explicit.dispose()
    }
  }
  const x = pg.Tensor.empty([1])
  const source = { forward: ({ x }) => x.add(99), selected: ({ x }) => x.mul(2) }
  const model = gpu
    ? await Model.fromCallableAsync(source.selected, { inputs: { x }, params: {} })
    : Model.fromCallable(source.selected, { inputs: { x }, params: {} })
  try { assertClose((await model.forwardAsync({ x: [3] })).output, [6], 0) }
  finally { await model.dispose() }
  for (const invalid of [{ layers: [1, 2] }, { nodes: [] },
    { format: 'poly.modeldef@2', type: 'graph' }, { format: 'poly.modeldef@1', type: 'unknown' }]) {
    let rejected = false
    try { new Model(invalid) } catch (_) { rejected = true }
    assert(rejected, 'constructor guessed an untagged/unknown configuration')
  }
  let rejected = false
  try { new Model(compositionFixture, { outputs: x }) } catch (e) { rejected = /combined/.test(e.message) }
  assert(rejected, 'configuration accepted conflicting Tensor bindings')
  class LazyNet {
    forward({ x }) {
      this.weight = new pg.Tensor([2], { dtype: 'float32' })
      return x.mul(this.weight)
    }
  }
  const lazy = gpu ? await Model.fromCallableAsync(new LazyNet(), { inputs: { x } })
    : new Model(new LazyNet(), { inputs: { x } })
  try { assert(lazy.bindings().some(b => b.name === 'weight' && b.role === 0), 'lazy parameter not collected') }
  finally { await lazy.dispose() }
}

async function checkCapturedStateSelection(pg) {
  const {Model, Tensor} = pg
  const x = Tensor.empty([1]), data = new Tensor(Float32Array.of(17, 18)), scale = new Tensor(Float32Array.of(2))
  const parents = new Map()
  let child, training, checkpoint, allOutputs
  try {
    child = await Model.fromCallableAsync(({x}) => ({fit:x.add(data), serve:x.mul(scale)}), {
      inputs:{x}, params:{data, scale}, entrypoints:[
        {name:'fit', inputs:['x'], outputs:['fit']},
        {name:'serve', inputs:['x'], outputs:['serve']},
        {name:'both', inputs:['x'], outputs:['fit','serve']},
      ],
    })
    for (const route of ['serve','both','discard','neither']) {
      const predict = ({x}) => {
        if (route === 'discard' || route === 'neither') child.call('fit', {x})
        if (route === 'neither') return x.mul(2)
        return child.call(route === 'both' ? 'both' : 'serve', {x}).serve
      }
      parents.set(route, await Model.fromCallableAsync(predict, {inputs:{x}}))
    }
    // Narrowing the parent's call signature still saves both returned outputs.
    allOutputs = await Model.fromCallableAsync(({x}) => child.call('both', {x}), {
      inputs:{x}, entrypoints:[{name:'forward', inputs:['x'], outputs:['serve']}],
    })
    // The first pass uses only scale. The loss also needs the earlier data
    // binding, so numbering the first pass prematurely would swap the weights.
    training = await Model.fromCallableAsync(({x}) => {
      const out = child.call('both', {x})
      return Tensor.training ? out.fit : out.serve
    }, {inputs:{x}, loss:out=>out.sum()})
    await child.dispose(); child = null
    await pg.collect()
    for (const [route, parent] of parents) {
      const restored = Model.load(await parent.saveAsync())
      try {
        await restored.placeAsync(String(pg.device).toUpperCase())
        assertClose((await restored.forwardAsync({x:Float32Array.of(3)})).output, [6], 0)
        const names = restored.bindings().map(b=>b.name).sort()
        const expected = route === 'neither' ? 'output,x' : '__model.0,output,x'
        assert(names.join() === expected, route + ' unexpected predictor state: ' + names)
        if (route !== 'neither') assertClose(await restored.readBufferAsync('__model.0'), [2], 0)
      } finally { await restored.dispose() }
    }
    const restored = Model.load(await allOutputs.saveAsync())
    try {
      await restored.placeAsync(String(pg.device).toUpperCase())
      const result = await restored.forwardAsync({x:Float32Array.of(3)})
      assert(Object.keys(result).join() === 'serve', 'unexpected entrypoint outputs')
      assertClose(result.serve, [6], 0)
      assert(restored.bindings().some(b=>b.name === 'fit'), 'missing returned fit output')
      assertClose(await restored.readBufferAsync('__model.0'), [17,18], 0)
    } finally { await restored.dispose() }
    checkpoint = Model.load(await training.saveAsync())
    await checkpoint.placeAsync(String(pg.device).toUpperCase())
    const inputs = {x:Float32Array.of(3)}
    assertClose((await checkpoint.forwardAsync(inputs)).output, [6], 0)
    assertClose((await checkpoint.callAsync('loss', inputs)).loss, [41], 0)
    assertClose(await checkpoint.readBufferAsync('__model.0'), [17,18], 0)
    assertClose(await checkpoint.readBufferAsync('__model.1'), [2], 0)
  } finally {
    await checkpoint?.dispose(); await training?.dispose(); await allOutputs?.dispose()
    for (const parent of parents.values()) await parent.dispose()
    await child?.dispose(); x.dispose(); data.dispose(); scale.dispose()
  }
}

async function checkModelCapturedCalls(pg) {
  const {Tensor, Model} = pg
  const x = Tensor.empty([1, 4]), w = new Tensor([[2,0,0,0],[0,2,0,0],[0,0,2,0],[0,0,0,2]], {dtype:'float32'})
  let child, parent, restored
  try {
    child = await Model.fromCallableAsync(({x}) => x.dot(w), {inputs:{x},params:{w}})
    const bytes = await child.saveAsync()
    await child.dispose()
    child = Model.load(bytes)
    await child.placeAsync(String(pg.device).toUpperCase())
    const author = ({x}) => {
      x = x.add(child.forward({x:Tensor.zeros([1,4], {dtype:'float32',buffer:false})}).output)
      for (let i=0;i<3;i++) x = child.forward({x}).output
      return x.shrink([[0,1],[0,2]])
    }
    let rejected = false
    try { await Model.fromCallableAsync(({x}) => { child.forward({x}); throw new Error('abort composition') }, {inputs:{x}}) }
    catch(e) { rejected = /abort composition/.test(e.message) }
    assert(rejected, 'failed composition was not reported')
    parent = await Model.fromCallableAsync(author, {inputs:{x}})
    assert(parent.paramCount === 1, 'child weights duplicated across calls')
    await child.writeBufferAsync('w', new Float32Array(16))
    assertClose((await parent.forwardAsync({x:new Float32Array([1,1,1,1])})).output,[8,8],0)
    const diagonal = new Float32Array(16)
    for (let i=0;i<4;i++) diagonal[i*5]=3
    await parent.writeBufferAsync('__model.0', diagonal)
    assertClose((await child.forwardAsync({x:new Float32Array([1,1,1,1])})).output,[0,0,0,0],0)
    for (let i=0;i<4;i++) diagonal[i*5]=2
    await parent.writeBufferAsync('__model.0', diagonal)
    await child.dispose(); child = null
    assertClose((await parent.forwardAsync({x:new Float32Array([1,1,1,1])})).output,[8,8],0)
    restored = Model.load(await parent.saveAsync())
    assertClose((await restored.forwardAsync({x:new Float32Array([2,2,2,2])})).output,[16,16],0)
  } finally {
    await restored?.dispose(); await parent?.dispose(); await child?.dispose()
    x.dispose(); w.dispose()
  }
}

async function checkModelTrainingThroughChild(pg) {
  const {Tensor, Model} = pg
  const x = Tensor.empty([1]), label = Tensor.empty([1])
  const weight = new Tensor([3], {dtype:'float32'}), outer = new Tensor([.2], {dtype:'float32'})
  let child, parent, restored
  try {
    child = await Model.fromCallableAsync(({x}) => x.mul(weight), {inputs:{x},params:{weight}})
    parent = await Model.fromCallableAsync(({x}) => {
      const a = child.forward({x:x.mul(outer)}).output
      const b = child.forward({x:x.mul(outer).mul(2)}).output
      return a.add(b)
    }, {inputs:{x},targets:{label},params:{outer},loss:(out,{label})=>out.sub(label).square().sum()})
    const bindings = parent.bindings()
    assert(bindings.find(b=>b.name==='outer').trainable, 'outer parameter was frozen')
    assert(!bindings.find(b=>b.name==='__model.0').trainable, 'child state became trainable')
    assert(bindings.filter(b=>b.name.startsWith('__model.')).length === 1, 'child state duplicated')
    await child.writeBufferAsync('weight', new Float32Array([7]))
    await child.dispose(); child = null
    await pg.collect()
    parent.setOptimizer('sgd',.001)
    const data = {x:new Float32Array([2]), label:new Float32Array([2])}
    let expected = Math.fround(.2)
    for (let i=0;i<5;i++) {
      const loss = (18*expected-2)**2
      expected -= .001*36*(18*expected-2)
      assertClose([await parent.trainStepAsync(data)], [loss], 3e-5)
      assertClose(await parent.readBufferAsync('outer'), [expected], 2e-6)
      assertClose(await parent.readBufferAsync('__model.0'), [3], 0)
    }
    restored = Model.load(await parent.saveAsync())
    await restored.placeAsync(String(pg.device).toUpperCase())
    restored.setOptimizer('sgd',.001)
    assert(!restored.bindings().find(b=>b.name==='__model.0').trainable, 'reload unfroze child')
    assertClose([await restored.trainStepAsync(data)], [await parent.trainStepAsync(data)], 1e-6)
    assertClose(await restored.readBufferAsync('__model.0'), [3], 0)
    assertClose(await outer.toArrayAsync(), [Math.fround(.2)], 0)
  } finally {
    await restored?.dispose(); await parent?.dispose(); await child?.dispose()
    x.dispose(); label.dispose(); weight.dispose(); outer.dispose()
  }
}

async function checkModelCapturedMatrixState(pg) {
  const {Tensor, Model} = pg
  for (const saved of [false, true]) for (const computed of [false, true]) {
    const x = Tensor.empty([3]), base = new Tensor([[1,2,3],[4,5,6]], {dtype:'float32'})
    const state = computed ? base.mul(2) : base, y = state.dot(x)
    let child, parent, restored
    const scale = computed ? 2 : 1, data = new Float32Array([1,2,3])
    try {
      child = await Model.fromTensors({inputs:{x},params:{state},outputs:{y}})
      assertClose((await child.forwardAsync({x:data})).y, [14*scale,32*scale], 0)
      if (saved) {
        const bytes = await child.saveAsync()
        await child.dispose()
        child = Model.load(bytes)
        await child.placeAsync(String(pg.device).toUpperCase())
      }
      // The child's current state may differ from its authored initializer.
      await child.writeBufferAsync('state', Float32Array.from([1,2,3,4,5,6], v=>v*scale*3))
      parent = await Model.fromCallableAsync(({x}) => {
        const a = child.forward({x}).y, b = child.forward({x:x.mul(2)}).y
        for (const value of [a,b]) {
          assert(JSON.stringify(pg.uop.shape(value.uopLogical)) === '[2]', 'lost logical state shape')
          assert(JSON.stringify(pg.uop.shape(value.uopPhysical)) === '[2]', 'lost physical state shape')
        }
        const y = a.add(b), [grad] = y.sum().gradient(x)
        return {y,grad}
      }, {inputs:{x}})
      assert(parent.paramCount === 1, 'computed state duplicated across calls')
      await child.writeBufferAsync('state', new Float32Array(6))
      await child.dispose(); child = null
      await pg.collect()
      restored = Model.load(await parent.saveAsync())
      await restored.placeAsync(String(pg.device).toUpperCase())
      for (const model of [parent,restored]) {
        const result = await model.forwardAsync({x:data})
        assertClose(result.y, [126*scale,288*scale], 0)
        assertClose(result.grad, [45*scale,63*scale,81*scale], 0)
      }
    } finally {
      await restored?.dispose(); await parent?.dispose(); await child?.dispose()
      y.dispose(); if (computed) state.dispose(); base.dispose(); x.dispose()
    }
  }
}

async function checkModelCapturedDevice(pg) {
  const {Tensor, Model} = pg
  const x = Tensor.empty([2], {device:'INTERP'})
  const w = new Tensor([2,3], {dtype:'float32',device:'INTERP'})
  let child, sibling, parent
  try {
    child = await Model.fromCallableAsync(({x}) => x.mul(w), {inputs:{x},params:{w}})
    await child.placeAsync('INTERP')
    sibling = await Model.fromCallableAsync(({x}) => x.add(1), {inputs:{x}})
    // A sibling's placement changes the default, not the child's storage.
    await sibling.placeAsync(String(pg.device).toUpperCase())
    parent = await Model.fromCallableAsync(({x}) => {
      const value = child.forward({x}).output
      return {value, token:value.sampleLogits({topK:2})}
    }, {inputs:{x}})
    assert(parent.bindings().some(b => b.name === '__rng.interp.seed'), 'composed sampling used the Runtime default instead of the child device')
    await child.dispose(); child = null
    const result = await parent.forwardAsync({x:new Float32Array([1,1])})
    assertClose(result.value,[2,3],0)
    assert(result.token[0] === 0 || result.token[0] === 1, 'invalid sampled code')
  } finally {
    await parent?.dispose(); await sibling?.dispose(); await child?.dispose()
    x.dispose(); w.dispose()
  }
}

async function checkModelCapturedOnnx(pg) {
  const item = onnxFixture.cases.find(row => row.name === 'mlp')
  const source = Uint8Array.from(atob(item.onnx), c => c.charCodeAt(0))
  const x = pg.Tensor.empty(item.inputs.x.shape)
  let child, parent
  try {
    child = pg.Model.fromONNX(source, {dimensions:item.dimensions})
    await child.placeAsync(String(pg.device).toUpperCase())
    parent = await pg.Model.fromCallableAsync(({x}) => {
      const logits = child.forward({x}).y
      return {scores:logits.add(1), token:logits.sampleLogits({topK:1})}
    }, {inputs:{x}})
    await child.dispose(); child = null
    const result = await parent.forwardAsync({x:Float32Array.from(item.inputs.x.values)})
    assertClose(result.scores, item.outputs.y.values.map(v=>v+1), 2e-5)
    const width = item.outputs.y.shape.at(-1)
    const expected = []
    for (let i=0;i<item.outputs.y.values.length;i+=width) {
      const row=item.outputs.y.values.slice(i,i+width)
      expected.push(row.indexOf(Math.max(...row)))
    }
    assertClose(result.token, expected, 0)
  } finally { await parent?.dispose(); await child?.dispose(); x.dispose() }
}

async function checkModelUsability(pg, Model) {
  const x = pg.Tensor.empty([1])
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const create = (fn, options) => gpu ? Model.fromCallableAsync(fn, options) : Model.fromCallable(fn, options)
  const model = await create(({x}) => ({prediction:x.mul(2)}), {inputs:{x}})
  try {
    const text = model.summary()
    assert(text.includes('prediction') && text.includes('float32[1]') && text.includes('forward'), 'missing model metadata')
    if (gpu) {
      const bytes = await model.saveAsync()
      const running = model.forwardAsync({x:[3]})
      let rejected = false
      try { Model.load(bytes) } catch (e) { rejected = /async/.test(e.message) }
      await running
      assert(rejected, 'bundle load entered suspended Wasm')
    }
    let called = false
    for (const [fn, loss] of [
      [async ({x}) => { called = true; return x }, undefined],
      [({x}) => { called = true; return x }, async out => out.mean()]
    ]) {
      let rejected = false
      try { await create(fn, {inputs:{x}, loss}) } catch (e) { rejected = /synchronous/.test(e.message) }
      assert(rejected && !called, 'async author/loss was invoked')
    }
    const policy = x.logicalPolicy
    let rejected = false
    try { await create(() => { throw new Error('author failed') }, {inputs:{x}}) }
    catch (e) { rejected = /author failed/.test(e.message) }
    assert(rejected && pg.Tensor.empty([1]).logicalPolicy === policy, 'failed capture changed logical policy')
    // Browser entrypoints must reject paths before attempting filesystem access.
    if (typeof process === 'undefined' || !process.versions || !process.versions.node) {
      rejected = false
      try { model.save('model.pgb') } catch (e) { rejected = /Node/.test(e.message) }
      assert(rejected, 'browser save accepted a filesystem path')
    }
  } finally { await model.dispose() }
}

async function checkRuntimeImports(pg, Model, createRuntime) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const x = pg.Tensor.empty([1]), w = new pg.Tensor([2], {dtype:'float32'})
  const live = new pg.Tensor([19], {dtype:'float32'})
  const options = {inputs:{x}, params:{w, alias:w}, entrypoints:[
    {name:'forward',inputs:['x'],outputs:['output']},
    {name:'double',inputs:['x'],outputs:['twice']}
  ]}
  const author = ({x}) => ({output:x.mul(w),twice:x.mul(w).mul(2)})
  const source = gpu ? await Model.fromCallableAsync(author, options)
    : Model.fromCallable(author, options)
  const models = [source]
  const read = m => gpu ? m.readBufferAsync('w') : m.readBuffer('w')
  const forward = m => gpu ? m.forwardAsync({x:[3]}) : m.forward({x:[3]})
  try {
    const bytes = gpu ? await source.saveAsync() : source.save()
    const a = Model.load(bytes), b = Model.fromBundle(bytes)
    models.push(a, b)
    if (gpu) await a.writeBufferAsync('alias', new Float32Array([7]))
    else a.writeBuffer('alias', new Float32Array([7]))
    assertClose(await read(a), [7], 0)
    assertClose((await forward(b)).output, [6], 0)
    assertClose((await forward(source)).output, [6], 0)
    const c = Model.load(await b.saveAsync())
    models.push(c)
    assertClose((await c.callAsync('double',{x:[3]})).twice,[12],0)
    await b.writeBufferAsync('alias',new Float32Array([11]))
    assertClose((await c.callAsync('double',{x:[3]})).twice,[12],0)
    assertClose((await c.forwardAsync({x:[3]})).output,[6],0)
    for (const n of [0, 31, Math.floor(bytes.length/2), bytes.length-1]) {
      let rejected = false
      try { Model.load(bytes.slice(0, n)) } catch { rejected = true }
      assert(rejected, 'truncated import accepted')
    }
    await a.dispose()
    pg.collect()
    assertClose((await forward(b)).output, [33], 0)
    assertClose((await c.callAsync('double',{x:[3]})).twice,[12],0)
    assertClose(gpu ? await live.toArrayAsync() : live.toArray(), [19], 0)
    // Other tests' deferred finalizers must not change this measurement's
    // baseline. The isolated runtime contains only explicitly owned objects.
    const runtime = await createRuntime()
    const held = new runtime.Tensor([19], {dtype:'float32'})
    try {
      // Readback creates a GC-owned contiguous wrapper. Do not include that
      // temporary in this import-lifetime baseline; check held's value below.
      await held.realizeAsync()
      runtime.clearScheduleCache(); runtime.collect()
      const fields = ['bufferOwnedBytes', 'bufferEntries', 'tensorRecords']
      const baseline = runtime.stats().coreStats
      assert(baseline.tensorRecords === 1, 'baseline must contain only the held Tensor')
      for (let i = 0; i < 8; i++) {
        const loaded = runtime.Model.load(bytes)
        try {
          assertClose((await loaded.forwardAsync({x:[3]})).output, [6], 0)
          await loaded.writeBufferAsync('alias', new Float32Array([7]))
          assertClose(await loaded.readBufferAsync('w'), [7], 0)
        } finally { await loaded.dispose() }
        runtime.clearScheduleCache(); runtime.collect()
        const current = runtime.stats().coreStats
        for (const field of fields)
          assert(current[field] === baseline[field],
            `import/dispose retained ${field}: ${baseline[field]} -> ${current[field]}`)
      }
      assertClose(await held.toArrayAsync(), [19], 0)
    } finally { held.dispose(); await runtime.dispose() }
  } finally {
    for (const model of models) await model.dispose()
    x.dispose(); w.dispose(); live.dispose()
  }
}

async function checkTabularTraining(pg) {
  for (const row of require('../../test/fixtures/tabm_training.json').cases) {
    const model = await pg.models.TabMAsync(row.config)
    try {
      for (const [name, param] of Object.entries(row.params))
        await model.writeBufferAsync(name, new Float32Array(param.values))
      model.setOptimizer('adamw',.01,.8,.9,1e-6,.03)
      await model.setOptimizerGroupsAsync([{params:Object.keys(row.params),lr:.01,weight_decay:.03}])
      for (const step of row.steps) {
        const x = new Float32Array(step.x.flat()), y = new Float32Array(step.y.flat())
        assertClose((await model.callAsync('members',{x})).members,step.members,3e-5)
        assert(Math.abs(await model.trainStepAsync({x,y})-step.loss)<3e-5,'official TabM training loss')
        for (const [name, expected] of Object.entries(step.updated))
          assertClose(await model.readBufferAsync(name),expected,3e-5)
      }
    } finally { await model.dispose() }
  }
  const model = await pg.models.TabMAsync({layers:[1,1],n_ensemble:2,batch_size:4,loss:'mse'})
  try {
    await model.writeBufferAsync('output.weight',new Float32Array([1,3]))
    await model.writeBufferAsync('output.bias',new Float32Array(2))
    const x = new Float32Array([1,1]), y = new Float32Array(2)
    assertClose((await model.forwardAsync({x})).output,[2,2],1e-6)
    assertClose((await model.callAsync('members',{x})).members,[1,3,1,3],1e-6)
    assertClose((await model.callAsync('loss',{x,y})).loss,[5],1e-6)
    model.setOptimizer('adam',.1)
    await model.trainStepAsync({x,y})
    const moment = await model.readBufferAsync('optim.adam.m.output.weight')
    await model.setLearningRateAsync(.01)
    assertClose(await model.readBufferAsync('optim.adam.m.output.weight'),moment,0)
    await model.trainStepAsync({x,y})
    const before = await model.readBufferAsync('output.weight')
    await model.setLearningRateAsync(0)
    await model.trainStepAsync({x,y})
    assertClose(await model.readBufferAsync('output.weight'),before,0)
    let rejected = false
    try { await model.setLearningRateAsync(-1) } catch { rejected = true }
    assert(rejected,'negative learning rate accepted')
    model.setOptimizer('adamw', .1)
    await model.setOptimizerGroupsAsync([{params:['output.weight'],lr:.01,weight_decay:.1},
                                         {params:['output.bias'],lr:0}])
    await model.trainStepAsync({x,y})
    const savedMoment = await model.readBufferAsync('optim.adam.m.output.weight')
    const savedWeight = await model.readBufferAsync('output.weight')
    await model.setOptimizerGroupsAsync([{params:['output.weight'],lr:0,weight_decay:.3},
                                         {params:['output.bias'],lr:.04}])
    assertClose(await model.readBufferAsync('optim.adam.m.output.weight'),savedMoment,0)
    await model.trainStepAsync({x,y})
    assertClose(await model.readBufferAsync('output.weight'),savedWeight,0)
    rejected = false
    try { await model.setOptimizerGroupsAsync([{params:['output.weight']}]) } catch { rejected = true }
    assert(rejected,'incomplete optimizer groups accepted')
    const restored = await pg.Model.load(await model.saveAsync())
    try {
      restored.setOptimizer('adamw', .1)
      const weight = await restored.readBufferAsync('output.weight')
      rejected = false
      try { await restored.trainStepAsync({x,y}) }
      catch (error) { rejected = /reapply optimizer groups/.test(error.message) }
      assert(rejected,'loaded groups silently replaced by global optimizer settings')
      assertClose(await restored.readBufferAsync('output.weight'),weight,0)
      await restored.setOptimizerGroupsAsync([{params:['output.weight','output.bias'],lr:0}])
      await restored.trainStepAsync({x,y})
      assertClose(await restored.readBufferAsync('output.weight'),weight,0)
      rejected = false
      try { await restored.setOptimizerGroupsAsync([{params:['misspelled']}]) }
      catch (error) { rejected = /unknown parameter 'misspelled'/.test(error.message) }
      assert(rejected,'group error lost the C diagnostic')
    } finally { await restored.dispose() }
  } finally { await model.dispose() }
  for (const embedding of [undefined, {type:'linear_relu',d_embedding:3},
                           {type:'piecewise_linear',d_embedding:3,bins:[[-1,0,2],[0,2]]}]) {
    const spec = {layers:[2,4,1],n_ensemble:2,batch_size:4,loss:'mse',seed:123,dropout:.5}
    if (embedding) spec.num_embeddings = embedding
    const a = await pg.models.TabMAsync(spec), b = await pg.models.TabMAsync(spec)
    let restored
    try {
      a.setOptimizer('sgd', .01); b.setOptimizer('sgd', .01)
      const counter = a.bindings().find(x=>x.name.endsWith('.counter')).name
      let draws = 0
      for (const size of [4,1,3,4]) {
        const x = new Float32Array(size*2).fill(.4), y = new Float32Array(size)
        assertClose((await a.forwardAsync({x})).output,(await b.forwardAsync({x})).output,0)
        const la = await a.trainStepAsync({x,y}), lb = await b.trainStepAsync({x,y})
        assert(Math.abs(la-lb)<1e-6,'seeded TabM training differs')
        draws += size*2*4
        assertClose(await a.readBufferAsync(counter),[draws,0],0)
        const prediction = (await a.forwardAsync({x})).output
        assertClose((await a.forwardAsync({x})).output,prediction,0)
        assertClose(await a.readBufferAsync(counter),[draws,0],0)
      }
      restored = pg.Model.load(await a.saveAsync()); restored.setOptimizer('sgd', .01)
      const io = {x:new Float32Array(6).fill(.4),y:new Float32Array(3)}
      const la = await a.trainStepAsync(io), lb = await restored.trainStepAsync(io)
      assert(Math.abs(la-lb)<1e-6,'restored TabM RNG differs')
      assertClose((await a.forwardAsync({x:io.x})).output,(await restored.forwardAsync({x:io.x})).output,1e-6)
    } finally { if(restored) await restored.dispose(); await b.dispose(); await a.dispose() }
  }
  for (const [family,spec] of [['MLP',{layers:[1,2]}],['TabM',{layers:[1,2],n_ensemble:2}],
                              ['NAM',{n_features:1,hidden_sizes:[],n_outputs:2}]]) {
    const model = await pg.models[family+'Async']({...spec,batch_size:2,loss:'pinball',quantiles:[.25,.75]})
    try {
      const losses = await model.fitAsync({x:new Float32Array([1,2,3]),y:new Float32Array([0,1,2])},
        {batchSize:2,remainder:'keep',optimizer:'adam',lr:.01})
      assert(losses.length===2 && losses.every(Number.isFinite),'partial-batch quantile training')
      const saved = await model.saveAsync(), restored = pg.Model.load(saved)
      try { assertClose((await restored.forwardAsync({x:[2]})).output,
                        (await model.forwardAsync({x:[2]})).output,1e-6) }
      finally { await restored.dispose() }
    } finally { await model.dispose() }
  }
}

async function checkFamilyRuntimeOwnership(pg) {
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  const live = new pg.Tensor([19], {dtype:'float32'})
  const specs = [
    ['MLP', {layers:[2, 3, 1]}],
    ['TabM', {layers:[2, 3, 1], n_ensemble:2}],
    ['NAM', {n_features:2, hidden_sizes:[3], n_outputs:1}],
  ]
  try {
    for (const [name, spec] of specs) {
      const beforeStats = pg.stats().coreStats
      const a = pg.models[name](spec), b = pg.models[name](spec)
      try {
        assert(pg.stats().coreStats.tensorRecords === beforeStats.tensorRecords,
          'family retained construction Tensor wrappers')
        const parameter = a.paramName(0)
        const before = await b.readBufferAsync(parameter)
        await a.writeBufferAsync(parameter, new Float32Array(before.length).fill(7))
        assertClose(await b.readBufferAsync(parameter), before, 0)
        const expected = await b.forwardAsync({x:[1, 2]})
        // Tensor I/O checks actual C context ownership. Net buffer counts can
        // fall when a factory allocation collects previously retired storage.
        const input = new pg.Tensor([[1, 2]], {dtype:'float32'})
        let tensorOutputs
        try {
          tensorOutputs = await b.forwardAsync({x:input})
          assertClose(await tensorOutputs.output.toArrayAsync(), expected.output, 0)
        } finally {
          if (tensorOutputs) for (const output of Object.values(tensorOutputs)) output.dispose()
          input.dispose()
        }
        await a.dispose()
        pg.collect()
        assertClose((await b.forwardAsync({x:[1, 2]})).output, expected.output, 0)
        assertClose(gpu ? await live.toArrayAsync() : live.toArray(), [19], 0)
        // Reject before entering a Wasm module suspended on the host bridge.
        pg._activeAsync++
        try {
          let rejected = false
          try { pg.models[name](spec) } catch (e) { rejected = /idle/.test(e.message) }
          assert(rejected, 'factory entered a busy Runtime')
        } finally { pg._activeAsync-- }
      } finally { await a.dispose(); await b.dispose() }
    }
  } finally { live.dispose() }
}

async function checkSparseBufferAndScalarSlots(pg) {
  const x = pg.Tensor.empty([pg.uop.variable('abi_batch', 1, 2).bind(1), 1], {dtype: 'float32'})
  const z = pg.Tensor.empty([2, 1], {dtype: 'float32'}).is_param_(false)
  let model
  try {
    await z.copyFromAsync(new Float32Array([-1, 1]))
    model = await pg.Model.fromCallableAsync(({x}) => {
      const k = z.sub(x.transpose()).square().mul(-.5).exp()
      const zz = z.sub(z.transpose()).square().mul(-.5).exp()
      const l = zz.add(pg.Tensor.eye(2, {dtype: 'float32'}).mul(1e-5)).cholesky()
      return {projection: l.triangularSolve(k)}
    }, {inputs: {x}, params: {z}})
    const rho = Math.exp(-2), l00 = Math.sqrt(1 + 1e-5), l10 = rho / l00
    const l11 = Math.sqrt(1 + 1e-5 - l10 * l10)
    const full = [1 / l00, rho / l00, (rho - l10 / l00) / l11, (1 - l10 * rho / l00) / l11]
    for (const n of [2, 1, 2]) {
      const result = await model.callAsync('forward', {x: {data: new Float32Array(n === 2 ? [-1, 1] : [-1]), shape: [n, 1]}})
      assertClose(result.projection, n === 2 ? full : [full[0], full[2]], 2e-6)
    }
  } finally {
    if (model) await model.dispose()
    x.dispose()
    z.dispose()
  }
}

async function checkModelTrainingDiagnosticStatus(pg) {
  const x = pg.Tensor.empty([1]), y = pg.Tensor.empty([1])
  const weight = new pg.Tensor([1], {dtype: 'float32'})
  const model = await pg.Model.fromCallableAsync(({x}) => x.mul(weight), {
    inputs: {x}, targets: {y}, params: {weight},
    loss: (result, {y}) => result.sub(y).square().mean()
  })
  const api = pg._core.model, original = api.trainStep
  const input = {x: Float32Array.of(1), y: Float32Array.of(0)}
  const gpu = String(pg.device).toLowerCase() === 'webgpu'
  try {
    model.setOptimizer(pg.OPTIM_SGD, .1)
    const methods = ['trainStepAsync', 'fitAsync', ...(!gpu ? ['trainStep', 'fit'] : [])]
    for (const method of methods) {
      for (const diagnostic of [1, NaN, Infinity]) {
        await model.writeBufferAsync('weight', Float32Array.of(1))
        let calls = 0
        // Exercise a real update, then substitute only its diagnostic. WGSL
        // nonfinite arithmetic cannot define the wrapper's status contract.
        api.trainStep = function (...args) {
          calls++
          const result = original.apply(this, args)
          const diagnosticAfterSuccess = value => {
            assert(value !== null, 'underlying training step failed')
            return diagnostic
          }
          return result && typeof result.then === 'function'
            ? result.then(diagnosticAfterSuccess) : diagnosticAfterSuccess(result)
        }
        const result = await model[method](input)
        const loss = method.startsWith('fit') ? result[0] : result
        assert(Object.is(loss, diagnostic), `${method} changed a successful diagnostic`)
        assert(calls === 1, `${method} retried the update`)
        assertClose(await model.readBufferAsync('weight'), [.8], 1e-6)
      }
      api.trainStep = original
      await model.writeBufferAsync('weight', Float32Array.of(1))
      let rejected = false
      try { await model[method]({unknown: Float32Array.of(1)}) } catch (_) { rejected = true }
      assert(rejected, `${method} accepted invalid bindings`)
      assertClose(await model.readBufferAsync('weight'), [1], 0)
    }
    if (!gpu) {
      await model.writeBufferAsync('weight', Float32Array.of(1))
      const loss = await model.trainStepAsync({x: Float32Array.of(1), y: Float32Array.of(NaN)})
      assert(Number.isNaN(loss), 'computed NaN diagnostic was not returned')
      assert(Number.isNaN((await model.readBufferAsync('weight'))[0]), 'computed update did not execute')
    }
  } finally {
    api.trainStep = original
    await model.dispose()
    await x.dispose(); await y.dispose(); await weight.dispose()
  }
}

async function checkModelExportFlags(pg) {
  const tensors = [3, 5, 7].map(v => new pg.Tensor([v], {dtype: 'float32'}))
  let model
  try {
    for (const t of tensors) await t.realizeAsync()
    const [offset, scratch, moment] = tensors
    const out = offset.add(scratch).add(moment)
    model = await pg.Model.fromBindingsAsync([
      {name: 'offset', role: 'aux', tensor: offset},
      {name: 'scratch', role: 'aux', tensor: scratch, flags: 1},
      {name: 'moment', role: 'aux', tensor: moment, flags: 2},
      {name: 'out', role: 'output', tensor: out}
    ], [{name: 'forward', inputs: [], outputs: ['out']}])
    const names = bytes => [...safetensorNames(bytes)].sort().join(',')
    assert(names(await model.exportWeightsAsync({includeOptimizer: false})) === 'offset', 'local flags lost')
    assert(names(await model.exportWeightsAsync()) === 'moment,offset', 'default flags lost')
    await model.importWeightsAsync(await model.exportWeightsAsync())
    for (const includeOptimizer of [false, true]) {
      const restored = await pg.Model.load(await model.saveAsync({includeOptimizer}))
      try { assertClose((await restored.forwardAsync({})).out, [includeOptimizer ? 10 : 3], 0) }
      finally { await restored.dispose() }
    }
    await model.dispose(); model = null
    await out.dispose()
    const hidden = offset.add(1)
    tensors.push(hidden)
    model = await pg.Model.fromBindingsAsync([
      {name: 'hidden', role: 'aux', tensor: hidden, flags: 1},
      {name: 'saved', role: 'aux', tensor: moment},
      {name: 'out', role: 'output', tensor: hidden}
    ], [{name: 'forward', inputs: [], outputs: ['out']}])
    assert(names(await model.exportWeightsAsync()) === 'saved', 'partial export rejected')
    let error
    try { await model.saveAsync() } catch (e) { error = e }
    assert(error && /omits required state 'hidden'/.test(error.message), 'unrestorable bundle accepted')
    assertClose((await model.forwardAsync({})).out, [4], 0)
  } finally {
    if (model) await model.dispose()
    for (const t of tensors) await t.dispose()
  }
}

async function checkModelExportErrors(pg) {
  const weight = new pg.Tensor([1], {dtype: 'float32'}).cast('fp8e4m3')
  const bias = new pg.Tensor([3], {dtype: 'float32'})
  let model
  try {
    model = await pg.Model.fromCallableAsync(() => weight.cast('float32').add(bias),
      {params: {unsupported: weight, bias}})
    for (const method of ['exportWeightsAsync', 'saveAsync']) {
      let rejected = false
      try { await model[method]() } catch (e) { rejected = /unsupported.*dtype/.test(e.message) }
      assert(rejected, `${method} silently dropped persistent state`)
    }
    assertClose(await model.readBufferAsync('bias'), [3], 0)
  } finally {
    if (model) await model.dispose()
    await weight.dispose(); await bias.dispose()
  }
  const reserved = new pg.Tensor([3], {dtype: 'float32'})
  let named
  try {
    named = await pg.Model.fromCallableAsync(() => reserved.mul(2), {params: {__metadata__: reserved}})
    for (const method of ['exportWeightsAsync', 'saveAsync']) {
      let rejected = false
      try { await named[method]() } catch (e) { rejected = /reserved.*__metadata__/.test(e.message) }
      assert(rejected, `${method} accepted the reserved tensor name`)
    }
    assertClose((await named.forwardAsync({})).output, [6], 0)
  } finally {
    if (named) await named.dispose()
    await reserved.dispose()
  }
}

async function runModelRuntimeTests(pg, createRuntime) {
  const Model = pg.Model
  const { MLP, TabM, NAM } = pg.models
  const testFilter = testFilterFor(pg)
  let passed = 0
  let failed = 0

  if (!pg.supportsModel) {
    console.log('\n== Model ==')
    console.log('  [SKIP] core does not expose PolyModel runtime yet')
    return { passed: 0, failed: 0 }
  }

  async function test(name, fn) {
    if (testFilter && !name.includes(testFilter)) return
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  console.log('\n== Model ==')

  await test('Model training diagnostic status', () => checkModelTrainingDiagnosticStatus(pg))
  await test('Model export errors preserve persistent state', () => checkModelExportErrors(pg))
  await test('Model export flags and bundle selection', () => checkModelExportFlags(pg))

  await test('Model sparse buffer and scalar PARAM slots', () => checkSparseBufferAndScalarSlots(pg))

  await test('Model packed GEMM mutation and portable bundle', () => checkPackedGemmModel(pg))
  await test('Model incremental HF disposal during source reads', () => checkIncrementalHFDisposal(createRuntime))
  await test('Model portable GEMM selection', () => checkPortableGemmModel(createRuntime))
  await test('Model opt-in Wasm GEMM numerical policy and opt-out', () => checkWasmGemmNumerics(createRuntime))
  await test('Model interval sum selection and portable gradients', () => checkIntervalSum(createRuntime))
  await test('Model CPU attention probabilities', () => checkCpuAttentionModel(pg))
  await test('Model contract errors and canonical round trip', () => checkModelContractErrors(pg))
  await test('Model ONNX reference graphs and bundle round trips', () => checkOnnxImport(pg))
  await test('Model registered family dispatch', () => checkFamilyRegistry(pg))

  await test('Model checkpoint replacement uses queued readback', () => checkModelCheckpointReplacement(pg))
  await test('Model checkpoint replacement requires persistent state', () => checkPersistentCheckpointReplacement(pg))
  await test('Model stateful capture shares train eval state', () => checkModelStatefulCapture(pg))
  await test('Model captured calls share weights and own imported graphs', () => checkModelCapturedCalls(pg))
  await test('Model captured state follows the selected outputs', () => checkCapturedStateSelection(pg))
  await test('Model captured matrix state preserves shapes and gradients', () => checkModelCapturedMatrixState(pg))
  await test('Model captured ONNX calls compose on-device sampling', () => checkModelCapturedOnnx(pg))
  await test('Model training through frozen child state', () => checkModelTrainingThroughChild(pg))
  await test('Model captured calls preserve the child device', () => checkModelCapturedDevice(pg))
  await test('Model stateful capture owns resumable RNG', () => checkModelCaptureRng(pg))
  await test('Model stateful capture restores failures and rejects async execution', () => checkModelCaptureFailure(pg))
  await test('Model copied storage exact writes and objective selection', () => checkModelStorageObjectives(pg, Model))
  await test('Model codecs reject malformed bytes before publication', () => checkModelCodecRejection(pg))
  await test('Model quantized weights match pinned GGUF bit planes', () => checkQuantizedModelWeights(pg))

  await test('Model composition factories share C construction', () => checkCompositionFactories(pg))
  await test('Model bounded components match pinned Tensor programs', () => checkBoundedComponents(pg))
  await test('Model integer controls survive portable import', () => checkIntegerControls(pg))
  await test('Model cached Llama partition reset and import', () => checkCachedLlama(pg))
  await test('Whisper internal caches sampling and bounds', () => checkWhisperCaches(pg))
  await test('Model composition catalogue and named target objective', () => checkCompositionCatalogue(pg))
  await test('Model description explicit gradients', () => checkDescriptionGradient(pg))
  await test('Model description state writes and deferred readback', () => checkDescriptionState(pg))
  await test('Model tied Adam placement freeze and checkpoint', () => checkTiedAdamCheckpoint(pg))
  await test('Model constructor collects object state', () => checkModelConstructor(pg, Model))
  await test('Model constructor dispatch and explicit factories', () => checkModelDispatch(pg, Model))
  await test('Model portable Tensor gradients and construction errors', () => checkPortableGradient(pg))
  await test('Model usability summary and capture failures', () => checkModelUsability(pg, Model))
  await test('Model runtime imports isolation and failure', () => checkRuntimeImports(pg, Model, createRuntime))
  await test('Model family runtime ownership', () => checkFamilyRuntimeOwnership(pg))
  await test('Tabular member objectives partial batches and learning rate', () => checkTabularTraining(pg))
  await test('Llama family reference and shared import', () => checkLlamaFamily(pg))
  await test('Qwen rotary state and shared import', () => checkQwenRotaryState(pg))
  await test('Vision models reference and portable state', () => checkVisionModels(pg))
  await test('PyTorch checkpoint shared loader and portable state', () => checkTorchCheckpoint(pg))
  await test('EmbeddingGemma2 text/image/audio reference and portable state', () => checkEmbeddingGemma2(pg))
  await test('Qwen3.5 text prefill dtype masks and portable state', () => checkQwen35Text(pg))
  await test('Qwen3.5 composite checkpoints logits and fused sampling', () => checkQwen35Generation(pg))
  await test('Qwen3.5 packed images cached generation and admission', () => checkQwen35Image(pg))
  await test('Incremental HF range loading and failure ownership', () => checkIncrementalHF(pg))
  await test('Model application metadata namespaces', () => checkApplicationMetadata(pg))
  await test('Late embeddings public composition and document masking', () => checkLateEmbeddings(pg))
  for (const dtype of ['float32', 'bfloat16'])
    await test(`Qwen3.5 ${dtype} cache prefill decode and reset`, () => checkQwen35Cache(pg, dtype))
  await test('Model Tensor I/O owns device results', () => checkModelTensorIO(pg))
  await test('Model WebGPU batch failure preserves independent values', () => checkModelBatchFailure(pg))
  await test('Model WebGPU later chunk failure preserves independent values', () => checkModelBatchFailure(pg, true))
  await test('Model WebGPU host collection validation failure', async () => {
    await checkModelBatchFailure(pg, false, true)
    await checkModelBatchFailure(pg, true, true)
  })
  await test('Model variable shapes preserve results and portable signatures', () => checkModelVariableShapes(pg))
  await test('Model output metadata caching preserves live shapes and snapshots', () => checkModelOutputMetadata(pg))
  if (String(pg.device).toLowerCase()==='webgpu')
    await test('Model WebGPU readback staging reuse failure and disposal', () => checkWebGPUReadbackStaging(createRuntime))
  await test('Tokenizer GGUF and JSON byte BPE', () => checkTokenizerJSON(pg))
  await test('Model empty bindings reject before input writes', () => checkModelEmptyInputAdmission(pg))
  await test('Model minibatches match explicit training steps', () => checkModelMinibatches(pg))
  await test('Model bounded minibatches and Tensor datasets', () => checkModelBoundedMinibatches(pg))
  await test('Model trace seals independent state with named loss', () => checkModelTrace(pg, Model))
  await test('Model state snapshot isolates author and other Models', () => checkModelAuthorStateOwnership(pg))

  await test('generic call validates signature and returns selected outputs', async () => {
    await checkCallSignatureAndSelectedOutputs(pg, Model)
  })

  await test('scalar rank8 and shared multi-output round trip', async () => {
    const scalarX = pg.Tensor.empty([])
    const scalarW = pg.Tensor.full([], 3, { dtype: 'float32' })
    const scalar = await Model.fromTensors({
      inputs: { x: scalarX }, outputs: { output: scalarX.mul(scalarW) },
      params: { w: scalarW }
    })
    let scalarRestored = null
    try {
      scalarRestored = Model.fromIR(scalar.exportIR(), await scalar.exportWeights())
      const result = await scalarRestored.forward({ x: new Float32Array([2]) })
      assertClose(result.output, [6], 0)
      assert(
        JSON.stringify(scalarRestored.bufShape(scalarRestored.findBuf('output'))) === '[]',
        'scalar output shape must remain []'
      )
    } finally {
      if (scalarRestored) scalarRestored.dispose()
      scalar.dispose()
    }

    const shape = [1, 1, 1, 1, 1, 1, 1, 1]
    const x = pg.Tensor.empty(shape)
    const w = pg.Tensor.ones(shape, {})
    const shared = x.add(w)
    const source = await Model.fromTensors({
      inputs: { x },
      outputs: { plus: shared.add(1), minus: shared.sub(1) },
      params: { w }
    })
    let restored = null
    try {
      restored = Model.fromIR(source.exportIR(), await source.exportWeights())
      const result = await restored.forward({ x: new Float32Array([2]) })
      assertClose(result.plus, [4], 0)
      assertClose(result.minus, [2], 0)
      assert(
        JSON.stringify(restored.bufShape(restored.findBuf('plus'))) === JSON.stringify(shape),
        'rank-8 output shape was not preserved'
      )
    } finally {
      if (restored) restored.dispose()
      source.dispose()
    }
  })

  await test('duplicate ABI storage alias fails closed like TinyJit', async () => {
    const x = pg.Tensor.empty([2])
    let error = null
    try {
      const unexpected = await Model.fromTensors({
        inputs: { a: x, b: x }, outputs: { output: x.add(x) }
      })
      unexpected.dispose()
    } catch (err) {
      error = err
    }
    assert(error, 'duplicate ABI storage must be rejected')
  })

  await test('dynamic input alias with persistent state fails closed', async () => {
    const x = pg.Tensor.empty([2])
    let error = null
    try {
      const unexpected = await Model.fromTensors({
        inputs: { x }, outputs: { output: x.add(x) }, params: { w: x }
      })
      unexpected.dispose()
    } catch (err) {
      error = err
    }
    assert(error, 'dynamic input must not alias persistent state')
  })

  await test('output alias of dynamic input round trips', async () => {
    const x = pg.Tensor.empty([2])
    const source = await Model.fromTensors({ inputs: { x }, outputs: { output: x } })
    let restored = null
    try {
      restored = Model.fromIR(source.exportIR())
      const value = new Float32Array([3, 4])
      assertClose((await source.forward({ x: value })).output, value, 0)
      assertClose((await restored.forward({ x: value })).output, value, 0)
    } finally {
      if (restored) restored.dispose()
      source.dispose()
    }
  })

  await test('named partial view state fails closed', async () => {
    const base = new pg.Tensor([1, 2, 3, 4], { dtype: 'float32' })
    const view = base.shrink([[1, 3]])
    const x = pg.Tensor.empty([2])
    let error = null
    try {
      const unexpected = await Model.fromTensors({
        inputs: { x }, outputs: { output: x.add(view) }, params: { base, view }
      })
      unexpected.dispose()
    } catch (err) {
      error = err
    }
    assert(error, 'named partial view storage must be rejected')
  })

  await test('input-dependent named state effect fails closed', async () => {
    const x = pg.Tensor.empty([1])
    const w = new pg.Tensor([1], { dtype: 'float32' })
    const output = w.assign(w.add(x))
    let error = null
    try {
      const unexpected = await Model.fromTensors({
        inputs: { x }, outputs: { output }, params: { w }
      })
      unexpected.dispose()
    } catch (err) {
      error = err
    }
    assert(error, 'input-dependent named state effect must be rejected')
  })

  await test('stochastic output requires named RNG state', async () => {
    pg.Tensor.manual_seed(123)
    const x = pg.Tensor.empty([2])
    let error = null
    try {
      const unexpected = await Model.fromTensors({
        inputs: { x }, outputs: { output: x.add(pg.Tensor.rand(2)) }
      })
      unexpected.dispose()
    } catch (err) {
      error = err
    }
    assert(error, 'stochastic output without named RNG state must be rejected')
  })

  await test('state traversal preserves diamond aliases and stops cycles', async () => {
    const shared = new pg.Tensor([1, 2], { dtype: 'float32' })
    const root = { left: { weight: shared }, right: { weight: shared } }
    root.self = root
    const state = pg.nn.getStateDict(root)
    assert(
      JSON.stringify(Object.keys(state)) === JSON.stringify(['left.weight', 'right.weight']),
      `unexpected state paths: ${Object.keys(state)}`
    )
    assert(state['left.weight'] === state['right.weight'], 'alias paths must retain one Tensor')
    const params = pg.nn.getParameters(root)
    assert(params.length === 2, `unexpected parameter count: ${params.length}`)
    assert(params[0] === shared && params[1] === shared, 'parameter aliases must match state paths')
  })

  await test('float16 Model state preserves exact storage bits', async () => {
    const w = new pg.Tensor([1.5, -2], { dtype: 'float16' })
    const x = pg.Tensor.empty([2], { dtype: 'float16' })
    const inst = await Model.fromTensors({
      inputs: { x },
      outputs: { output: x.add(w) },
      params: { w }
    })
    try {
      assert(inst.paramDtype(0) === 'float16', `unexpected dtype ${inst.paramDtype(0)}`)
      const raw = await inst.paramData(0)
      assert(raw instanceof Uint16Array, `expected Uint16Array, got ${raw.constructor.name}`)
      assert(raw.length === 2 && raw[0] === 0x3e00 && raw[1] === 0xc000,
        `unexpected float16 bits: ${Array.from(raw)}`)
      const restored = Model.fromIR(inst.exportIR(), await inst.exportWeights())
      try {
        assert(restored.paramDtype(0) === 'float16', 'restored dtype must remain float16')
        const restoredRaw = await restored.paramData(0)
        assert(restoredRaw instanceof Uint16Array,
          'restored float16 state must remain raw Uint16Array')
        assert(restoredRaw[0] === 0x3e00 && restoredRaw[1] === 0xc000,
          `unexpected restored bits: ${Array.from(restoredRaw)}`)
      } finally {
        restored.dispose()
      }
    } finally {
      inst.dispose()
    }
  })

  await test('typed Model state round trips exact storage bytes', async () => {
    const cases = [
      ['float64', [1.25, -2.5], Float64Array],
      ['int32', [1, -2], Int32Array],
      ['uint8', [1, 255], Uint8Array],
      ['bool', [true, false], Uint8Array],
      ['bfloat16', [1.5, -2], Uint16Array]
    ]
    for (const [dtype, values, ArrayType] of cases) {
      const w = new pg.Tensor(values, { dtype })
      const x = pg.Tensor.empty([2], { dtype })
      const source = await Model.fromTensors({
        inputs: { x }, outputs: { output: x }, params: { w }
      })
      try {
        const restored = Model.fromIR(source.exportIR(), await source.exportWeights())
        try {
          const before = await source.paramData(0)
          const after = await restored.paramData(0)
          assert(before instanceof ArrayType,
            `${dtype}: expected ${ArrayType.name}, got ${before.constructor.name}`)
          assert(after instanceof ArrayType,
            `${dtype}: restored ${after.constructor.name}`)
          const beforeBytes = new Uint8Array(before.buffer, before.byteOffset, before.byteLength)
          const afterBytes = new Uint8Array(after.buffer, after.byteOffset, after.byteLength)
          assertClose(afterBytes, beforeBytes, 0)
        } finally {
          restored.dispose()
        }
      } finally {
        source.dispose()
      }
    }
  })

  await test('typed integer input preserves bytes and rejects float binding', async () => {
    await checkTypedIntegerInput(pg, Model)
  })

  await test('module device map places exact Tensor cuts atomically', async () => {
    await checkModuleDeviceMap(pg, Model)
  })

  await test('module device map preserves batched Tensor cuts', async () => {
    await checkModuleDeviceMap(pg, Model, true)
  })

  await test('model-family constructors are not Model methods', async () => {
    assert(typeof Model.mlp === 'undefined', 'Model.mlp should not exist')
    assert(typeof MLP === 'function', 'pg.models.MLP should exist')
  })

  await test('mlp create + param enumeration', async () => {
    const inst = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      assert(inst.paramCount === 4, `expected 4 params, got ${inst.paramCount}`)
      assert(inst.paramName(0) === 'layers.0.weight', 'unexpected first param name')
      assert(JSON.stringify(inst.paramShape(0)) === JSON.stringify([4, 2]), 'unexpected first param shape')
    } finally {
      inst.dispose()
    }
  })

  await test('param trainability freezes optimizer updates', async () => {
    const inst = MLP({
      layers: [2, 1],
      activation: 'none',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      assert(inst.paramTrainable(0) === true, 'weight should default trainable')
      assert(inst.paramTrainable(1) === true, 'bias should default trainable')
      inst.setParamTrainable(0, false)
      assert(inst.paramTrainable(0) === false, 'weight should be frozen')

      const weightBefore = await inst.paramData(0)
      const biasBefore = await inst.paramData(1)
      inst.setOptimizer(pg.OPTIM_SGD, 0.05)
      const x = new Float32Array([1, 2])
      const y = new Float32Array([5])
      for (let step = 0; step < 10; step++) {
        const loss = await inst.trainStep({ x, y })
        assert(Number.isFinite(loss), `loss should be finite, got ${loss}`)
      }

      assertClose(await inst.paramData(0), weightBefore)
      let biasChanged = false
      const biasAfter = await inst.paramData(1)
      for (let i = 0; i < biasAfter.length; i++) {
        if (biasAfter[i] !== biasBefore[i]) biasChanged = true
      }
      assert(biasChanged, 'unfrozen bias should update')
    } finally {
      inst.dispose()
    }
  })

  await test('param trainability survives IR round trip', async () => {
    const inst1 = MLP({
      layers: [2, 1],
      activation: 'none',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      inst1.setParamTrainable(0, false)
      const inst2 = Model.fromIR(inst1.exportIR(), await inst1.exportWeights())
      try {
        assert(inst2.paramTrainable(0) === false, 'frozen flag should round trip')
        assert(inst2.paramTrainable(1) === true, 'unfrozen flag should round trip')
      } finally {
        inst2.dispose()
      }
    } finally {
      inst1.dispose()
    }
  })

  await test('mlp forward produces output', async () => {
    const inst = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      const outputs = await inst.forward({ x: new Float32Array([1, 2]) })
      assert(outputs.output instanceof Float32Array, 'output should be Float32Array')
      assert(outputs.output.length === 1, `expected output length 1, got ${outputs.output.length}`)
      assert(Number.isFinite(outputs.output[0]), 'output should be finite')
    } finally {
      inst.dispose()
    }
  })

  await test('mlp train step decreases loss', async () => {
    const inst = MLP({
      layers: [2, 1],
      activation: 'none',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_SGD, 0.05)
      const x = new Float32Array([1, 2])
      const y = new Float32Array([5])
      let first = null
      let last = null
      for (let step = 0; step < 50; step++) {
        last = await inst.trainStep({ x, y })
        if (first == null) first = last
      }
      assert(last < first, `expected loss to decrease (${first} -> ${last})`)
    } finally {
      inst.dispose()
    }
  })

  await test('weights export/import round trip', async () => {
    const spec = {
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    }
    const inst1 = MLP(spec)
    const inst2 = MLP({ ...spec, seed: 99 })
    try {
      const original = await inst1.paramData(0)
      const different = await inst2.paramData(0)
      let anyDiff = false
      for (let i = 0; i < original.length; i++) {
        if (original[i] !== different[i]) {
          anyDiff = true
          break
        }
      }
      assert(anyDiff, 'different seed should change weights')

      const weights = await inst1.exportWeights()
      assert(weights instanceof Uint8Array && weights.length > 0, 'expected non-empty weights export')
      inst2.importWeights(weights)
      assertClose(await inst2.paramData(0), original)
    } finally {
      inst1.dispose()
      inst2.dispose()
    }
  })

  await test('Adam checkpoint resumes the uninterrupted training trajectory', async () => {
    const spec = {
      layers: [2, 1], activation: 'none', bias: false,
      loss: 'mse', batch_size: 1, seed: 7
    }
    const source = MLP(spec)
    let restored = null
    try {
      source.setOptimizer(pg.OPTIM_ADAM, 0.05)
      const io = { x: new Float32Array([1, 2]), y: new Float32Array([3]) }
      for (let i = 0; i < 3; i++) await source.trainStep(io)
      restored = Model.fromIR(source.exportIR(), await source.exportWeights())
      restored.setOptimizer(pg.OPTIM_ADAM, 0.05)

      const sourceLoss = await source.trainStep(io)
      const restoredLoss = await restored.trainStep(io)
      assert(sourceLoss === restoredLoss,
        `restored loss ${restoredLoss} != uninterrupted ${sourceLoss}`)
      assertClose(await restored.paramData(0), await source.paramData(0), 0)
      for (const name of [
        'optim.adam.b1_t', 'optim.adam.b2_t',
        'optim.adam.m.layers.0.weight', 'optim.adam.v.layers.0.weight'
      ]) {
        const sourceIndex = source.findBuf(name)
        const restoredIndex = restored.findBuf(name)
        assert(sourceIndex >= 0 && restoredIndex >= 0, `missing ${name}`)
        assertClose(
          await restored.bufData(restoredIndex), await source.bufData(sourceIndex), 0
        )
      }
    } finally {
      if (restored) restored.dispose()
      source.dispose()
    }
  })

  await test('stochastic named state requires checkpoint for portable activation', async () => {
    pg.Tensor.manual_seed(11)
    const w = pg.Tensor.rand(2, {})
    const x = pg.Tensor.empty([2])
    const source = await Model.fromTensors({
      inputs: { x }, outputs: { output: x.mul(w) }, params: { w }
    })
    let restored = null
    try {
      const ir = source.exportIR()
      const weights = await source.exportWeights()
      let rejected = false
      try {
        const unexpected = Model.fromIR(ir)
        unexpected.dispose()
      } catch (err) {
        rejected = true
      }
      assert(rejected, 'fresh stochastic activation must fail without checkpoint bytes')
      restored = Model.fromIR(ir, weights)
      const input = new Float32Array([2, 3])
      const sourceOut = await source.forward({ x: input })
      const restoredOut = await restored.forward({ x: input })
      assertClose(restoredOut.output, sourceOut.output, 0)
    } finally {
      if (restored) restored.dispose()
      source.dispose()
    }
  })

  await test('ir export/fromIR round trip', async () => {
    const inst1 = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      const ir = inst1.exportIR()
      const weights = await inst1.exportWeights()
      const inst2 = Model.fromIR(ir, weights)
      try {
        const out1 = (await inst1.forward({ x: new Float32Array([1, 2]) })).output
        const out2 = (await inst2.forward({ x: new Float32Array([1, 2]) })).output
        assertClose(out2, out1)
      } finally {
        inst2.dispose()
      }
    } finally {
      inst1.dispose()
    }
  })

  await test('bound program export uses separate weights and has no portable IR', async () => {
    const inst1 = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'none',
      batch_size: 1,
      seed: 42
    })
    let inst2 = null
    try {
      const program = await inst1.exportProgramAsync()
      const weights = await inst1.exportWeights()
      assert(program && new TextDecoder().decode(program.subarray(0, 4)) === 'PGPM',
        'compiled program magic mismatch')
      let missingWeightsRejected = false
      try {
        const unexpected = Model.fromProgram(program)
        await unexpected.dispose()
      } catch (err) {
        missingWeightsRejected = true
      }
      assert(missingWeightsRejected, 'bound state must require separate weights')
      inst2 = Model.fromProgram(program, weights)
      const input = new Float32Array([1.25, -0.5])
      const out1 = (await inst1.forward({ x: input })).output
      const out2 = (await inst2.forward({ x: input })).output
      assertClose(out2, out1, 0)
      const portable = inst2.exportIR()
      assert(!portable || portable.length === 0, 'program-only Model exposed portable IR')
      const program2 = await inst2.exportProgramAsync()
      assertClose(program2, program, 0)
      const peer = await createRuntime()
      const load = peer.Model.fromProgramAsync(program, weights).catch(error => error)
      const closing = peer.dispose()
      const result = await load
      await closing
      assert(/disposed/.test(result.message), 'closing program import published a Model')
    } finally {
      if (inst2) await inst2.dispose()
      await inst1.dispose()
    }
  })

  await test('mlp batch_size=32 forward produces correct shape', async () => {
    const inst = MLP({
      layers: [4, 8, 3],
      activation: 'relu',
      bias: true,
      loss: 'cross_entropy',
      batch_size: 32,
      seed: 42
    })
    try {
      const x = new Float32Array(32 * 4)
      for (let i = 0; i < x.length; i++) x[i] = Math.random()
      const outputs = await inst.forward({ x })
      assert(outputs.output instanceof Float32Array, 'output should be Float32Array')
      assert(outputs.output.length === 32 * 3,
        `expected output length ${32 * 3}, got ${outputs.output.length}`)
      for (let i = 0; i < outputs.output.length; i++) {
        assert(Number.isFinite(outputs.output[i]),
          `output[${i}] should be finite, got ${outputs.output[i]}`)
      }
    } finally {
      inst.dispose()
    }
  })

  // Known bug: batch_size>1 cross_entropy backward has shape mismatch in codegen
  // Reproduces on CPU too (not WASM-specific). See PLAN.md P0.
  await test('mlp batch_size=32 train step decreases loss (P0)', async () => {
    const inst = MLP({
      layers: [4, 8, 3],
      activation: 'relu',
      bias: true,
      loss: 'cross_entropy',
      batch_size: 32,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_SGD, 0.01)
      const x = new Float32Array(32 * 4)
      const y = new Float32Array(32 * 3)
      for (let i = 0; i < x.length; i++) x[i] = (i % 7) * 0.1
      for (let i = 0; i < 32; i++) y[i * 3 + (i % 3)] = 1.0
      let first = null
      let last = null
      for (let step = 0; step < 30; step++) {
        last = await inst.trainStep({ x, y })
        if (first == null) first = last
      }
      assert(Number.isFinite(first), `first loss should be finite, got ${first}`)
      assert(Number.isFinite(last), `last loss should be finite, got ${last}`)
      assert(last < first, `expected loss to decrease (${first} -> ${last})`)
    } finally {
      inst.dispose()
    }
  })

  await test('tabm and nam builders are available', async () => {
    const tabm = TabM({
      layers: [2, 4, 1],
      activation: 'relu',
      loss: 'mse',
      batch_size: 1,
      seed: 42,
      n_ensemble: 4
    })
    const nam = NAM({
      n_features: 2,
      hidden_sizes: [4],
      activation: 'relu',
      n_outputs: 1,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      const tabmOut = await tabm.forward({ x: new Float32Array([1, 2]) })
      const namOut = await nam.forward({ x: new Float32Array([1, 2]) })
      assert(tabmOut.output instanceof Float32Array, 'tabm output missing')
      assert(namOut.output instanceof Float32Array, 'nam output missing')
    } finally {
      tabm.dispose()
      nam.dispose()
    }
  })

  await test('mlp train step with Adam', async () => {
    const inst = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_ADAM, 0.01)
      const x = new Float32Array([1, 2])
      const y = new Float32Array([3])
      let first = null
      let last = null
      for (let step = 0; step < 50; step++) {
        last = await inst.trainStep({ x, y })
        if (first == null) first = last
      }
      assert(last < first, `expected loss to decrease (${first} -> ${last})`)
    } finally {
      inst.dispose()
    }
  })

  await test('mlp train step with SGD momentum creates named state', async () => {
    const inst = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_SGD, 0.01, 0.9, 0.999, 1e-8, 0.0, 0.9)
      const x = new Float32Array([1, 2])
      const y = new Float32Array([3])
      const loss = await inst.trainStep({ x, y })
      assert(Number.isFinite(loss), `loss should be finite, got ${loss}`)
      const bi = inst.findBuf('optim.sgd.b.layers.0.weight')
      assert(bi >= 0, 'missing SGD momentum state buffer')
      const b = await inst.bufData(bi)
      assert(Array.from(b).some(v => Math.abs(v) > 0), 'momentum state should update')
      const defaultNames = safetensorNames(await inst.exportWeights())
      assert(defaultNames.has('optim.sgd.b.layers.0.weight'), 'default export should include optimizer state')
      const modelOnlyNames = safetensorNames(await inst.exportWeights({ includeOptimizer: false }))
      assert(modelOnlyNames.has('layers.0.weight'), 'model-only export should include params')
      assert(!modelOnlyNames.has('optim.sgd.b.layers.0.weight'), 'model-only export should exclude optimizer state')
    } finally {
      inst.dispose()
    }
  })

  await test('mlp batch_size=4 mse train', async () => {
    const inst = MLP({
      layers: [2, 4, 2],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 4,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_SGD, 0.01)
      const x = new Float32Array(4 * 2).fill(0.5)
      const y = new Float32Array(4 * 2).fill(0.3)
      let first = null
      let last = null
      for (let step = 0; step < 50; step++) {
        last = await inst.trainStep({ x, y })
        if (first == null) first = last
      }
      assert(Number.isFinite(first), `first loss should be finite, got ${first}`)
      assert(Number.isFinite(last), `last loss should be finite, got ${last}`)
      assert(last < first, `expected loss to decrease (${first} -> ${last})`)
    } finally {
      inst.dispose()
    }
  })

  await test('mlp 100-step convergence', async () => {
    const inst = MLP({
      layers: [2, 8, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      inst.setOptimizer(pg.OPTIM_SGD, 0.01)
      const x = new Float32Array([1, 2])
      const y = new Float32Array([5])
      let first = null
      let last = null
      for (let step = 0; step < 100; step++) {
        last = await inst.trainStep({ x, y })
        if (first == null) first = last
      }
      assert(last < first * 0.1, `expected >90% loss reduction (${first} -> ${last})`)
    } finally {
      inst.dispose()
    }
  })

  console.log(`\nModel tests: ${passed} passed, ${failed} failed`)
  return { passed, failed }
}

async function runModelSmokeTests(pg, createRuntime) {
  const Model = pg.Model
  const { MLP, TabM, NAM } = pg.models
  const testFilter = testFilterFor(pg)
  let passed = 0
  let failed = 0

  if (!pg.supportsModel) {
    console.log('\n== Model ==')
    console.log('  [SKIP] core does not expose PolyModel runtime yet')
    return { passed: 0, failed: 0 }
  }

  async function test(name, fn) {
    if (testFilter && !name.includes(testFilter)) return
    try {
      await fn()
      console.log(`  [PASS] ${name}`)
      passed++
    } catch (e) {
      console.log(`  [FAIL] ${name}: ${e.message}`)
      failed++
    }
  }

  console.log('\n== Model ==')

  await test('Model sparse buffer and scalar PARAM slots', () => checkSparseBufferAndScalarSlots(pg))

  await test('Model training diagnostic status', () => checkModelTrainingDiagnosticStatus(pg))
  await test('Model export errors preserve persistent state', () => checkModelExportErrors(pg))
  await test('Model export flags and bundle selection', () => checkModelExportFlags(pg))

  await test('Model application metadata namespaces', () => checkApplicationMetadata(pg))
  await test('Model contract errors and canonical round trip', () => checkModelContractErrors(pg))
  await test('Model ONNX reference graphs and bundle round trips', () => checkOnnxImport(pg))
  await test('Model packed GEMM mutation and portable bundle', () => checkPackedGemmModel(pg))
  await test('Model incremental HF disposal during source reads', () => checkIncrementalHFDisposal(createRuntime))
  await test('Model portable GEMM selection', () => checkPortableGemmModel(createRuntime))
  await test('Model opt-in Wasm GEMM numerical policy and opt-out', () => checkWasmGemmNumerics(createRuntime))
  await test('Model interval sum selection and portable gradients', () => checkIntervalSum(createRuntime))
  await test('Model CPU attention probabilities', () => checkCpuAttentionModel(pg))
  await test('Model stateful capture shares train eval state', () => checkModelStatefulCapture(pg))
  await test('Model registered family dispatch', () => checkFamilyRegistry(pg))
  await test('Model stateful capture owns resumable RNG', () => checkModelCaptureRng(pg))
  await test('Model captured calls share weights and own imported graphs', () => checkModelCapturedCalls(pg))
  await test('Model captured state follows the selected outputs', () => checkCapturedStateSelection(pg))
  await test('Model captured matrix state preserves shapes and gradients', () => checkModelCapturedMatrixState(pg))
  await test('Model captured ONNX calls compose on-device sampling', () => checkModelCapturedOnnx(pg))
  await test('Model training through frozen child state', () => checkModelTrainingThroughChild(pg))
  await test('Model captured calls preserve the child device', () => checkModelCapturedDevice(pg))
  await test('Model stateful capture restores failures and rejects async execution', () => checkModelCaptureFailure(pg))
  await test('Model composition factories share C construction', () => checkCompositionFactories(pg))
  await test('Model bounded components match pinned Tensor programs', () => checkBoundedComponents(pg))
  await test('Model integer controls survive portable import', () => checkIntegerControls(pg))
  await test('Model cached Llama partition reset and import', () => checkCachedLlama(pg))
  await test('Model checkpoint replacement uses queued readback', () => checkModelCheckpointReplacement(pg))
  await test('Model checkpoint replacement requires persistent state', () => checkPersistentCheckpointReplacement(pg))
  await test('Whisper internal caches sampling and bounds', () => checkWhisperCaches(pg))
  await test('Model composition catalogue and named target objective', () => checkCompositionCatalogue(pg))
  await test('Model description explicit gradients', () => checkDescriptionGradient(pg))
  await test('Model description state writes and deferred readback', () => checkDescriptionState(pg))
  await test('Model tied Adam placement freeze and checkpoint', () => checkTiedAdamCheckpoint(pg))
  await test('Model constructor collects object state', () => checkModelConstructor(pg, Model))
  await test('Model constructor dispatch and explicit factories', () => checkModelDispatch(pg, Model))
  await test('Model usability summary and capture failures', () => checkModelUsability(pg, Model))
  await test('Model runtime imports isolation and failure', () => checkRuntimeImports(pg, Model, createRuntime))
  await test('Model family runtime ownership', () => checkFamilyRuntimeOwnership(pg))
  await test('Llama family reference and shared import', () => checkLlamaFamily(pg))
  await test('Tabular member objectives partial batches and learning rate', () => checkTabularTraining(pg))
  await test('Model Tensor I/O owns device results', () => checkModelTensorIO(pg))
  await test('Model WebGPU batch failure preserves independent values', () => checkModelBatchFailure(pg))
  await test('Model WebGPU later chunk failure preserves independent values', () => checkModelBatchFailure(pg, true))
  await test('Model WebGPU host collection validation failure', async () => {
    await checkModelBatchFailure(pg, false, true)
    await checkModelBatchFailure(pg, true, true)
  })
  await test('Qwen rotary state and shared import', () => checkQwenRotaryState(pg))
  await test('Vision models reference and portable state', () => checkVisionModels(pg))
  await test('PyTorch checkpoint shared loader and portable state', () => checkTorchCheckpoint(pg))
  await test('EmbeddingGemma2 text/image/audio reference and portable state', () => checkEmbeddingGemma2(pg))
  await test('Qwen3.5 text prefill dtype masks and portable state', () => checkQwen35Text(pg))
  await test('Qwen3.5 composite checkpoints logits and fused sampling', () => checkQwen35Generation(pg))
  await test('Qwen3.5 packed images cached generation and admission', () => checkQwen35Image(pg))
  await test('Late embeddings public composition and document masking', () => checkLateEmbeddings(pg))
  await test('Incremental HF range loading and failure ownership', () => checkIncrementalHF(pg))
  for (const dtype of ['float32', 'bfloat16'])
    await test(`Qwen3.5 ${dtype} cache prefill decode and reset`, () => checkQwen35Cache(pg, dtype))
  await test('Model variable shapes preserve results and portable signatures', () => checkModelVariableShapes(pg))
  await test('Model output metadata caching preserves live shapes and snapshots', () => checkModelOutputMetadata(pg))
  if (String(pg.device).toLowerCase()==='webgpu')
    await test('Model WebGPU readback staging reuse failure and disposal', () => checkWebGPUReadbackStaging(createRuntime))
  await test('Tokenizer GGUF and JSON byte BPE', () => checkTokenizerJSON(pg))
  await test('Model empty bindings reject before input writes', () => checkModelEmptyInputAdmission(pg))
  await test('Model minibatches match explicit training steps', () => checkModelMinibatches(pg))
  await test('Model bounded minibatches and Tensor datasets', () => checkModelBoundedMinibatches(pg))
  await test('Model trace seals independent state with named loss', () => checkModelTrace(pg, Model))

  await test('Model copied storage exact writes and objective selection', () => checkModelStorageObjectives(pg, Model))
  await test('Model codecs reject malformed bytes before publication', () => checkModelCodecRejection(pg))
  await test('Model quantized weights match pinned GGUF bit planes', () => checkQuantizedModelWeights(pg))

  await test('typed integer input preserves bytes and rejects float binding', async () => {
    await checkTypedIntegerInput(pg, Model)
  })

  await test('generic call validates signature and returns selected outputs', async () => {
    await checkCallSignatureAndSelectedOutputs(pg, Model)
  })

  await test('webgpu module device map places exact Tensor cuts atomically', async () => {
    await checkModuleDeviceMap(pg, Model)
  })

  await test('webgpu module device map preserves batched Tensor cuts', async () => {
    await checkModuleDeviceMap(pg, Model, true)
  })

  await test('webgpu mlp forward smoke', async () => {
    const inst = MLP({
      layers: [2, 4, 1],
      activation: 'relu',
      bias: true,
      loss: 'mse',
      batch_size: 1,
      seed: 42
    })
    try {
      const outputs = await inst.forward({ x: new Float32Array([1, 2]) })
      assert(outputs.output instanceof Float32Array, 'output should be Float32Array')
      assert(outputs.output.length === 1, `expected output length 1, got ${outputs.output.length}`)
      assert(Number.isFinite(outputs.output[0]), 'output should be finite')
    } finally {
      inst.dispose()
    }
  })

  console.log(`\nModel smoke tests: ${passed} passed, ${failed} failed`)
  return { passed, failed }
}

module.exports = { runModelRuntimeTests, runModelSmokeTests }
