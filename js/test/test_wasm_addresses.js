'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

function source(file) {
  return fs.readFileSync(path.join(__dirname, '../../src', file), 'utf8')
}

// Execute the actual embedded bridges with sparse heaps: exercise the upper
// half of wasm32 without allocating a multi-gigabyte buffer in the test runner.
function bridge(file, name, args, env) {
  const text = source(file).split(name + ',')[1]?.split(/\nEM_(?:ASYNC_)?JS\(/)[0]
  assert(text, name)
  const end = text.search(/\n(?:    }\n\)|}\);?)/)
  assert(end > 0, name + ' closing delimiter')
  const body = text.slice(text.indexOf('{') + 1, end)
  return vm.runInNewContext(`(${name.startsWith('js_webgpu_read') ? 'async ' : ''}function(${args}) {${body}\n})`, env)
}

async function checkPipelineOwnership() {
  let builds = 0
  const device = {
    limits: {}, pushErrorScope() {}, popErrorScope() { return Promise.resolve(null) },
    createShaderModule() {}, createBindGroupLayout() {}, createPipelineLayout() {},
    createComputePipeline() { builds++; return {} },
  }
  const st = {device, pipelines: new Map(), pipelineKeyToId: new Map(), nextPipelineId: 1}
  const env = {Module: {__polygradWebGpuState: st}, performance, GPUShaderStage: {COMPUTE: 4},
    Asyncify: {state: 0, State: {Rewinding: 2}, handleAsync: fn => fn()}, UTF8ToString: x => x}
  const acquire = bridge('runtime_webgpu.c', 'js_webgpu_get_or_create_pipeline',
    'wgsl_ptr,entry_ptr,n_args,n_params,arithmetic_checks,debug_level,cache,lx,ly,lz,diagnostic', env)
  const compile = cache => acquire('shader', 'main', 1, 1, 0, 0, cache, 1, 1, 1, 0)
  const id = await compile(true)
  assert(id)
  assert.equal(await compile(true), id)
  const search = await compile(false)
  assert.notEqual(search, id)
  assert.equal(builds, 2)
  const release = bridge('runtime_webgpu.c', 'js_webgpu_release_pipeline', 'id', env)
  release(search)
  release(id)
  assert(st.pipelines.has(id))
  assert.deepEqual([...st.pipelineKeyToId.values()], [id])
  release(id)
  assert.equal(st.pipelines.size, 0)
  assert.equal(st.pipelineKeyToId.size, 0)
}

async function checkHostCopies(address) {
  const values = new Uint8Array([1, 2, 3, 4])
  const Module = {__polygradHostBuffers: new Map([[String(address >>> 0), values]])}
  const HEAPU8 = {
    set(bytes, offset) { assert.equal(offset, address >>> 0); assert.deepEqual(Array.from(bytes), [1, 2, 3, 4]) },
    subarray(start, end) { assert.equal(start, address >>> 0); assert.equal(end, (address >>> 0) + 4); return values },
  }
  const env = {Module, HEAPU8}
  assert.equal(bridge('runtime_wasm.c', 'js_host_copy_out_to_wasm', 'src_key,dst,nbytes', env)(address, address, 4), 0)
  assert.equal(bridge('runtime_wasm.c', 'js_host_copy_in_from_wasm', 'dst_key,src,nbytes', env)(address, address, 4), 0)
  const buffer = () => ({destroy() {}, unmap() {}, async mapAsync() {}, getMappedRange() { return values.buffer }})
  const st = {buffers: new Map([[1, buffer()]]), device: {
    createBuffer: buffer,
    createCommandEncoder() { return {copyBufferToBuffer() {}, finish() { return {} }} },
    queue: {submit() {}, writeBuffer(buf, offset, bytes) { assert.deepEqual(Array.from(bytes), [1, 2, 3, 4]) }},
  }}
  Module.__polygradWebGpuState = st
  Module.__polygradEnsureWebGPU = async () => st
  Object.assign(env, {GPUBufferUsage: {}, GPUMapMode: {READ: 1}})
  assert.equal(bridge('runtime_webgpu.c', 'js_webgpu_write_buffer_from_wasm', 'handle,src,nbytes,diagnostic', env)(1, address, 4), 0)
  assert.equal(bridge('runtime_webgpu.c', 'js_webgpu_write_buffer_from_hostkey', 'handle,src_key,nbytes,diagnostic', env)(1, address, 4), 0)
  assert.equal(await bridge('runtime_webgpu.c', 'js_webgpu_read_buffer', 'dst,handle,nbytes,host_key,items,count,execution_status,diagnostic', env)(address, 1, 4, 1), 0)
  assert.equal(await bridge('runtime_webgpu.c', 'js_webgpu_read_buffer', 'dst,handle,nbytes,host_key,items,count,execution_status,diagnostic', env)(address, 1, 4, 0), 0)
}

async function checkCheckedReadback(submissionPolicy) {
  for (const failure of [null, 'validation', 'map', 'map+validation', 'allocate', 'initialize']) {
    const heap = new Uint8Array(256).fill(99)
    let releaseChecks, startMap, diagnostic, destroyed = false, settled = false, pops = 0
    const gate = new Promise(resolve => {releaseChecks = resolve})
    const started = new Promise(resolve => {startMap = resolve})
    const st = {submissionPolicy,buffers:new Map([[1,{size:4}]]),device:{
      pushErrorScope(){}, popErrorScope(){pops++;return gate},
      createBuffer({size}) {
        if (failure==='allocate') {startMap();throw Error('allocate')}
        return {size,destroy(){destroyed=true},unmap(){},
          async mapAsync(){startMap();if(failure==='map' || failure==='map+validation')throw Error('map')},
          getMappedRange(){return new Uint8Array(4).fill(7).buffer}}
      },
      createCommandEncoder(){return {copyBufferToBuffer(){},finish(){return {}}}},
      queue:{submit(){}}
    }}
    const env = {Module:{__polygradWebGpuState:st,__polygradEnsureWebGPU:async()=>st},
      HEAPU8:heap,HEAP32:new Int32Array(heap.buffer),GPUBufferUsage:{},GPUMapMode:{READ:1},console:{error(){}}}
    if (failure==='initialize') env.Module.__polygradEnsureWebGPU = async () => {
      startMap();throw Error('injected initializer failure')
    }
    env.Module.__polygradWriteWebGpuDiagnostic = (ptr, phase, error) => {
      assert.equal(ptr, 64)
      diagnostic ||= {phase, message:error.message}
    }
    bridge('runtime_webgpu.c','poly_webgpu_batch_begin','',env)()
    st.batch.ensureScope()
    const read = bridge('runtime_webgpu.c','js_webgpu_read_buffer',
      'dst,handle,nbytes,host_key,items,count,execution_status,diagnostic',env)
    const pending = read(128,1,4,0,0,0,16,64).then(rc=>{settled=true;return rc})
    await started
    await new Promise(resolve=>setImmediate(resolve))
    assert.equal(pops,3);assert.equal(settled,false)
    assert.equal(heap[128],99,'host bytes escaped before validation')
    // A map failure can wait for validation while memory grows. Resolve the
    // status destination from the new heap, not a view captured before await.
    if (failure==='map' || failure==='initialize') {
      env.HEAPU8 = heap.slice()
      env.HEAP32 = new Int32Array(env.HEAPU8.buffer)
    }
    const validation = failure==='validation' || failure==='map+validation'
    releaseChecks(validation ? {message:'injected validation'} : null)
    assert.equal(await pending, failure ? -1 : 0)
    assert.equal(env.HEAP32[4],validation ? -1 : 0)
    if (validation) assert.deepEqual(diagnostic, {phase:'execute.webgpu', message:'injected validation'})
    else if (failure) assert.equal(diagnostic.phase, 'buffer.webgpu.read')
    else assert.equal(diagnostic, undefined)
    assert.equal(env.HEAPU8[128],failure ? 99 : 7)
    assert.equal(st.batch.depth,0)
    if (failure!=='allocate' && failure!=='initialize') assert.equal(destroyed,Boolean(failure) || submissionPolicy==='separate-fresh')
    st.readbackStaging?.destroy()
  }
}

async function checkReadbackStaging() {
  const buffers = [], heap = new Uint8Array(1048584)
  let failure, growHeap = false
  const st = {buffers:new Map([[1,{}]]), bufferOffsets:new Map([[1,256]]), device:{
    createBuffer({size}) {
      if (failure==='allocate') throw Error('injected allocation failure')
      const b = {size, destroyed:false, destroy(){this.destroyed=true}, unmap(){},
        async mapAsync(mode,offset,length){
          assert.equal(offset,0); assert(length<=size && length%4===0)
          if (failure==='map') throw Error('injected mapping failure')
          if (growHeap) env.HEAPU8 = new Uint8Array(heap.length)
        }, getMappedRange(offset,length){
          if (failure==='range') throw Error('injected range failure')
          assert.equal(offset,0); assert(length<=size)
          return new Uint8Array(length).fill(7).buffer
        }}
      buffers.push(b)
      return b
    },
    createCommandEncoder(){return {copyBufferToBuffer(src,offset){assert.equal(offset,256)}, finish(){return {}}}},
    queue:{submit(){if(failure==='submit') throw Error('injected submission failure')}}
  }}
  const Module = {__polygradWebGpuState:st, __polygradEnsureWebGPU:async()=>st}
  const errors=[]
  Module.__polygradWriteWebGpuDiagnostic = (ptr, phase, error) => {
    assert.equal(ptr, 4096)
    assert.equal(phase, 'buffer.webgpu.read')
    errors.push(error.message)
  }
  const env = {Module,HEAPU8:heap,GPUBufferUsage:{},GPUMapMode:{READ:1},console:{error(){assert.fail("failure escaped through console.error")}}}
  const read = bridge('runtime_webgpu.c','js_webgpu_read_buffer','dst,handle,nbytes,host_key,items,count,execution_status,diagnostic',
    env)
  for (let i=0;i<5;i++) assert.equal(await read(0,1,4,0),0)
  assert.deepEqual(Array.from(heap.slice(0,4)),[7,7,7,7])
  assert.equal(buffers.length,1,'warm reads must reuse staging storage')
  assert.equal(buffers[0].destroyed,false)
  assert.equal(await read(0,1,8,0),0)
  assert.equal(buffers[0].destroyed,true,'growth releases the smaller allocation')
  const cache = st.readbackStaging
  heap.fill(0)
  assert.equal(await read(0,1,3,0),0)
  assert.deepEqual(Array.from(heap.slice(0,4)),[7,7,7,0],'alignment padding is not published')
  assert.equal(await read(0,1,1048580,0),0)
  assert.equal(st.readbackStaging,cache,'large one-off reads do not evict the small cache')
  assert.equal(buffers.at(-1).destroyed,true)
  for (let i=0;i<100;i++) assert.equal(await read(0,1,4,0),0)
  assert.equal(buffers.length,3,'repeated reads have bounded allocation count')
  for (failure of ['submit','map','range','allocate']) {
    if (failure==='allocate') {st.readbackStaging?.destroy();st.readbackStaging=null}
    heap.fill(0)
    assert.equal(await read(0,1,4,0,0,0,0,4096),-1)
    assert.equal(st.readbackStaging,null,'failed staging cannot be reused')
    assert.equal(buffers.at(-1).destroyed,true)
    assert.equal(heap[0],0,'failure must not publish stale bytes')
  }
  assert.deepEqual(errors,['injected submission failure','injected mapping failure','injected range failure','injected allocation failure'])
  failure=null;growHeap=true
  assert.equal(await read(0,1,4,0),0)
  assert.equal(env.HEAPU8[0],7,'readback must use the grown heap')
  assert.equal(heap[0],0)
  st.readbackStaging.destroy()
}

async function checkGroupedReadback(submissionPolicy) {
  const heap = new Uint8Array(4096), descriptors = new Uint32Array(heap.buffer, 64, 9)
  descriptors.set([256,1,3, 288,2,5, 0,999,0])
  let maps = 0, submits = 0, allocations = 0, failure, grow = false
  const sources = new Map([[1,{size:16,bytes:new Uint8Array(16).fill(11)}],
    [2,{size:8,bytes:new Uint8Array(8).fill(22)}]])
  const st = {submissionPolicy,readbackStaging:null,buffers:sources,bufferOffsets:new Map([[1,4]]),device:{
    limits:{maxBufferSize:4096},
    createBuffer({size}) {
      if(failure==='allocate')throw Error('allocation failure')
      allocations++
      return {size,bytes:new Uint8Array(size),destroyed:false,
        destroy(){this.destroyed=true},unmap(){},
        async mapAsync(){maps++;if(failure==='map')throw Error('map failure');if(grow)env.HEAPU8=new Uint8Array(heap.length)},
        getMappedRange(offset,size){if(failure==='range')throw Error('range failure');return this.bytes.slice(offset,offset+size).buffer}}
    },
    createCommandEncoder(){
      if(failure==='encoder')throw Error('encoder failure')
      return {copyBufferToBuffer(src,offset,dst,out,size){
        if(failure==='copy')throw Error('copy failure')
        dst.bytes.set(src.bytes.subarray(offset,offset+size),out)
      },finish(){return {}}}
    },
    queue:{submit(){submits++;if(failure==='submit')throw Error('submit failure')}}
  }}
  const env={Module:{__polygradEnsureWebGPU:async()=>st},HEAPU8:heap,HEAPU32:new Uint32Array(heap.buffer),
    GPUBufferUsage:{},GPUMapMode:{READ:1},console:{error(){}}}
  const read=bridge('runtime_webgpu.c','js_webgpu_read_buffer','dst,handle,nbytes,host_key,items,count,execution_status,diagnostic',env)
  for(let i=0;i<20;i++)assert.equal(await read(0,0,0,0,64,3),0)
  assert.equal(maps,20);assert.equal(submits,20)
  assert.equal(allocations,submissionPolicy==='separate-fresh' ? 20 : 1)
  assert.deepEqual(Array.from(heap.slice(256,260)),[11,11,11,0])
  assert.deepEqual(Array.from(heap.slice(288,294)),[22,22,22,22,22,0])
  const cached=st.readbackStaging
  descriptors[4]=999;heap.fill(0,256)
  assert.equal(await read(0,0,0,0,64,3),-1)
  assert.equal(maps,20);assert.equal(heap[256],0);descriptors[4]=2
  st.device.limits.maxBufferSize=12
  assert.equal(await read(0,0,0,0,64,3),1,'capacity fallback is distinct from an execution failure')
  assert.equal(maps,20);assert.equal(st.readbackStaging,cached)
  st.device.limits.maxBufferSize=4096
  for(failure of ['encoder','copy','submit','map','range','allocate']){
    if(failure==='allocate'){st.readbackStaging?.destroy();st.readbackStaging=null}
    assert.equal(await read(0,0,0,0,64,3),-1)
    assert.equal(st.readbackStaging,null);assert.equal(heap[256],0)
  }
  failure=null;grow=true
  assert.equal(await read(0,0,0,0,64,3),0)
  assert.equal(heap[256],0);assert.equal(env.HEAPU8[256],11);assert.equal(env.HEAPU8[288],22)
  st.readbackStaging?.destroy()
}

async function checkWebgpu(address, timed, validationError = false, repeats = 1, sampleUs = 200, failRound = 1) {
  const args = address, valuePtr = address + 64, elapsed = address + 128
  const HEAPU32 = {[args >>> 2]: 1, [(args >>> 2) + 1]: valuePtr >>> 0}
  const HEAP32 = {[valuePtr >>> 2]: -17}, HEAPF64 = {}
  const adaptive = timed && repeats < 0
  let submits = 0, dispatches = 0, passDispatches = 0, uniform
  const allocated = [], groups = new Set()
  const buffer = () => {
    const b = {destroy() { this.destroyed = true }, unmap() {}, async mapAsync() {},
      getMappedRange() { return new BigUint64Array([1000n, 1000n + (adaptive ? BigInt(passDispatches * sampleUs * 1000) : 6000n)]).buffer }}
    allocated.push(b)
    return b
  }
  const output = buffer()
  const device = {
    limits: {maxComputeWorkgroupsPerDimension: 65535},
    pushErrorScope() {},
    async popErrorScope() { return validationError && submits === failRound ? new Error('injected dispatch validation') : null; },
    features: new Set(['timestamp-query']),
    createBuffer: buffer, createQuerySet: buffer,
    createBindGroup({entries}) {
      if (!adaptive) assert.equal(entries[1].resource.buffer, output)
      groups.add(entries[1].resource.buffer)
      return {}
    },
    createCommandEncoder() {
      return {beginComputePass() { passDispatches = 0; return {setPipeline() {}, setBindGroup() {},
        dispatchWorkgroups() { dispatches++; passDispatches++ }, end() {}} }, resolveQuerySet() {}, copyBufferToBuffer() {}, finish() { return {} }}
    },
    queue: {submit() { submits++ }, writeBuffer(buf, offset, values) { uniform = values[0] }},
  }
  const st = {device, pipelines: new Map([[1, {}]]), buffers: new Map([[1, output]]),
    bufferSizes: new Map([[1, 4]])}
  const dispatch = bridge('runtime_webgpu.c', 'js_webgpu_dispatch',
    'pipeline_id,args,n_args,n_params,writes,gx,gy,gz,debug_level,elapsed_us,timing_repeats,diagnostic', {
      Module: {__polygradWebGpuState: st}, HEAPU32, HEAP32, HEAPF64, HEAPU8: {[(address + 192) >>> 0]: 1},
      Asyncify: {state: 0, State: {Rewinding: 2}, handleAsync: fn => fn()},
      GPUBufferUsage: {}, GPUMapMode: {READ: 1}, console,
    })
  const failed = validationError || (adaptive && sampleUs === 0)
  assert.equal(await dispatch(1, args, 2, 1, address + 192, 1, 1, 1, 0, timed ? elapsed : 0, repeats), failed ? -1 : 0)
  assert.equal(uniform, -17, 'integer values stay signed; only addresses are unsigned')
  const rounds = adaptive ? (failed ? (validationError ? failRound : 1) : 3) : 1
  assert.equal(submits, rounds)
  const calibrated = Math.max(1, Math.min(128, Math.ceil(4000 / sampleUs)))
  assert.equal(dispatches, adaptive ? 1 + (rounds - 1) * calibrated : timed ? repeats : 1, 'repeat only disposable timing calls')
  if (timed) assert.equal(HEAPF64[elapsed >>> 3], failed ? undefined : adaptive ? sampleUs : 6 / repeats)
  if (adaptive) assert.equal(groups.size, 16, 'rotate disposable storage rather than reusing one cache-hot buffer')
  assert(!output.destroyed, 'caller storage must survive timing')
  assert(allocated.slice(1).every(b => b.destroyed), 'timing scratch must be released on success and failure')
}

function checkWasm(address, count) {
  let received
  const kernel = (...args) => { received = args }
  Object.defineProperty(kernel, 'length', {value: count})
  const HEAP32 = {}, expected = Array.from({length: count}, (_, i) => -i - 1)
  expected.forEach((value, i) => { HEAP32[(address >>> 2) + i] = value })
  const Module = {}
  const compile = bridge('runtime_wasm.c', 'js_compile_wasm_kernel', 'bytes,len', {
    Module, HEAP32, HEAPU8: {subarray(start, end) {
      assert.equal(start, address >>> 0)
      assert.equal(end, (address >>> 0) + 4)
      return new Uint8Array(4)
    }}, wasmMemory: {},
    WebAssembly: {Module: function() {}, Instance: function() { this.exports = {kernel} }},
  })
  assert.equal(compile(address, 4), 0)
  Module._polyKernelCache[0].launch(address)
  assert.deepEqual(received, expected)
}

async function checkWebgpuAliases(address, batched) {
  const base = {}, output = {}, writes = address + 256
  const cases = [
    {buffers:[output,base,base], offsets:[0,0,2048], sizes:[4096,4096,24], writes:[1,0,0], copies:[2]},
    // An input can precede an output. Output position is not a write contract.
    {buffers:[base,base], offsets:[2048,0], sizes:[24,4096], writes:[0,1], copies:[0]},
    {buffers:[output,base,base], offsets:[0,0,2048], sizes:[2048,2048,2048], writes:[1,0,0], copies:[]},
    {buffers:[base,base], offsets:[0,2048], sizes:[2048,2048], writes:[1,1], copies:[]},
    // Keep both true outputs, even if the driver must reject their overlap.
    {buffers:[base,base], offsets:[0,2048], sizes:[4096,24], writes:[1,1], copies:[]},
    {buffers:[base], offsets:[0], sizes:[4096], writes:[1], copies:[]},
  ]
  for (const c of cases) {
    const HEAPU32={},HEAPU8={},copies=[],allocated=[]
    c.buffers.forEach((_,i)=>{HEAPU32[(address>>>2)+i]=i+1;HEAPU8[(writes>>>0)+i]=c.writes[i]})
    let entries,dispatches=0,flushes=0
    const pass={setPipeline(){},setBindGroup(){},dispatchWorkgroups(){dispatches++},end(){}}
    const device={limits:{maxComputeWorkgroupsPerDimension:65535},
      createBuffer({size}){const b={size,destroy(){this.destroyed=true}};allocated.push(b);return b},
      createCommandEncoder(){return {copyBufferToBuffer(...args){copies.push(args)},beginComputePass(){return pass},finish(){return {}}}},
      createBindGroup(group){entries=group.entries;return {}},queue:{submit(){}}}
    const st={device,pipelines:new Map([[1,{}]]),buffers:new Map(c.buffers.map((b,i)=>[i+1,b])),
      bufferOffsets:new Map(c.offsets.map((v,i)=>[i+1,v])),bufferSizes:new Map(c.sizes.map((v,i)=>[i+1,v]))}
    if(batched)st.batch={depth:1,encoder:{},retired:[],ensureScope(){},flush(){flushes++;return true},computePass(){return pass}}
    const dispatch=bridge('runtime_webgpu.c','js_webgpu_dispatch',
      'pipeline_id,args,n_args,n_params,writes,gx,gy,gz,debug_level,elapsed_us,timing_repeats,diagnostic',
      {Module:{__polygradWebGpuState:st},HEAPU32,HEAPU8,Asyncify:{state:0,State:{Rewinding:2}},GPUBufferUsage:{},console})
    assert.equal(dispatch(1,address,c.buffers.length,c.buffers.length,writes,1,1,1,0,0,0),0)
    assert.equal(dispatches,1);assert.equal(copies.length,c.copies.length)
    for(let i=0;i<c.buffers.length;i++) {
      const resource=entries[i+1].resource, copied=c.copies.includes(i)
      if(copied){assert.notEqual(resource.buffer,c.buffers[i]);assert.equal(resource.offset,0)}
      else {assert.equal(resource.buffer,c.buffers[i]);assert.equal(resource.offset,c.offsets[i])}
      assert.equal(resource.size,c.sizes[i])
    }
    c.copies.forEach((i,k)=>{
      assert.equal(copies[k][0],c.buffers[i]);assert.equal(copies[k][1],c.offsets[i]);assert.equal(copies[k][4],c.sizes[i])
    })
    if(batched){assert.equal(flushes,c.copies.length);assert.equal(st.batch.retired.length,allocated.length)}
    else assert(allocated.every(b=>b.destroyed),'scratch must retire after submission')
  }
  return cases.length
}

async function checkArithmeticReadback(failure) {
  const heap = new Uint8Array(256).fill(99), buffers = []
  let release, started, status, settled = false
  const gate = new Promise(resolve => { release = resolve })
  const mapping = new Promise(resolve => { started = resolve })
  const device = {
    pushErrorScope() {}, async popErrorScope() {
      if (failure === 'scope') throw Error('injected arithmetic scope rejection')
      return null
    },
    createBuffer({size}) {
      const buffer = {size, bytes:new Uint8Array(size), destroyed:false, destroy(){this.destroyed=true},
        unmap(){}, getMappedRange(){return this.bytes.buffer}, async mapAsync(){
          if (this.arithmetic) {
            started(); await gate
            if (failure === 'map') throw Error('injected arithmetic mapping failure')
          }
        }}
      buffers.push(buffer); return buffer
    },
    createCommandEncoder(){const copies=[];return {
      copyBufferToBuffer(src,srcOffset,dst,dstOffset,size){copies.push(()=>{
        dst.arithmetic = src === status
        dst.bytes.set(src.bytes.subarray(srcOffset,srcOffset+size),dstOffset)
      })}, finish(){return copies}, beginComputePass(){return {end(){}}}
    }},
    queue:{submit(commands){for(const command of commands)for(const copy of command)copy()}}
  }
  const output=device.createBuffer({size:4}); output.bytes.fill(7)
  const st={device,buffers:new Map([[1,output]])}
  const env={Module:{__polygradWebGpuState:st,__polygradEnsureWebGPU:async()=>st},
    HEAPU8:heap,HEAP32:new Int32Array(heap.buffer),GPUBufferUsage:{},GPUMapMode:{READ:1},console:{error(){}}}
  assert.equal(bridge('runtime_webgpu.c','js_webgpu_prepare_arithmetic_checks','',env)(),0)
  const begin=bridge('runtime_webgpu.c','poly_webgpu_batch_begin','',env)
  begin();begin();st.batch.ensureScope()
  status=device.createBuffer({size:4}); new Uint32Array(status.bytes.buffer)[0]=failure==='arithmetic' ? 1 : 0
  st.batch.arithmetic=status
  assert.equal(st.batch.end(true),0,'nested batch must not read or release status')
  st.batch.computePass();st.batch.flush()
  assert.equal(st.batch.arithmetic,status,'a submitted chunk discarded arithmetic status')
  assert.equal(status.destroyed,false)
  const read=bridge('runtime_webgpu.c','js_webgpu_read_buffer',
    'dst,handle,nbytes,host_key,items,count,execution_status,diagnostic',env)
  const pending=read(128,1,4,0,0,0,16).then(rc=>{settled=true;return rc})
  await mapping;await new Promise(resolve=>setImmediate(resolve))
  assert.equal(settled,false);assert.equal(heap[128],99,'output escaped before arithmetic validation')
  assert.equal(status.destroyed,false,'pending arithmetic source was destroyed')
  assert(buffers.filter(b=>b.arithmetic).every(b=>!b.destroyed),'pending arithmetic staging was destroyed')
  // Existing Asyncify readback must refresh its status pointer after a grow.
  env.HEAPU8=heap.slice();env.HEAP32=new Int32Array(env.HEAPU8.buffer)
  release();assert.equal(await pending,failure ? -1 : 0)
  assert.equal(env.HEAP32[4],failure ? -1 : 0)
  assert.equal(env.HEAPU8[128],failure ? 99 : 7)
  assert.equal(status.destroyed,true)
  assert(buffers.filter(b=>b.arithmetic).every(b=>b.destroyed))
  assert.equal(st.batch.arithmetic,null);assert.equal(st.batch.depth,0)
  st.readbackStaging?.destroy()
  failure = null
  begin();st.batch.ensureScope()
  const next=device.createBuffer({size:4});st.batch.arithmetic=next
  assert.equal(await st.batch.end(true),0,'a failed batch poisoned the next status check')
  assert.equal(next.destroyed,true)
}

async function checkArithmeticDispatch(failure) {
  const allocated=[]
  let entries, dispatches=0
  const device={limits:{maxComputeWorkgroupsPerDimension:65535},
    pushErrorScope(){},async popErrorScope(){if(failure==='scope')throw Error('injected scope rejection');return null},
    createBuffer({size}){const b={size,bytes:new Uint8Array(size),destroyed:false,
      destroy(){this.destroyed=true},unmap(){},getMappedRange(){return this.bytes.buffer},
      async mapAsync(){if(failure==='map')throw Error('injected arithmetic mapping failure')}}
      allocated.push(b);return b},
    createBindGroup(group){entries=group.entries;return {}},
    createCommandEncoder(){const copies=[];return {
      copyBufferToBuffer(src,srcOffset,dst,dstOffset,size){copies.push(()=>
        dst.bytes.set(src.bytes.subarray(srcOffset,srcOffset+size),dstOffset))},
      beginComputePass(){return {setPipeline(){},setBindGroup(){},end(){},dispatchWorkgroups(){
        dispatches++;new Uint32Array(entries.at(-1).resource.buffer.bytes.buffer)[0]=failure==='arithmetic' ? 1 : 0
      }}},finish(){return copies}}},
    queue:{submit(commands){for(const command of commands)for(const copy of command)copy()}}}
  const st={device,pipelines:new Map([[1,{arithmeticChecks:true}]])}
  const env={Module:{__polygradWebGpuState:st},GPUBufferUsage:{},GPUMapMode:{READ:1},
    Asyncify:{state:0,State:{Rewinding:2},handleAsync:fn=>fn()},console:{error(){}}}
  bridge('runtime_webgpu.c','js_webgpu_prepare_arithmetic_checks','',env)()
  const dispatch=bridge('runtime_webgpu.c','js_webgpu_dispatch',
    'pipeline_id,args,n_args,n_params,writes,gx,gy,gz,debug_level,elapsed_us,timing_repeats,diagnostic',env)
  assert.equal(await dispatch(1,0,0,0,0,1,1,1,0,0,0),failure ? -1 : 0)
  assert.equal(dispatches,1);assert.equal(entries.at(-1).binding,1)
  assert.equal(allocated.length,2)
  assert(allocated.every(b=>b.destroyed),'standalone arithmetic check retained storage')
}

;(async () => {
  await checkPipelineOwnership()
  let aliasCases=0
  for (const policy of ['batched-reuse','separate-fresh']) await checkCheckedReadback(policy)
  await checkReadbackStaging()
  for (const failure of [null,'arithmetic','map','scope']) {
    await checkArithmeticReadback(failure)
    await checkArithmeticDispatch(failure)
  }
  for (const address of [1024, 0x80000400, 0x80000400 | 0]) {
    for(const batched of [false,true])aliasCases+=await checkWebgpuAliases(address,batched)
    await checkHostCopies(address)
    for (const timed of [false, true]) await checkWebgpu(address, timed)
    await checkWebgpu(address, true, true)
    await checkWebgpu(address, true, false, 128)
    await checkWebgpu(address, false, false, 128)
    await checkWebgpu(address, true, true, 128)
    await checkWebgpu(address, true, false, -1)
    await checkWebgpu(address, true, true, -1)
    await checkWebgpu(address, true, true, -1, 200, 3)
    await checkWebgpu(address, true, false, -1, 0)
    await checkWebgpu(address, true, false, -1, 1)
    await checkWebgpu(address, true, false, -1, 10000)
    for (let count = 0; count <= 9; count++) checkWasm(address, count)
  }
  for (const policy of ['batched-reuse','separate-fresh']) await checkGroupedReadback(policy)
  console.log(`Wasm addresses, timing and readback staging: 107 scenarios passed; ${aliasCases} alias scenarios passed`)
})().catch(error => { console.error(error); process.exitCode = 1 })
