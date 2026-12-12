/* Runs in Node or in the existing browser harness. No consumer private glue. */
async function checkExtension(pg,source,create) {
  const author=await pg.loadExtension(source),owned=[]
  const own=t=>{owned.push(t);return t}
  const theta=own(pg.Tensor.empty(3)),X=own(pg.Tensor.empty(6,3)),y=own(pg.Tensor.empty(6))
  await theta.copyFromAsync(new Float32Array([1,2,3]))
  await X.copyFromAsync(new Float32Array(18));await y.copyFromAsync(new Float32Array(6))
  const equal=(a,b)=>{if(a.length!==b.length||a.some((v,i)=>v!==b[i]))throw Error(`${a} != ${b}`)}
  const reject=(fn,pattern)=>{try{fn()}catch(e){if(pattern.test(e.message))return;throw e}throw Error('expected rejection')}
  let model,restored
  try {
    if(pg.device==='webgpu') {
      const pending=theta.toArrayAsync()
      try {reject(()=>author.build([theta,X,y],[0]),/idle runtime/)}
      finally {await pending}
    }
    if(pg.core==='native') {
      const legacy = JSON.parse(source.manifest())
      delete legacy.construction_abi
      let rejected=false
      try {await pg.loadExtension({bind:source.bind,build:source.build,abi:()=>-1,
        manifest:()=>JSON.stringify(legacy)})}
      catch(e) {if(!/ABI mismatch/.test(e.message))throw e;rejected=true}
      if(!rejected)throw Error('extension ABI mismatch was accepted')
      const compatible = await pg.loadExtension({bind:source.bind, build:source.build,
        abi:()=>-1, manifest:source.manifest})
      compatible.dispose() // Construction ABI is independent of the core ABI.
      for (const change of [{construction_abi:2}, {construction_abi:true}, {imports:['poly_missing']}]) {
        let called = false, rejected = false
        try { await pg.loadExtension({abi:source.abi, build:source.build,
          bind:()=>{called=true;return true}, manifest:()=>JSON.stringify({...JSON.parse(source.manifest()),...change})}) }
        catch(e) { if(!/ABI mismatch|unsupported extension manifest/.test(e.message))throw e;rejected=true }
        if(!rejected||called)throw Error('incompatible extension reached bind')
      }
    }
    if(create) {
      const other=await create({core:pg.core,device:pg.device==='wasm'?'cpu':pg.device}),foreign=other.Tensor.empty(3)
      try {reject(()=>author.build([foreign,X,y],[0]),/runtime/)}
      finally {foreign.dispose();await other.dispose()}
    }
    const disposed=pg.Tensor.empty(3);disposed.dispose()
    reject(()=>author.build([disposed,X,y],[0]),/live Tensors/)
    reject(()=>author.build([theta,X,y],[NaN]),/scalar/)
    if(pg.core==='wasm') {
      const M=pg._core.Module,original=M._poly_tensor_assign
      let failed
      try {
        M._poly_tensor_assign=()=>{throw Error('injected bridge error')}
        failed=await pg.loadExtension(source)
      } finally {M._poly_tensor_assign=original}
      try {reject(()=>failed.build([theta,X,y],[2]),/injected bridge error/)}
      finally {failed.dispose()}
    }
    reject(()=>author.build([theta,X,y],[2]),/construction failed/)
    equal(await theta.toArrayAsync(),[1,2,3])
    for (const [kind, value, expected, derivative] of [
      [5,8,1.1224297172982928e-29,-1.8097067968559843e-28],
      [6,0,0,.886226925452758], [7,.5,0,2.5066282746310005],
      [8,6,1.7061176684318005,.1813229557371153],
      [9,3.2,.8854048271549091,.9988388912865996],
      [10,-12,-75.4106730015688,12.0822141752545]
    ]) {
      const x=own(pg.Tensor.empty(1))
      await x.copyFromAsync(new Float32Array([value]))
      const [y,g]=author.build([x,x,x],[kind]);own(y);own(g)
      const outputs={value:y,gradient:g}
      if(kind===9) {
        const sum=own(g.sum()),[second]=sum.gradient(x)
        outputs.second=own(second)
      }
      const original=await pg.Model.fromTensors({inputs:{x},outputs})
      let restored
      try {
        restored=pg.Model.load(await original.saveAsync())
        for(const m of [original,restored]) {
          const got=await m.callAsync('forward',{x:new Float32Array([value])})
          const checks=[['value',expected],['gradient',derivative]]
          if(kind===9)checks.push(['second',.3663211907314008])
          for(const [name,want] of checks) {
            const error=Math.abs(got[name][0]-want)
            if(!Number.isFinite(error)||error>4e-5*(Math.abs(want)||1))
              throw Error(`extension probability ${kind}/${name}: ${got[name][0]} != ${want}`)
          }
        }
      } finally {if(restored)await restored.dispose();await original.dispose()}
    }
    // Exercise both the frontend pair adapter and separate author/core heaps.
    for(const kind of [0,13,14]) {
      const rows=pg.uop.variable(`qr_rows_${kind}`,2,5).bind(2)
      const x=own(pg.Tensor.empty([rows,2]))
      const pair=kind?author.build([x,x,x],[kind]):[x.qr('r')]
      pair.forEach(own)
      let qr=await pg.Model.fromTensors({inputs:{x},outputs:{r:pair[0]}})
      try {
        for(const count of [2,5,3,2]) {
          const data=Float32Array.from({length:count*2},(_,i)=>i%2?((i>>1)%3)-.75:(i>>1)+1)
          const r=(await qr.forwardAsync({x:{data,shape:[count,2]}})).r
          if(r.length!==4||Array.from(r).some(v=>!Number.isFinite(v))||Math.abs(r[2])>2e-5)throw Error('QR shape or triangle')
          for(let j=0;j<2;j++)for(let k=0;k<2;k++) {
            let expected=0
            for(let i=0;i<count;i++)expected+=data[i*2+j]*data[i*2+k]
            const actual=r[j]*r[k]+r[2+j]*r[2+k]
            if(Math.abs(actual-expected)>3e-5*(1+Math.abs(expected)))throw Error('QR Gram mismatch')
          }
          if(count===5) {
            const bytes=await qr.saveAsync();await qr.dispose();qr=pg.Model.load(bytes)
            await qr.placeAsync(String(pg.device).toUpperCase())
          }
        }
      } finally {await qr.dispose()}
    }
    const matrix=own(new pg.Tensor([[1,2],[3,-1],[2,4]]))
    const [q,r]=author.build([matrix,matrix,matrix],[15]);own(q);own(r)
    const reconstructed=own(q.dot(r))
    const got=await reconstructed.toTypedArrayAsync()
    if(got.some((v,i)=>Math.abs(v-[1,2,3,-1,2,4][i])>2e-5))throw Error('QR pair output mismatch')
    const ownerCount=pg.stats().coreStats.tensorRecords
    for(const kind of [16,17])reject(()=>author.build([matrix,matrix,matrix],[kind]),/construction failed/)
    if(pg.stats().coreStats.tensorRecords!==ownerCount)throw Error('failed QR author retained output')
    const a=own(new pg.Tensor([[0,3,0],[4,0,0]]))
    const [ns,sigma]=author.build([a,a,a],[18]);own(ns);own(sigma)
    for(const [t,expected] of [[ns,[0,.792,0,.944,0,0]],[sigma,[4,3]]]) {
      const actual=await t.toTypedArrayAsync()
      if(actual.length!==expected.length||actual.some((v,i)=>!(Math.abs(v-expected[i])<1e-5)))
        throw Error('linalg author output mismatch')
    }
    const diagonal=own(new pg.Tensor([[4,0],[0,-1]]))
    const [eig,basis]=author.build([diagonal,diagonal,diagonal],[19]);own(eig);own(basis)
    const [pinv,solution]=author.build([diagonal,diagonal,diagonal],[20]);own(pinv);own(solution)
    equal(await eig.toArrayAsync(),[-1,4])
    equal((await basis.toArrayAsync()).map(Math.abs),[0,1,1,0])
    equal(await pinv.toArrayAsync(),[.25,0,0,0])
    equal(await solution.toArrayAsync(),[1,0,0,0])
    const arrays=author.build([theta,X,y],[4]);arrays.forEach(own)
    equal(await arrays[0].toArrayAsync(),[2,3])
    equal(await arrays[1].toArrayAsync(),[1,2,3])
    const unsorted=own(pg.Tensor.empty(4))
    await unsorted.copyFromAsync(new Float32Array([2,-1,2,0]))
    const sorted=author.build([unsorted,X,y],[3]);sorted.forEach(own)
    equal(await sorted[0].toArrayAsync(),[-1,0,2,2])
    equal(await sorted[1].toArrayAsync(),[1,3,0,2])
    // Internal views may exceed the eight-axis named-binding limit.
    const flat=own(pg.Tensor.empty(512)),cube=own(flat.reshape(Array(9).fill(2)))
    const window=own(cube.shrink([...Array(8).fill([0,2]),[0,1]])),out=own(window.reshape(256))
    const highRank=await pg.Model.fromTensors({inputs:{flat},outputs:{out}})
    try {
      const result=await highRank.callAsync('forward',{flat:Float32Array.from({length:512},(_,i)=>i)})
      equal(result.out,Float32Array.from({length:256},(_,i)=>i*2))
    } finally {await highRank.dispose()}
    const sortInput=own(pg.Tensor.empty(448,{dtype:'int32'}))
    const [sortValues,sortIndices]=sortInput.sort();own(sortValues);own(sortIndices)
    const sortModel=await pg.Model.fromTensors({inputs:{x:sortInput},outputs:{sorted:sortValues}})
    let sortRestored
    try {
      sortRestored=pg.Model.load(await sortModel.saveAsync())
      const input=Int32Array.from({length:448},(_,i)=>447-i)
      for(const m of [sortModel,sortRestored]) {
        const result=await m.callAsync('forward',{x:input})
        equal(result.sorted,Int32Array.from({length:448},(_,i)=>i))
      }
    } finally {if(sortRestored)await sortRestored.dispose();await sortModel.dispose()}
    const [logp,gradient]=author.build([theta,X,y],[0]);own(logp);own(gradient)
    model=await pg.Model.fromTensors({inputs:{theta},outputs:{logp,gradient}})
    author.dispose()
    reject(()=>author.build([theta,X,y],[0]),/disposed/)
    restored=pg.Model.load(await model.saveAsync())
    for(const m of [model,restored]) {
      const got=await m.callAsync('forward',{theta:new Float32Array([-4,0,7])})
      equal(got.gradient,[4,0,-7]);equal(got.logp,[-32.5])
    }
  } finally {
    if(restored)await restored.dispose();if(model)await model.dispose()
    for(const t of owned)await t.dispose();author.dispose()
  }
  pg.clearScheduleCache();pg.collect()
  const s=pg.stats().coreStats
  if(s.tensorRecords||s.bufferOwnedBytes)throw Error(`extension leak: ${JSON.stringify(s)}`)
  return {gradient:'passed',probability:'passed',checkpoint:'passed',rollback:'passed',bufferBytes:s.bufferOwnedBytes}
}
if(typeof module!=='undefined')module.exports=checkExtension
