// One isolated Node process per graph. Time only the generated Wasm launches
// with arguments already resident, including JS dispatch between kernels.
import { createRequire } from 'node:module'
import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

const require = createRequire(import.meta.url)
const cfg = JSON.parse(readFileSync(0, 'utf8'))
function read(name, Type) {
  const b = readFileSync(name)
  return new Type(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))
}
const inputs = [0, 1].map(i => cfg.shapes.map((_, j) => read(`${i}-${j}.f32`, Float32Array)))
const expected = [0, 1].map(i => read(`${i}.f64`, Float64Array))
let maxError = 0

function check(actual, bank) {
  const ref = expected[bank]
  if (!(actual instanceof Float32Array) || actual.length !== ref.length) throw Error('expected flat float32 output of length ' + ref.length)
  for (let i = 0; i < ref.length; i++) {
    const err = Math.abs(actual[i] - ref[i])
    if (!Number.isFinite(err) || err > cfg.atol + cfg.rtol * Math.abs(ref[i]))
      throw Error(`bank ${bank} at ${i} got ${actual[i]}, expected ${ref[i]}`)
    maxError = Math.max(maxError, err)
  }
}

function workload(pg) {
  const custom = (x, y, z) => pg.Tensor.empty(x.shape, {dtype:'float32'}).customKernel(x, y, z, (out, a, b, c) => {
    const i = pg.uop.range(out.numel(), 0, pg.uop.AxisType.WEAK)
    return out.index(i).store(a.index(i).mul(b.index(i)).add(c.index(i))).end(i).sink(new pg.uop.KernelInfo('bench_muladd'))
  })[0]
  const rmsCustom = (x, w) => {
    const [rows, width] = x.shape
    const inv = pg.Tensor.empty([rows], {dtype:'float32'}).customKernel(x, (out, a) => {
      const i = pg.uop.range(rows, 0, pg.uop.AxisType.WEAK)
      const k = pg.uop.range(width, 1, pg.uop.AxisType.WEAK)
      const v = a.index(i, k)
      const scale = v.mul(v).sum(k).mul(1 / width).add(1e-5).sqrt().reciprocal()
      return out.index(i).store(scale).end(i).sink(new pg.uop.KernelInfo('bench_inv_rms'))
    })[0]
    return x.mul(inv.reshape(rows, 1)).mul(w)
  }
  return {
    muladd: (x, y, z) => x.mul(y).add(z),
    custom,
    rmsnorm: (x, w) => x.mul(x.mul(x).mean(-1, true).add(1e-5).rsqrt()).mul(w),
    rms_custom: rmsCustom,
    dot127: (x, y) => x.mul(y).sum(-1),
    dot128: (x, y) => x.mul(y).sum(-1),
    softmax: x => x.softmax(-1),
    swiglu: (x, y) => x.silu().mul(y),
    gemm: (x, w) => x.matmul(w),
    tail: (x, w) => x.matmul(w),
    projection: (x, w, b) => x.reshape(-1, x.shape.at(-1)).matmul(w.transpose(0, 1)).add(b).relu(),
    attention: (q, k, v) => q.matmul(k.transpose(-1, -2)).mul(q.shape.at(-1) ** -0.5).softmax(-1).matmul(v),
  }[cfg.case]
}

// Record the actual call sequence, including repeated uses of one module.
// Keep the original kernel functions and the entire JIT alive through replay.
function polygrad() {
  const modules = new WeakMap()
  let trace = null, next = 0
  WebAssembly.Module = new Proxy(WebAssembly.Module, {
    construct(Target, args) {
      const mod = new Target(...args)
      if (Target.exports(mod).some(e => e.name === 'kernel')) modules.set(mod, Buffer.from(args[0]))
      return mod
    }
  })
  WebAssembly.Instance = new Proxy(WebAssembly.Instance, {
    construct(Target, args) {
      const instance = new Target(...args)
      const fn = instance.exports.kernel
      if (!fn) return instance
      writeFileSync(`kernel${next++}.wasm`, modules.get(args[0]))
      function kernel(...params) {
        if (trace) trace.push(() => fn(...params))
        return fn(...params)
      }
      Object.defineProperty(kernel, 'length', {value:fn.length})
      return {exports:{...instance.exports, kernel}}
    }
  })
  const pg = require('../js').create({core:'wasm', device:'cpu'})
  const banks = inputs.map(xs => xs.map((x, i) => new pg.Tensor(x).reshape(...cfg.shapes[i]).realize()))
  const jit = pg.jit(workload(pg))
  for (let i = 0; i < 2; i++) check(jit(...banks[i]).toArray(), i)
  const traces = []
  let out
  for (let i = 0; i < 2; i++) {
    const before = pg.stats().coreStats.kernelCount
    trace = []
    out = jit(...banks[i])
    traces.push(trace)
    trace = null
    if (!traces[i].length || traces[i].length !== pg.stats().coreStats.kernelCount - before)
      throw Error('Wasm launch trace does not cover all replay kernels')
    if (out.uop.device !== 'WASM' || JSON.stringify(out.shape) !== JSON.stringify(cfg.output))
      throw Error(`unexpected output ${out.uop.device} ${out.shape}`)
    check(out.toArray(), i)
  }
  if (jit.stats().replayCount !== 2 || traces[0].length !== traces[1].length) throw Error('inconsistent JIT replay')
  return {
    kernels: traces[0].length,
    run(i) { for (const launch of traces[i]) launch() },
    read() { return out.toArray() },
    close() { jit.dispose(); for (const x of banks.flat()) x.dispose(); pg.dispose() }
  }
}

async function tinygrad() {
  const wasm = await require(resolve('net.cjs'))()
  const allocate = n => {
    const ptr = wasm._malloc(n)
    if (!ptr) throw Error('Wasm allocation failed')
    return ptr
  }
  const out = allocate(expected[0].length * 4)
  const banks = inputs.map(xs => xs.map(x => {
    const ptr = allocate(x.byteLength)
    wasm.HEAPF32.set(x, ptr >>> 2)
    return ptr
  }))
  return {
    // The exported module has one net entry point. LLVM can inline or fuse its calls.
    kernels: null,
    run(i) { wasm._net(out, ...banks[i]) },
    read() { return wasm.HEAPF32.slice(out >>> 2, (out >>> 2) + expected[0].length) },
    close() {}
  }
}

const runner = cfg.backend.startsWith('tg-') ? await tinygrad() : polygrad()
const samples = []
try {
  for (let i = 0; i < 2 + cfg.warmup + cfg.samples; i++) {
    const start = process.hrtime.bigint()
    runner.run(i % 2)
    const us = Number(process.hrtime.bigint() - start) / 1000
    check(runner.read(), i % 2)
    if (i >= 2 + cfg.warmup) samples.push(us)
  }
  console.log(JSON.stringify({samples_us:samples, max_abs_err:maxError, kernels:runner.kernels, scope:'wasm_launches', node:process.version}))
} finally {
  runner.close()
}
