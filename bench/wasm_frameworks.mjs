// Shared Polygrad workloads and optional public API comparisons.
// API timings include final readback with resident inputs.
import { createRequire } from 'node:module'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

const require = createRequire(import.meta.url)

export function polygradWorkload(pg, name) {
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
  const norm = (x, w) => x.mul(x.mul(x).mean(-1, true).add(1e-5).rsqrt()).mul(w)
  return {
    muladd: (x, y, z) => x.mul(y).add(z),
    custom,
    rmsnorm: norm,
    rms_custom: rmsCustom,
    dot127: (x, y) => x.mul(y).sum(-1),
    dot128: (x, y) => x.mul(y).sum(-1),
    softmax: x => x.softmax(-1),
    swiglu: (x, y) => x.silu().mul(y),
    gemm: (x, w) => x.matmul(w),
    tail: (x, w) => x.matmul(w),
    projection: (x, w, b) => x.reshape(-1, x.shape.at(-1)).matmul(w.transpose(0, 1)).add(b).relu(),
    attention: (q, k, v) => q.matmul(k.transpose(-1, -2)).mul(q.shape.at(-1) ** -0.5).softmax(-1).matmul(v),
    strided: (x, w) => x.mul(w).sum(1),
    softmax_shift: x => x.softmax(-1),
    rms_small: norm,
    batched: (x, w) => x.matmul(w.transpose(-1, -2)),
    ffn: (x, g, u, d) => x.matmul(g.transpose(0, 1)).silu().mul(x.matmul(u.transpose(0, 1))).matmul(d.transpose(0, 1)),
  }[name]
}

function polygrad(cfg, inputs) {
  const pg = require('../js').create({core:'wasm', device:'cpu'})
  const banks = inputs.map(xs => xs.map((x, i) => new pg.Tensor(x).reshape(...cfg.shapes[i]).realize()))
  const jit = pg.jit(polygradWorkload(pg, cfg.case))
  return {
    info: {mode:'polygrad-jit'},
    call(i) { return jit(...banks[i]) },
    data(out) { return out.toArray() },
    device(out) { return out.uop.device === 'WASM' },
    verify() {
      if (jit.stats().replayCount !== cfg.warmup + cfg.samples)
        throw Error('expected a Wasm JIT replay for every warmup and timed call')
    },
    close() { jit.dispose(); for (const x of banks.flat()) x.dispose(); pg.dispose() }
  }
}

async function jax(cfg, inputs, load) {
  const {numpy:np, nn, init, defaultDevice, jit} = load('@jax-js/jax')
  if (!(await init('wasm')).includes('wasm')) throw Error('JAX-JS Wasm unavailable')
  defaultDevice('wasm')
  const banks = inputs.map(xs => xs.map((x, i) => np.array(x, {shape:cfg.shapes[i], device:'wasm'})))
  const dot = (x, y) => np.sum(x.mul(y), -1)
  const linear = (x, w) => np.matmul(x, np.swapaxes(w, -1, -2))
  const rms = (x, w) => x.ref.div(np.sqrt(np.mean(np.square(x), -1, {keepdims:true}).add(1e-5))).mul(w)
  const softmax = x => nn.softmax(x, -1)
  const muladd = (x, y, z) => x.mul(y).add(z)
  const fn = jit({
    muladd, custom:muladd, rmsnorm:rms, rms_custom:rms, rms_small:rms,
    dot127:dot, dot128:dot, softmax, softmax_shift:softmax,
    strided: (x, w) => np.sum(x.mul(w), 1),
    swiglu: (x, y) => nn.silu(x).mul(y),
    gemm:np.matmul, tail:np.matmul, batched:linear,
    projection: (x, w, b) => nn.relu(linear(x.reshape([-1, x.shape.at(-1)]), w).add(b)),
    attention: (q, k, v) => np.matmul(softmax(linear(q, k).mul(q.shape.at(-1) ** -0.5)), v),
    ffn: (x, g, u, d) => linear(nn.silu(linear(x.ref, g)).mul(linear(x, u)), d)
  }[cfg.case], {device:'wasm'})
  const meta = JSON.parse(readFileSync(resolve(cfg.js_deps, 'node_modules/@jax-js/jax/package.json'), 'utf8'))
  return {
    info: {mode:'jax-js-jit', version:meta.version},
    call(i) { return fn(...banks[i].map(x => x.ref)) },
    data(out) { return out.dataSync() }, // JAX-JS consumes the output reference here.
    device(out) { return out.device === 'wasm' },
    verify() {
      if (banks.flat().some(x => x.refCount !== 1)) throw Error('unbalanced JAX-JS input references')
    },
    close() { fn.dispose(); for (const x of banks.flat()) x.dispose() }
  }
}

async function tfjs(cfg, inputs, load) {
  const tf = load('@tensorflow/tfjs'), wasm = load('@tensorflow/tfjs-backend-wasm')
  wasm.setThreadsCount(1)
  if (!await tf.setBackend('wasm') || wasm.getThreadsCount() !== 1) throw Error('expected single-threaded TFJS Wasm')
  const banks = inputs.map(xs => xs.map((x, i) => tf.tensor(x, cfg.shapes[i], 'float32')))
  const tensors = tf.memory().numTensors
  const muladd = (x, y, z) => x.mul(y).add(z)
  const rms = (x, w) => x.mul(x.square().mean(-1, true).add(1e-5).rsqrt()).mul(w)
  const dot = (x, y) => x.mul(y).sum(-1)
  const linear = (x, w) => tf.matMul(x, w, false, true)
  const silu = x => x.mul(x.sigmoid())
  const fn = {
    muladd, custom:muladd, rmsnorm:rms, rms_custom:rms, rms_small:rms,
    dot127:dot, dot128:dot, softmax:tf.softmax, softmax_shift:tf.softmax,
    strided: (x, w) => x.mul(w).sum(1),
    swiglu: (x, y) => silu(x).mul(y),
    gemm:tf.matMul, tail:tf.matMul, batched:linear,
    projection: (x, w, b) => linear(x.reshape([-1, x.shape.at(-1)]), w).add(b).relu(),
    attention: (q, k, v) => tf.matMul(linear(q, k).mul(q.shape.at(-1) ** -0.5).softmax(), v),
    ffn: (x, g, u, d) => linear(silu(linear(x, g)).mul(linear(x, u)), d)
  }[cfg.case]
  return {
    info: {mode:'tfjs-eager', version:tf.version.tfjs, threads:wasm.getThreadsCount()},
    call(i) { return tf.tidy(() => fn(...banks[i])) },
    data(out) { try { return out.dataSync() } finally { out.dispose() } },
    device() { return tf.getBackend() === 'wasm' },
    verify() {
      if (tf.memory().numTensors !== tensors) throw Error('unreleased TFJS tensors')
    },
    close() { tf.dispose(banks) }
  }
}

export async function framework(cfg, inputs) {
  const load = createRequire(resolve(cfg.js_deps, 'package.json'))
  const api = await {
    'pg-wasm-api': () => polygrad(cfg, inputs),
    'jax-wasm': () => jax(cfg, inputs, load),
    'tfjs-wasm': () => tfjs(cfg, inputs, load)
  }[cfg.backend]()
  let shape, dtype, data, calls = 0
  return {
    info: api.info,
    run(i) {
      const out = api.call(i)
      // Check device on capture and first replay, before timing starts.
      if (calls++ < 3 && !api.device(out)) throw Error('expected Wasm execution')
      shape = out.shape
      dtype = out.dtype
      data = api.data(out)
    },
    read() {
      if (dtype !== 'float32' || JSON.stringify(shape) !== JSON.stringify(cfg.output))
        throw Error(`unexpected output ${dtype} [${shape}]`)
      return data
    },
    verify() { api.verify() },
    close() { api.close() }
  }
}
