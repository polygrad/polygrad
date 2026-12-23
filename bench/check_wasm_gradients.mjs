// One eager forward and seeded backward pass. Python checks the resulting
// FP32 arrays against independent NumPy and PyTorch CPU expressions.
import { createRequire } from 'node:module'
import { readFileSync, writeFileSync } from 'node:fs'
import { polygradWorkload } from './wasm_frameworks.mjs'

const cfg = JSON.parse(readFileSync(0, 'utf8'))
const { create } = createRequire(import.meta.url)('../js')
const pg = create({core:'wasm', device:'cpu', kernels:cfg.kernels})

function tensor(file, shape) {
  const b = readFileSync(file)
  const data = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
  return new pg.Tensor(data).reshape(...shape).realize()
}

try {
  const inputs = cfg.shapes.map((shape, i) => tensor('input' + i, shape))
  const out = polygradWorkload(pg, cfg.name)(...inputs)
  const grads = cfg.backward ? out.gradient(...inputs, {gradient:tensor('seed', cfg.output)}) : []
  if (grads.length !== (cfg.backward ? inputs.length : 0)) throw Error('unexpected gradient count')
  const shapes = [cfg.output, ...cfg.shapes]
  for (const [i, x] of [out, ...grads].entries()) {
    if (x.uop.device !== 'WASM' || x.dtype !== 'float32' || JSON.stringify(x.shape) !== JSON.stringify(shapes[i]))
      throw Error('wrong Wasm device, dtype or shape for result ' + i)
    writeFileSync('output' + i, x.toArray())
  }
} finally {
  pg.dispose()
}
