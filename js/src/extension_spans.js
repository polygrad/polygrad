'use strict'

const types = Object.freeze({
  int8: ['Int8Array', 1], uint8: ['Uint8Array', 1],
  int16: ['Int16Array', 2], uint16: ['Uint16Array', 2],
  int32: ['Int32Array', 4], uint32: ['Uint32Array', 4],
  int64: ['BigInt64Array', 8], uint64: ['BigUint64Array', 8],
  float32: ['Float32Array', 4], float64: ['Float64Array', 8],
})
const proto = Object.getPrototypeOf(Uint8Array.prototype)
const get = key => Object.getOwnPropertyDescriptor(proto, key).get
const tag = get(Symbol.toStringTag), bufferOf = get('buffer')
const lengthOf = get('length'), bytesOf = get('byteLength'), offsetOf = get('byteOffset')
const bufferBytes = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength').get
const resizable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'resizable')?.get

function validateSpan(a, args) {
  if (typeof a.dtype !== 'string' || !Object.hasOwn(types, a.dtype) || a.width !== types[a.dtype][1] ||
      !Number.isInteger(a.length) || a.length < 0 || a.length >= args.length ||
      args[a.length]?.kind !== 'int' || !['in', 'out', 'inout'].includes(a.direction))
    throw Error('invalid extension span contract')
}

function admitSpans(args, handles, values) {
  const spans = []
  args.forEach((a, i) => {
    if (a.kind !== 'span') return
    const view = handles[i]
    if (!ArrayBuffer.isView(view) || tag.call(view) !== types[a.dtype][0])
      throw TypeError(`extension span requires ${types[a.dtype][0]}`)
    const buffer = bufferOf.call(view), length = lengthOf.call(view)
    const byteLength = bytesOf.call(view), byteOffset = offsetOf.call(view)
    // Shared/resizable/detached storage cannot provide a stable synchronous loan.
    try {
      bufferBytes.call(buffer)
      if (resizable?.call(buffer)) throw Error('resizable')
      new Uint8Array(buffer, 0, 0)
    } catch (_) { throw TypeError('extension span requires an attached, fixed ArrayBuffer') }
    if (byteLength > 2147483647 || length !== values[a.length])
      throw RangeError('extension span length mismatch or byte limit exceeded')
    values[i] = length
    spans.push({index: i, view, buffer, byteOffset, byteLength, direction: a.direction})
  })
  for (let i = 0; i < spans.length; i++) for (let j = 0; j < i; j++) {
    const a = spans[i], b = spans[j]
    if (a.buffer === b.buffer && a.byteLength && b.byteLength &&
        (a.direction !== 'in' || b.direction !== 'in') &&
        a.byteOffset < b.byteOffset + b.byteLength && b.byteOffset < a.byteOffset + a.byteLength)
      throw TypeError('extension writable spans must not overlap')
  }
  return spans
}

module.exports = {validateSpan, admitSpans}
