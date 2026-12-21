'use strict'

class PolyAsyncRequired extends Error {
  constructor(method, asyncMethod) {
    super(`${method} requires async backend work; use ${asyncMethod}`)
    this.name = 'PolyAsyncRequired'
    this.method = method
    this.asyncMethod = asyncMethod
  }
}

class PolyWasmSyncUnsupported extends Error {
  constructor(message) {
    super(message || 'synchronous WASM startup is not supported; use createAsync()')
    this.name = 'PolyWasmSyncUnsupported'
  }
}

function diagnosticError(diagnostic, fallback = 'polygrad operation failed') {
  const error = new Error(diagnostic.code === 'OPERATION_FAILED' ? fallback : diagnostic.message || fallback)
  // Preserve the JS spelling only for the original empty-capture message.
  if (diagnostic.code === 'JIT_CAPTURE_FAILED' && diagnostic.message === "didn't JIT anything")
    error.message = "didn't jit anything"
  error.code = diagnostic.code
  error.phase = diagnostic.phase
  error.diagnostic = { ...diagnostic }
  return error
}

module.exports = { PolyAsyncRequired, PolyWasmSyncUnsupported, diagnosticError }
