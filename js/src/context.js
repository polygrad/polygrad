'use strict'

function trainingMode(value) {
  if (value === true || value === 1) return true
  if (value === false || value === 0) return false
  throw new TypeError('TRAINING must be true, false, 1 or 0')
}

// Resolve the default runtime at use time, including after disposeDefault().
// Explicit runtimes pass a closure over themselves so destructuring is safe.
function createContext(getRuntime) {
  const TRAINING = Object.freeze({
    key: 'TRAINING',
    get value() { return getRuntime()._training },
    set value(value) { getRuntime()._training = trainingMode(value) }
  })

  function enter(options, fn, asyncScope) {
    if (!options || typeof options !== 'object' || Reflect.ownKeys(options).length !== 1 ||
        !Object.prototype.hasOwnProperty.call(options, 'TRAINING')) {
      throw new TypeError('Context expects { TRAINING: boolean | 0 | 1 }')
    }
    const mode = trainingMode(options.TRAINING)
    if (typeof fn !== 'function') throw new TypeError('Context requires a callback')
    const rt = getRuntime()
    if (rt._closing) throw new Error('Runtime has been disposed')
    // A Promise can outlive its caller. Only synchronous scopes may nest.
    if (rt._asyncContext || (asyncScope && rt._contextDepth)) {
      throw new Error('Async training contexts cannot overlap on one runtime')
    }
    const previous = rt._training
    rt._contextDepth++
    rt._asyncContext = asyncScope
    rt._training = mode
    return () => {
      rt._training = previous
      rt._asyncContext = false
      rt._contextDepth--
    }
  }

  function Context(options, fn) {
    if (Object.prototype.toString.call(fn) === '[object AsyncFunction]') {
      throw new TypeError('Use ContextAsync for async callbacks')
    }
    const restore = enter(options, fn, false)
    try {
      const result = fn()
      if (result && typeof result.then === 'function') {
        // A regular function may already have started work. Observe rejection
        // since the caller receives a synchronous error instead of its Promise.
        Promise.resolve(result).catch(() => {})
        throw new TypeError('Use ContextAsync for callbacks returning a Promise')
      }
      return result
    } finally {
      restore()
    }
  }

  async function ContextAsync(options, fn) {
    const restore = enter(options, fn, true)
    try {
      return await fn()
    } finally {
      restore()
    }
  }

  return { TRAINING, Context, ContextAsync }
}

module.exports = { createContext }
