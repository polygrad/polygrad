'use strict'

const { UOp } = require('./uop/ops')
const { PolyAsyncRequired } = require('./errors')

function assertJitExecution(runtime) {
  if (runtime._jitCapture && !runtime._jitCapture._callbackActive) {
    throw new Error('execution during JIT capture must start before the callback\'s first await; ' +
      'realize before the first await, or build lazily and return the Tensors. ' +
      'Wait for the JIT call before starting unrelated work on this Runtime.')
  }
}

// Tinygrad Tensor._buffer rejects reads whose values would be baked into capture.
function assertJitBufferAccess(runtime) {
  if (runtime._jitCapture) {
    throw new Error('cannot access tensor data during JIT capture, the value will be baked in')
  }
}

function flattenTensors(value, Tensor, out) {
  if (value instanceof Tensor) {
    out.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) flattenTensors(item, Tensor, out)
    return
  }
  if (value && typeof value === 'object') {
    for (const key of Object.keys(value).sort()) flattenTensors(value[key], Tensor, out)
  }
}

function retTensors(value, Tensor, out) {
  if (value == null) return
  if (value instanceof Tensor) {
    out.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) retTensors(item, Tensor, out)
    return
  }
  if (value && typeof value === 'object') {
    for (const key of Object.keys(value).sort()) retTensors(value[key], Tensor, out)
    return
  }
  throw new Error(`jit return contains non-Tensor value of type ${typeof value}`)
}

function inputTensors(args, Tensor) {
  const inputs = []
  for (const arg of args) flattenTensors(arg, Tensor, inputs)
  return inputs
}

function inputSignature(inputs) {
  return JSON.stringify(inputs.map(t => ({
    shape: t.shape,
    dtype: t.dtype,
    device: t.device
  })))
}

function resolveUserReturn(value) {
  if (value && typeof value.then === 'function') {
    throw new Error('jit function returned a Promise; use jit.async or compileAsync')
  }
  return value
}

function checkDuplicateBuffers(inputs) {
  const seen = new Set()
  for (const t of inputs) {
    const {ffi, ctx} = t._rt._core
    const input = new UOp(ctx, ffi, t._currentUopRaw(), false)
    const b = ffi.poly_uop_buffer(ctx, input._baseRaw)
    const key = b ? String(ffi.poly_uop_key(b)) : '0'
    if (key === '0') throw new Error('jit inputs must be real buffers')
    if (seen.has(key)) throw new Error('duplicate inputs to jit')
    seen.add(key)
  }
}

function tensorHandles(inputs) {
  return inputs.map(t => t._tensor)
}

function nowMs() {
  if (typeof performance !== 'undefined' && performance && typeof performance.now === 'function') {
    return performance.now()
  }
  return Date.now()
}

function realizeReturn(value, Tensor) {
  const outs = []
  retTensors(value, Tensor, outs)
  for (const t of outs) t.realize()
  return outs
}

async function realizeReturnAsync(value, Tensor) {
  const outs = []
  retTensors(value, Tensor, outs)
  for (const t of outs) await t._realizeAsyncUnleased()
  return outs
}

function createBoundJit(runtime) {
  const Tensor = runtime.Tensor
  const { ffi, ctx } = runtime._core
  const live = new Set()

  class Jit {
    constructor(fxn, opts) {
      if (runtime._closing || !runtime._core) throw new Error('polygrad runtime has been disposed')
      if (typeof fxn !== 'function') throw new TypeError('jit requires a function')
      opts = opts || {}
      this.fxn = fxn
      this.prune = Boolean(opts.prune)
      this.cnt = 0
      this.captured = false
      this.ret = null
      this.signature = null
      this.inputShapes = null
      this.inputCount = 0
      this._jit = 0
      this.disposed = false
      this._resetting = false
      this._activeAsync = 0
      this._idleWaiters = []
      this._disposePromise = null
      this._resetPromise = null
      this._callbackActive = false
      this._capturePending = []
      this.callCount = 0
      this.replayCount = 0
      this.lastCallMs = 0
      live.add(this)
    }

    _clear() {
      if (this._jit && ffi.poly_jit_free) ffi.poly_jit_free(this._jit)
      this._jit = 0
      this.cnt = 0
      this.captured = false
      this.ret = null
      this.signature = null
      this.inputShapes = null
      this.inputCount = 0
      this.callCount = 0
      this.replayCount = 0
      this.lastCallMs = 0
    }

    _waitForAsync() {
      if (this._activeAsync === 0) return Promise.resolve()
      return new Promise(resolve => this._idleWaiters.push(resolve))
    }

    _endAsync() {
      this._activeAsync--
      if (this._activeAsync === 0) {
        const waiters = this._idleWaiters.splice(0)
        for (const resolve of waiters) resolve()
      }
    }

    reset() {
      if (this.disposed) throw new Error('jit has been disposed')
      if (runtime._closing) throw new Error('polygrad runtime is closing')
      if (this._resetting) return this._resetPromise
      if (!runtime._usesAsyncHostBridge() && this._activeAsync === 0) {
        this._clear()
        return undefined
      }
      this._resetting = true
      this._resetPromise = runtime._withAsync(async () => {
        await this._waitForAsync()
        this._clear()
      }, true).finally(() => {
        this._resetting = false
        this._resetPromise = null
      })
      return this._resetPromise
    }

    dispose(force = false) {
      // Runtime teardown already drained admitted calls. It must also retire
      // owners whose explicit disposal joined that same teardown Promise.
      if (force) {
        this.disposed = true
        live.delete(this)
        this._clear()
        return undefined
      }
      if (this.disposed) return this._disposePromise
      this.disposed = true
      if (runtime._closing) return this._disposePromise = runtime._disposePromise
      live.delete(this)
      if (!runtime._usesAsyncHostBridge() && this._activeAsync === 0) {
        this._clear()
        return this._disposePromise = undefined
      }
      this._disposePromise = runtime._withAsync(async () => {
        await this._waitForAsync()
        this._clear()
      }, true)
      return this._disposePromise
    }

    get scheduleCount() {
      return this._jit && ffi.poly_jit_schedule_count ? ffi.poly_jit_schedule_count(this._jit) : 0
    }

    get schedule_count() {
      return this.scheduleCount
    }

    stats() {
      return {
        captured: this.captured,
        disposed: this.disposed,
        prune: this.prune,
        callCount: this.callCount,
        replayCount: this.replayCount,
        lastCallMs: this.lastCallMs,
        scheduleCount: this.scheduleCount,
        schedule_count: this.schedule_count,
        inputCount: this.inputCount
      }
    }

    _checkInputShapes(inputs) {
      // C validates normalized views, dtype and exact device before execution.
      // Keep the frontend's stricter shape check: a bare C BUFFER view can
      // deliberately accept a different backing-buffer size.
      if (JSON.stringify(inputs.map(t => t.shape)) !== this.inputShapes) {
        throw new Error(`args mismatch in jit: expected ${this.signature}, got ${inputSignature(inputs)}`)
      }
    }

    _throwReplayError(inputs) {
      // Device strings and the full signature are only needed for diagnostics.
      const sig = inputSignature(inputs)
      if (sig !== this.signature) {
        throw new Error(`args mismatch in jit: expected ${this.signature}, got ${sig}`)
      }
      throw new Error('poly_jit_run failed')
    }

    call(...args) {
      assertJitExecution(runtime)
      if (this.disposed) throw new Error('jit has been disposed')
      if (runtime._closing) throw new Error('polygrad runtime is closing')
      if (this._resetting) throw new Error('jit is resetting')
      if (this._activeAsync) throw new Error('jit already has an active call')
      if (!ffi.poly_jit_new) throw new Error('polygrad core does not expose poly_jit')
      const callStart = nowMs()
      let replayed = false

      const inputs = inputTensors(args, Tensor)
      if (inputs.length === 0) throw new Error('jit requires at least one Tensor input')
      if (this.cnt > 0 && inputs.some(t => t._ctx !== ctx)) throw new Error('jit inputs must share runtime context')
      // tinygrad/engine/jit.py:233-235 realizes only inputs whose recursive
      // UOp base is not allocated. An absent Polygrad physical root also
      // requires requested-device placement even if the logical HOST base is
      // already allocated.
      for (const t of inputs) {
        if (!ffi.poly_tensor_uop_physical(t._tensor) ||
            !new UOp(ctx, ffi, t._currentUopRaw(), false).isRealized) t.realize()
      }
      checkDuplicateBuffers(inputs)

      let ret
      if (this.cnt === 0) {
        ret = resolveUserReturn(this.fxn(...args))
        realizeReturn(ret, Tensor)
      } else if (this.cnt === 1) {
        // Match tinygrad/engine/jit.py:278-284: reject nested capture before
        // allocating or replacing this wrapper's private C JIT.
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
        }
        const sig = inputSignature(inputs)
        this._jit = ffi.poly_jit_new(ctx)
        if (!this._jit) throw new Error('poly_jit_new failed')
        if (ffi.poly_jit_set_prune(this._jit, this.prune) !== 0) {
          this._clear()
          throw new Error('poly_jit_set_prune failed')
        }
        if (ffi.poly_jit_begin_capture(this._jit, tensorHandles(inputs)) !== 0) {
          this._clear()
          throw new Error('poly_jit_begin_capture failed')
        }
        runtime._jitCapture = this
        this._callbackActive = true
        try {
          ret = resolveUserReturn(this.fxn(...args))
          realizeReturn(ret, Tensor)
          const liveHandles = tensorHandles(Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx))
          if (ffi.poly_jit_end_capture(this._jit, liveHandles) !== 0) throw new Error("didn't jit anything")
        } catch (err) {
          if (this._jit && ffi.poly_jit_cancel_capture) ffi.poly_jit_cancel_capture(this._jit)
          if (this._jit) ffi.poly_jit_free(this._jit)
          this._jit = 0 // Preserve cnt=1 so the next call retries capture.
          throw err
        } finally {
          this._callbackActive = false
          runtime._jitCapture = null
        }
        this.ret = ret
        this.signature = sig
        this.inputShapes = JSON.stringify(JSON.parse(sig).map(t => t.shape))
        this.inputCount = inputs.length
        this.captured = true
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        this._checkInputShapes(inputs)
        if (ffi.poly_jit_run(this._jit, tensorHandles(inputs)) !== 0) {
          this._throwReplayError(inputs)
        }
        ret = this.ret
        replayed = true
      }

      this.cnt++
      this.callCount++
      if (replayed) this.replayCount++
      this.lastCallMs = nowMs() - callStart
      return ret
    }

    callAsync(...args) {
      if (this.disposed) return Promise.reject(new Error('jit has been disposed'))
      if (this._resetting) return Promise.reject(new Error('jit is resetting'))
      if (runtime._jitCapture && this.cnt === 1)
        return Promise.reject(new Error('having TinyJit inside another TinyJit is not supported'))
      // A replay returns captured Tensor wrappers, so overlapping calls must not
      // race capture state or overwrite one another's output buffers.
      if (this._activeAsync) return Promise.reject(new Error('jit already has an active call'))
      this._activeAsync++
      return runtime._withAsync(() => this._callAsyncBody(...args)).finally(() => this._endAsync())
    }

    _invokeAsyncCallback(args) {
      const previous = runtime._jitCallbackActive
      runtime._jitCallbackActive = true
      try { return this.fxn(...args) }
      finally { runtime._jitCallbackActive = previous }
    }

    async _callAsyncBody(...args) {
      if (!ffi.poly_jit_new) throw new Error('polygrad core does not expose poly_jit')
      const callStart = nowMs()
      let replayed = false

      const inputs = inputTensors(args, Tensor)
      if (inputs.length === 0) throw new Error('jit requires at least one Tensor input')
      if (this.cnt > 0 && inputs.some(t => t._ctx !== ctx)) throw new Error('jit inputs must share runtime context')
      for (const t of inputs) {
        if (!ffi.poly_tensor_uop_physical(t._tensor) ||
            !new UOp(ctx, ffi, t._currentUopRaw(), false).isRealized) await t._realizeAsyncUnleased()
      }
      checkDuplicateBuffers(inputs)

      let ret
      if (this.cnt === 0) {
        ret = this._invokeAsyncCallback(args)
        if (ret && typeof ret.then === 'function') ret = await ret
        await realizeReturnAsync(ret, Tensor)
      } else if (this.cnt === 1) {
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
        }
        // Previously admitted operations could otherwise enter C after capture
        // starts. This call owns one lease; require the rest of the context idle.
        if (runtime._pendingAsync !== 1) throw new Error('JIT capture requires an idle Runtime; await pending operations first')
        const sig = inputSignature(inputs)
        this._jit = ffi.poly_jit_new(ctx)
        if (!this._jit) throw new Error('poly_jit_new failed')
        if (ffi.poly_jit_set_prune(this._jit, this.prune) !== 0) {
          this._clear()
          throw new Error('poly_jit_set_prune failed')
        }
        if (ffi.poly_jit_begin_capture(this._jit, tensorHandles(inputs)) !== 0) {
          this._clear()
          throw new Error('poly_jit_begin_capture failed')
        }
        runtime._jitCapture = this
        this._capturePending = []
        try {
          // Only the callback's initial stack may admit execution. Promise
          // continuations have no portable browser-local ownership identity.
          this._callbackActive = true
          try { ret = this._invokeAsyncCallback(args) } finally { this._callbackActive = false }
          if (ret && typeof ret.then === 'function') ret = await ret
          if (this._capturePending.length) await Promise.all(this._capturePending)
          if (runtime._usesAsyncHostBridge()) {
            await realizeReturnAsync(ret, Tensor)
            const liveHandles = tensorHandles(Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx))
            if (await ffi.poly_jit_end_capture_async(this._jit, liveHandles) !== 0) throw new Error("didn't jit anything")
          } else {
            // No unconditional await: synchronous authors close CPU capture
            // before another Promise continuation can observe it.
            this._callbackActive = true
            try { realizeReturn(ret, Tensor) } finally { this._callbackActive = false }
            const liveHandles = tensorHandles(Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx))
            if (ffi.poly_jit_end_capture(this._jit, liveHandles) !== 0) throw new Error("didn't jit anything")
          }
        } catch (err) {
          // Drain initial-stack realizes even when the author throws without
          // awaiting them. They must finish recording before capture is freed.
          if (this._capturePending.length) await Promise.allSettled(this._capturePending)
          if (this._jit && ffi.poly_jit_cancel_capture) ffi.poly_jit_cancel_capture(this._jit)
          if (this._jit) ffi.poly_jit_free(this._jit)
          this._jit = 0 // Preserve cnt=1 so the next call retries capture.
          throw err
        } finally {
          this._capturePending = []
          runtime._jitCapture = null
        }
        this.ret = ret
        this.signature = sig
        this.inputShapes = JSON.stringify(JSON.parse(sig).map(t => t.shape))
        this.inputCount = inputs.length
        this.captured = true
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        this._checkInputShapes(inputs)
        const run = ffi.poly_jit_run_async || ffi.poly_jit_run
        if (await run(this._jit, tensorHandles(inputs)) !== 0) {
          this._throwReplayError(inputs)
        }
        ret = this.ret
        replayed = true
      }

      this.cnt++
      this.callCount++
      if (replayed) this.replayCount++
      this.lastCallMs = nowMs() - callStart
      return ret
    }
  }

  function jit(fxn, opts) {
    if (fxn == null) return (f) => jit(f, opts)
    if (typeof fxn === 'object' && typeof fxn !== 'function') return (f) => jit(f, fxn)
    const state = new Jit(fxn, opts)
    const wrapped = (...args) => state.call(...args)
    wrapped.async = (...args) => state.callAsync(...args)
    wrapped.callAsync = wrapped.async
    wrapped.dispose = () => state.dispose()
    wrapped.reset = () => state.reset()
    Object.defineProperty(wrapped, 'scheduleCount', {
      get() { return state.scheduleCount }
    })
    Object.defineProperty(wrapped, 'schedule_count', {
      get() { return state.schedule_count }
    })
    wrapped.stats = () => state.stats()
    return wrapped
  }

  function compile(fxn, sampleInputs, opts) {
    if (typeof fxn !== 'function') throw new TypeError('compile requires a function')
    if (!Array.isArray(sampleInputs)) throw new TypeError('compile requires sample input array')
    if (runtime._usesAsyncHostBridge()) throw new PolyAsyncRequired('compile()', 'compileAsync()')

    const wrapped = jit(fxn, opts)
    const t0 = nowMs()
    try {
      wrapped(...sampleInputs)
      wrapped(...sampleInputs)
    } catch (error) {
      wrapped.dispose()
      throw error
    }
    const compileMs = nowMs() - t0
    if (wrapped.scheduleCount <= 0) {
      wrapped.dispose()
      throw new Error("didn't jit anything")
    }

    let disposed = false
    let runCount = 0
    let lastRunMs = 0

    const compiled = {
      run(inputs) {
        if (disposed) throw new Error('compiled callable has been disposed')
        if (!Array.isArray(inputs)) throw new TypeError('compiled.run requires input array')
        const rt0 = nowMs()
        const ret = wrapped(...inputs)
        lastRunMs = nowMs() - rt0
        runCount++
        return ret
      },
      call(...inputs) {
        return this.run(inputs)
      },
      dispose() {
        disposed = true
        return wrapped.dispose()
      },
      stats() {
        return {
          captured: !disposed,
          captureRuns: 2,
          compileMs,
          lastRunMs,
          runCount,
          callCount: runCount,
          scheduleCount: wrapped.scheduleCount,
          schedule_count: wrapped.schedule_count,
          inputCount: sampleInputs.length
        }
      },
      get scheduleCount() { return wrapped.scheduleCount },
      get schedule_count() { return wrapped.schedule_count },
      get runCount() { return runCount },
      get lastRunMs() { return lastRunMs },
      get compileMs() { return compileMs }
    }
    return compiled
  }

  async function compileAsync(fxn, sampleInputs, opts) {
    if (typeof fxn !== 'function') throw new TypeError('compileAsync requires a function')
    if (!Array.isArray(sampleInputs)) throw new TypeError('compileAsync requires sample input array')

    const wrapped = jit(fxn, opts)
    const t0 = nowMs()
    try {
      await wrapped.async(...sampleInputs)
      await wrapped.async(...sampleInputs)
    } catch (error) {
      // A closing Runtime already owns final cleanup; retain the original
      // authoring failure instead of trying to admit another async operation.
      if (!runtime._closing) await wrapped.dispose()
      throw error
    }
    const compileMs = nowMs() - t0
    if (wrapped.scheduleCount <= 0) {
      await wrapped.dispose()
      throw new Error("didn't jit anything")
    }

    let disposed = false
    let runCount = 0
    let lastRunMs = 0

    const compiled = {
      async run(inputs) {
        if (disposed) throw new Error('compiled callable has been disposed')
        if (!Array.isArray(inputs)) throw new TypeError('compiled.run requires input array')
        const rt0 = nowMs()
        const ret = await wrapped.async(...inputs)
        lastRunMs = nowMs() - rt0
        runCount++
        return ret
      },
      async call(...inputs) {
        return this.run(inputs)
      },
      dispose() {
        disposed = true
        return wrapped.dispose()
      },
      stats() {
        return {
          captured: !disposed,
          captureRuns: 2,
          compileMs,
          lastRunMs,
          runCount,
          callCount: runCount,
          scheduleCount: wrapped.scheduleCount,
          schedule_count: wrapped.schedule_count,
          inputCount: sampleInputs.length
        }
      },
      get scheduleCount() { return wrapped.scheduleCount },
      get schedule_count() { return wrapped.schedule_count },
      get runCount() { return runCount },
      get lastRunMs() { return lastRunMs },
      get compileMs() { return compileMs }
    }
    return compiled
  }

  function disposeAll(force = false) {
    for (const state of Array.from(live)) state.dispose(force)
  }

  function stats() {
    return { liveCount: live.size }
  }

  jit.disposeAll = disposeAll
  jit.compile = compile
  jit.compileAsync = compileAsync
  jit.async = (fxn, opts) => {
    const wrapped = jit(fxn, opts)
    const f = (...args) => wrapped.async(...args)
    f.dispose = wrapped.dispose
    f.reset = wrapped.reset
    f.stats = wrapped.stats
    Object.defineProperty(f, 'scheduleCount', {
      get() { return wrapped.scheduleCount }
    })
    Object.defineProperty(f, 'schedule_count', {
      get() { return wrapped.schedule_count }
    })
    return f
  }
  jit.stats = stats
  return jit
}

module.exports = { createBoundJit, assertJitBufferAccess, assertJitExecution }
