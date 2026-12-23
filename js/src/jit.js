'use strict'

const { PolyAsyncRequired, diagnosticError } = require('./errors')

// The sync and async browser bundles can coexist in one realm. Share only
// the synchronous author stack; suspended captures still belong to a Runtime.
const authorKey = Symbol.for('polygrad.jit.captureAuthor')
function callCaptureAuthor(author) {
  const previous = globalThis[authorKey]
  globalThis[authorKey] = true
  try { return author() }
  finally {
    if (previous === undefined) delete globalThis[authorKey]
    else globalThis[authorKey] = previous
  }
}

function assertJitExecution(runtime) {
  if (runtime._jitCapture && !runtime._jitCapture._callbackActive) {
    throw new Error('execution during JIT capture must start before the callback\'s first await; ' +
      'realize before the first await, or build lazily and return the Tensors. ' +
      'Wait for the JIT call before starting unrelated work on this Runtime.')
  }
}

// Tinygrad Tensor._buffer rejects reads whose values would be baked into capture.
function assertJitBufferAccess(runtime) {
  if (runtime._jitCapture || globalThis[authorKey]) {
    throw new Error('cannot access tensor data during JIT capture, the value will be baked in')
  }
}

function inputLayout(args, Tensor) {
  const inputs = [], active = new Set()
  function visit(value) {
    if (value instanceof Tensor) {
      inputs.push(value)
      return 'tensor'
    }
    if (value == null || typeof value !== 'object') {
      if (typeof value === 'function' || typeof value === 'symbol') throw new Error('unsupported static jit argument')
      return [typeof value, Object.is(value, -0) ? '-0' : String(value)]
    }
    if (value._rt && value._tensor) throw new Error('jit input belongs to another Runtime')
    if (active.has(value)) throw new Error('cyclic jit argument')
    active.add(value)
    const result = Array.isArray(value)
      ? ['array', value.map(visit)]
      : ['object', Object.keys(value).sort().map(key => [key, visit(value[key])])]
    active.delete(value)
    return result
  }
  const layout = args.every(t => t instanceof Tensor) ? null : JSON.stringify(args.map(visit))
  return {inputs: layout == null ? args : inputs, layout}
}

function sameHandle(ffi, a, b) {
  // The key adapter reads the opaque address. N-API may wrap one address
  // in different External objects on each return from a native method.
  return a._tensor && ffi.poly_uop_key(a._tensor) === ffi.poly_uop_key(b._tensor)
}

function outputAliases(ffi, jit, inputs, outputs) {
  const base = t => ffi.poly_uop_key(ffi.poly_tensor_jit_view_base(t._tensor))
  const slots = new Map(inputs.map((t, i) => [base(t), i]))
  const aliases = new Map()
  for (const t of outputs) {
    const slot = slots.get(base(t))
    if (slot === undefined) {
      if (ffi.poly_jit_register_output(jit, t._tensor, -1) < 0) throw new Error('cannot register jit result')
      continue
    }
    if (aliases.has(t)) continue
    const source = inputs[slot]
    const owner = t !== source && sameHandle(ffi, t, source)
    const view = t === source || owner ? null : ffi.poly_jit_register_output(jit, t._tensor, slot)
    if (view !== null && view <= 0) throw new Error('cannot register jit input view')
    aliases.set(t, {slot, owner, view})
  }
  return aliases
}

function replayReturn(value, aliases, inputs, Tensor, jit) {
  const current = new Map()
  for (const [t, {slot, owner, view}] of aliases) {
    const source = inputs[slot]
    const ffi = source._rt._core.ffi
    // An extension transfers a separate reference even on repeated inputs.
    if (owner) current.set(t, source._makeResultFromCore(ffi.poly_tensor_retain(source._tensor)))
    else if (view) current.set(t, source._makeResultFromCore(ffi.poly_jit_take_output(jit, view)))
    else current.set(t, source)
  }
  function visit(v) {
    if (v instanceof Tensor) return current.get(v) || v
    if (v == null) return v
    if (Array.isArray(v)) return v.map(visit)
    return Object.fromEntries(Object.entries(v).map(([k, t]) => [k, visit(t)]))
  }
  return visit(value)
}

function retTensors(value, Tensor, out) {
  if (value == null) return
  if (value instanceof Tensor) {
    out.push(value)
    return
  }
  if (value._rt && value._tensor) throw new Error('jit output belongs to another Runtime')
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

function checkInputStatus(status) {
  if (status === -2) throw new Error('duplicate inputs to jit')
  if (status === -3) throw new Error('args mismatch in jit')
  if (status !== 0) throw new Error('jit input preparation or replay failed')
}

function tensorHandles(inputs) {
  return inputs.map(t => { t._requireLive(); return t._tensor })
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
      this._warmup = new Map()
      this._gradBindings = []
      this.ret = null
      this.aliases = null
      this.layout = null
      this.signature = null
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
      this._warmup = new Map()
      this._gradBindings = []
      this.ret = null
      this.aliases = null
      this.layout = null
      this.signature = null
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

    _invokeWarmup(args, asyncMode) {
      const previous = runtime._jitWarmup
      runtime._jitWarmup = this._warmup
      try { return asyncMode ? this._invokeAsyncCallback(args) : this.fxn(...args) }
      finally { runtime._jitWarmup = previous }
    }

    // Finish surviving warmup writes once, before recording the replay program.
    _liveWrites() {
      this._gradBindings = []
      return Array.from(this._warmup.values(), ref => ref.deref()).filter(t => t && t._tensor && !t._disposed)
    }

    _isolateWrites(state) {
      return state.filter(t => {
        const status = ffi.poly_tensor_prepare_host_write(ctx, t._tensor)
        if (status < 0) throw new Error('could not isolate jit state')
        return status > 0
      })
    }

    _bindAccumulator(leaf) {
      this._gradBindings.push({owner: new WeakRef(leaf), ref: new WeakRef(leaf._grad)})
    }

    _finishBindings(inputs) {
      for (const binding of this._gradBindings) binding.slot = inputs.indexOf(binding.ref.deref())
      this._warmup.clear()
    }

    _checkBindings(inputs) {
      for (const {owner, ref, slot} of this._gradBindings) {
        const leaf = owner.deref(), expected = slot < 0 ? ref.deref() : inputs[slot]
        if (leaf && (!expected || !expected._tensor || leaf._grad !== expected))
          throw new Error('captured gradient changed since capture; reset the jit')
      }
    }

    _throwReplayError(inputs, status) {
      if (status === -2) checkInputStatus(status)
      // Device strings and the full signature are only needed for diagnostics.
      const sig = inputSignature(inputs)
      if (status === -3 || sig !== this.signature) {
        throw new Error(`args mismatch in jit: expected ${this.signature}, got ${sig}`)
      }
      throw diagnosticError(runtime._core.ffi.poly_ctx_error_copy(runtime._core.ctx), 'poly_jit_run failed')
    }

    call(...args) {
      assertJitExecution(runtime)
      if (this.disposed) throw new Error('jit has been disposed')
      if (runtime._closing) throw new Error('polygrad runtime is closing')
      if (this._resetting) throw new Error('jit is resetting')
      if (this._activeAsync) throw new Error('jit already has an active call')
      if (!ffi.poly_jit_new) throw new Error('polygrad core does not expose poly_jit')
      const training = !!Tensor.training
      const callStart = nowMs()
      let replayed = false

      if (this.captured && this._training !== training)
        throw new Error('jit training mode changed since capture; reset or use separate JITs')
      const {inputs, layout} = inputLayout(args, Tensor)
      if (this.captured && this.layout !== layout) throw new Error('args mismatch in jit: input structure changed')
      if (inputs.some(t => t._rt !== runtime || t._ctx !== ctx)) throw new Error('jit inputs must share runtime context')
      const handles = tensorHandles(inputs)
      if (this.cnt < 2) {
        const status = ffi.poly_jit_prepare_inputs(ctx, handles, false)
        if (status === 1) {
          const prepared = ffi.poly_jit_prepare_inputs(ctx, handles, true)
          if (prepared === -1) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'jit input preparation failed')
          checkInputStatus(prepared)
        } else checkInputStatus(status)
      }

      let ret
      if (this.cnt === 0) {
        ret = resolveUserReturn(this._invokeWarmup(args, false))
        realizeReturn(ret, Tensor)
      } else if (this.cnt === 1) {
        // Match tinygrad/engine/jit.py:278-284: reject nested capture before
        // allocating or replacing this wrapper's private C JIT.
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
        }
        const state = this._liveWrites()
        if (state.length) {
          state[0].realize(...state.slice(1))
          const split = this._isolateWrites(state)
          if (split.length) split[0].realize(...split.slice(1))
        }
        const sig = inputSignature(inputs)
        this._jit = ffi.poly_jit_new(ctx)
        if (!this._jit) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_new failed')
        if (ffi.poly_jit_set_strict_shapes(this._jit, true) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_set_strict_shapes failed')
          this._clear()
          throw error
        }
        if (ffi.poly_jit_set_prune(this._jit, this.prune) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_set_prune failed')
          this._clear()
          throw error
        }
        if (ffi.poly_jit_begin_capture(this._jit, tensorHandles(inputs)) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_begin_capture failed')
          this._clear()
          throw error
        }
        let outputs
        runtime._jitCapture = this
        this._callbackActive = true
        try {
          ret = resolveUserReturn(callCaptureAuthor(() => this.fxn(...args)))
          outputs = realizeReturn(ret, Tensor)
          this.aliases = outputAliases(ffi, this._jit, inputs, outputs)
          const liveHandles = tensorHandles(Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx))
          if (ffi.poly_jit_end_capture(this._jit, liveHandles) !== 0) {
            throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT capture failed')
          }
        } catch (err) {
          if (this._jit && ffi.poly_jit_cancel_capture) ffi.poly_jit_cancel_capture(this._jit)
          if (this._jit) ffi.poly_jit_free(this._jit)
          this._jit = 0 // Preserve cnt=1 so the next call retries capture.
          throw err
        } finally {
          this._callbackActive = false
          runtime._jitCapture = null
        }
        Tensor._retainCaptured(outputs)
        this.layout = layout
        this.ret = ret
        this.signature = sig
        this.inputCount = inputs.length
        this._finishBindings(inputs)
        this._training = training
        this.captured = true
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        this._checkBindings(inputs)
        const status = ffi.poly_jit_run(this._jit, handles)
        if (status !== 0) this._throwReplayError(inputs, status)
        ret = this.aliases.size ? replayReturn(this.ret, this.aliases, inputs, Tensor, this._jit) : this.ret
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
      const training = !!Tensor.training
      return runtime._withAsync(() => this._callAsyncBody(training, args)).finally(() => this._endAsync())
    }

    _invokeAsyncCallback(args) {
      const previous = runtime._jitCallbackActive
      runtime._jitCallbackActive = true
      try { return this.fxn(...args) }
      finally { runtime._jitCallbackActive = previous }
    }

    async _callAsyncBody(training, args) {
      if (training !== !!Tensor.training) throw new Error('jit training mode changed before execution')
      if (!ffi.poly_jit_new) throw new Error('polygrad core does not expose poly_jit')
      const callStart = nowMs()
      let replayed = false

      if (this.captured && this._training !== training)
        throw new Error('jit training mode changed since capture; reset or use separate JITs')
      const {inputs, layout} = inputLayout(args, Tensor)
      if (this.captured && this.layout !== layout) throw new Error('args mismatch in jit: input structure changed')
      if (inputs.some(t => t._rt !== runtime || t._ctx !== ctx)) throw new Error('jit inputs must share runtime context')
      const handles = tensorHandles(inputs)
      if (this.cnt < 2) {
        // Even on WebGPU, allocated inputs need no await before capture
        // admission. A false preparation only inspects C metadata and cannot
        // suspend; disposal/reset must not interleave on this path.
        let status = ffi.poly_jit_prepare_inputs(ctx, handles, false)
        if (status === 1) {
          status = runtime._usesAsyncHostBridge()
            ? await ffi.poly_jit_prepare_inputs_async(ctx, handles)
            : ffi.poly_jit_prepare_inputs(ctx, handles, true)
          if (status === -1) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'jit input preparation failed')
        }
        checkInputStatus(status)
      }

      if (training !== !!Tensor.training) throw new Error('jit training mode changed during preparation')
      let ret
      if (this.cnt === 0) {
        ret = this._invokeWarmup(args, true)
        if (ret && typeof ret.then === 'function') ret = await ret
        await realizeReturnAsync(ret, Tensor)
      } else if (this.cnt === 1) {
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
        }
        // Previously admitted operations could otherwise enter C after capture
        // starts. This call owns one lease; require the rest of the context idle.
        if (runtime._pendingAsync !== 1) throw new Error('JIT capture requires an idle Runtime; await pending operations first')
        const state = this._liveWrites()
        if (state.length) {
          await state[0]._realizeAsyncUnleased(...state.slice(1))
          const split = this._isolateWrites(state)
          if (split.length) await split[0]._realizeAsyncUnleased(...split.slice(1))
          if (runtime._pendingAsync !== 1 || training !== !!Tensor.training)
            throw new Error('jit state changed during preparation')
        }
        const sig = inputSignature(inputs)
        this._jit = ffi.poly_jit_new(ctx)
        if (!this._jit) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_new failed')
        if (ffi.poly_jit_set_strict_shapes(this._jit, true) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_set_strict_shapes failed')
          this._clear()
          throw error
        }
        if (ffi.poly_jit_set_prune(this._jit, this.prune) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_set_prune failed')
          this._clear()
          throw error
        }
        if (ffi.poly_jit_begin_capture(this._jit, tensorHandles(inputs)) !== 0) {
          const error = diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_begin_capture failed')
          this._clear()
          throw error
        }
        let outputs
        runtime._jitCapture = this
        this._capturePending = []
        try {
          // Only the callback's initial stack may admit execution. Promise
          // continuations have no portable browser-local ownership identity.
          this._callbackActive = true
          try { ret = callCaptureAuthor(() => this._invokeAsyncCallback(args)) } finally { this._callbackActive = false }
          if (ffi.poly_jit_finish_authoring(this._jit) !== 0) throw new Error('cannot close JIT capture authoring')
          if (ret && typeof ret.then === 'function') ret = await ret
          if (this._capturePending.length) await Promise.all(this._capturePending)
          if (runtime._usesAsyncHostBridge()) {
            outputs = await realizeReturnAsync(ret, Tensor)
            // WeakRef.deref() keeps wrappers through this job only. Keep the
            // owners of borrowed handles through every Asyncify suspension.
            this.aliases = outputAliases(ffi, this._jit, inputs, outputs)
            this._captureOwners = Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx)
            if (await ffi.poly_jit_end_capture_async(this._jit, tensorHandles(this._captureOwners)) !== 0)
              throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT capture failed')
          } else {
            // No unconditional await: synchronous authors close CPU capture
            // before another Promise continuation can observe it.
            this._callbackActive = true
            try { outputs = realizeReturn(ret, Tensor) } finally { this._callbackActive = false }
            this.aliases = outputAliases(ffi, this._jit, inputs, outputs)
            const liveHandles = tensorHandles(Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx))
            if (ffi.poly_jit_end_capture(this._jit, liveHandles) !== 0) {
              throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT capture failed')
            }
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
          this._captureOwners = null
          runtime._jitCapture = null
        }
        Tensor._retainCaptured(outputs)
        this.layout = layout
        this.ret = ret
        this.signature = sig
        this.inputCount = inputs.length
        this._finishBindings(inputs)
        this._training = training
        this.captured = true
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        this._checkBindings(inputs)
        const run = ffi.poly_jit_run_async || ffi.poly_jit_run
        const status = await run(this._jit, handles)
        if (status !== 0) this._throwReplayError(inputs, status)
        ret = this.aliases.size ? replayReturn(this.ret, this.aliases, inputs, Tensor, this._jit) : this.ret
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
