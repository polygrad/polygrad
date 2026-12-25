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

function inputLayout(args, Tensor, training) {
  const inputs = [], active = new Set()
  function visit(value) {
    if (value instanceof Tensor) {
      inputs.push(value)
      return 'tensor'
    }
    if (value == null || typeof value !== 'object')
      return [typeof value, Object.is(value, -0) ? '-0' : String(value)]
    if (value._rt && value._tensor) throw new Error('jit input belongs to another Runtime')
    if (active.has(value)) throw new Error('cyclic jit argument')
    active.add(value)
    const result = Array.isArray(value)
      ? ['array', value.map(visit)]
      : ['object', Object.keys(value).sort().map(key => [key, visit(value[key])])]
    active.delete(value)
    return result
  }
  return {inputs, layout: JSON.stringify([training, args.map(visit)])}
}

function sameHandle(ffi, a, b) {
  // The key adapter reads the opaque address. N-API may wrap one address
  // in different External objects on each return from a native method.
  return a._tensor && ffi.poly_uop_key(a._tensor) === ffi.poly_uop_key(b._tensor)
}

function outputAliases(ffi, inputs, outputs) {
  const base = t => ffi.poly_uop_key(ffi.poly_tensor_jit_view_base(t._tensor))
  const slots = new Map(inputs.map((t, i) => [base(t), i]))
  const aliases = new Map()
  for (const t of outputs) {
    const slot = slots.get(base(t))
    if (slot === undefined || aliases.has(t)) continue
    const source = inputs[slot]
    const owner = t !== source && sameHandle(ffi, t, source)
    // Keep an independent reference to the view until JIT reset. The caller
    // can release a returned alias as soon as the current step is complete.
    const view = t === source || owner ? null : ffi.poly_tensor_retain(t._tensor)
    aliases.set(t, {slot, owner, view})
  }
  return aliases
}

function replayReturn(value, aliases, inputs, Tensor) {
  const current = new Map()
  for (const [t, {slot, owner, view}] of aliases) {
    const source = inputs[slot]
    const ffi = source._rt._core.ffi
    // An extension transfers a separate reference even on repeated inputs.
    if (owner) current.set(t, source._makeResultFromCore(ffi.poly_tensor_retain(source._tensor)))
    else if (view) current.set(t, source._makeResultFromCore(ffi.poly_tensor_rebind_jit_view(source._ctx, view, source._tensor)))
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
  const handles = new Array(inputs.length)
  for (let i = 0; i < inputs.length; i++) {
    inputs[i]._requireLive()
    handles[i] = inputs[i]._tensor
  }
  return handles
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
      this._clear()
      this.disposed = false
      this._resetting = false
      this._activeAsync = 0
      this._idleWaiters = []
      this._disposePromise = null
      this._resetPromise = null
      this._callbackActive = false
      this._capturePending = []
      live.add(this)
    }

    _beginWarmup(ctx) {
      const jit = ffi.poly_jit_new(ctx)
      if (!jit) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'poly_jit_new failed')
      if (ffi.poly_jit_set_author(jit, true)) {
        ffi.poly_jit_free(jit)
        throw new Error('having TinyJit inside another TinyJit is not supported')
      }
      runtime._jitEffects = this
      return jit
    }

    _bindGradients(inputs) {
      if (this.captured) {
        this._grads.forEach((g, t) => {
          if (t._grad !== g || (g && !g._tensor)) throw new Error('captured gradient changed since capture')
        })
        this._gradOutputs.forEach(g => {
          if (g && !g._tensor) throw new Error('captured gradient was disposed')
        })
      } else {
        this._grads.clear()
        this._gradOutputs.clear()
      }
      if (!this.cnt) {
        this._gradInputs = new Map()
        return
      }
      // Check unused inputs once, before writes. Only requested gradients
      // need input slots in LINEAR and publication after the run.
      this._gradInputs.unused.forEach(ref => {
        const t = typeof ref === 'number' ? inputs[ref] : ref.deref()
        if (!t && typeof ref !== 'number') return
        if (!t) throw new Error('args mismatch in jit')
        if (t._grad) throw new Error('supply the input gradient before warmup')
        if (!this.captured) this._grads.set(t, null)
      })
      for (const {index, clear} of this._gradInputs.slots) {
        const t = inputs[index]
        if (!t) throw new Error('args mismatch in jit')
        const slot = clear || !t._grad ? t.zerosLike() : t._grad
        if (!clear && !this.captured && !t._grad) {
          t._grad = slot
          t._ownsGrad = true
        }
        inputs.push(slot)
      }
    }

    _recordGradient(t) {
      const status = ffi.poly_jit_record_effect(ctx, t._tensor, t._grad._tensor)
      if (status < 0) throw new Error('failed to record gradient')
      return status
    }

    _trainingStep(targets) {
      if (this.cnt) return
      for (const t of targets) if (this._gradInputs.get(t) == null) this._gradInputs.set(t, false)
      for (const t of this._grads.keys())
        if (!this._gradInputs.has(t)) this._gradInputs.set(t, null)
    }

    _recordWarmup() {
      // Execution belongs to the initial callback stack. A continuation can
      // still read a lazy gradient before we decide which slots to discard.
      for (const t of this._grads.keys()) {
        if (this._gradInputs.get(t) === null && !runtime.nn.Optimizer._owns(t)) this._grads.set(t, null)
        else if (t._tensor && t._grad) this._recordGradient(t)
      }
    }

    _finishWarmup(inputs) {
      // Only arguments rotate. Check closed tensors for late seeds without
      // extending their lifetime.
      const positions = new Map(inputs.map((t, i) => [t, i])), slots = [], unused = [], late = []
      let slot = inputs.length
      for (const [t, g] of this._grads) {
        if (!t._tensor) continue
        const clear = this._gradInputs.get(t)
        if (!g && clear === null) {
          t.grad = null
          unused.push(positions.get(t) ?? t._liveTensorRef)
          continue
        }
        if (!g && t._grad) late.push(t._grad)
        if (positions.has(t)) slots.push({ index: positions.get(t), clear, keep: !!t._grad, slot: slot++ })
      }
      runtime._jitEffects = null
      this._gradInputs = {slots, unused}
      this._grads.clear()
      return late
    }

    _publishGradients(inputs) {
      for (const {index, clear, keep, slot} of this._gradInputs.slots) {
        const t = inputs[index]
        const g = inputs[slot]
        if (!this.captured) {
          this._grads.delete(t)
          if (keep && clear && t._grad) g.assign(t._grad)
          else if (t._grad !== (keep ? g : null)) throw new Error('input gradient changed during capture')
        }
        if (!keep) {
          // A reset in the callback already dropped the capture slot. Its
          // wrapper can still belong to the caller.
          if ((this.captured || clear) && t._grad !== g) g.dispose()
          t.grad = null
        } else if (t._grad !== g) {
          t.grad = g
          t._ownsGrad = true
        }
      }
      if (this.captured) {
        this._gradOutputs.forEach((g, t) => { if (t._grad !== g) t.grad = g })
        return
      }
      // A gradient reset before its first read produces an output. Other
      // steps can replace that slot, so keep its final wrapper alive.
      for (const t of this._gradOutputs.keys()) {
        if (!this._grads.delete(t)) this._gradOutputs.delete(t)
        else {
          t._ownsGrad = false
          this._gradOutputs.set(t, t._grad)
        }
      }
      Tensor._retainCaptured([...this._gradOutputs.values()].filter(Boolean))
      for (const [t, g] of this._grads) {
        if (!g) this._grads.delete(t)
        else if (!t._grad) this._grads.set(t, null)
      }
    }

    _finishCapture(inputs, outputs, layout, sig, ret) {
      Tensor._retainCaptured(outputs)
      this.layout = layout
      this.aliases = outputAliases(ffi, inputs, outputs)
      this.ret = ret
      this.signature = sig
      this.inputCount = inputs.length
      this.captured = true
      // Inference needs no gradient bindings or per-replay checks.
      const {slots, unused} = this._gradInputs
      if (!slots.length && !unused.length && !this._grads.size && !this._gradOutputs.size)
        this._grads = this._gradInputs = this._gradOutputs = null
    }

    _clear() {
      if (this._jit && ffi.poly_jit_free) ffi.poly_jit_free(this._jit)
      if (this.aliases) {
        for (const {view} of this.aliases.values()) if (view) ffi.poly_tensor_release(view)
      }
      this._jit = 0
      this.cnt = 0
      this.captured = false
      this.ret = null
      this.aliases = null
      this.layout = null
      this.signature = null
      this.inputCount = 0
      this._grads = new Map()
      this._gradOutputs = new Map()
      this._gradInputs = null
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

    _inputs(args) {
      let inputs = args, layout = runtime._training
      for (let i = 0; i < args.length; i++) if (!(args[i] instanceof Tensor)) {
        ({inputs, layout} = inputLayout(args, Tensor, layout))
        break
      }
      if (this.captured && this.layout !== layout) throw new Error('args mismatch in jit: training mode, scalar or input structure changed')
      for (let i = 0; i < inputs.length; i++)
        if (inputs[i]._rt !== runtime || inputs[i]._ctx !== ctx) throw new Error('jit inputs must share runtime context')
      if (this._grads) this._bindGradients(inputs)
      return {inputs, layout, handles: tensorHandles(inputs)}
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
      const callStart = nowMs()
      let replayed = false

      const {inputs, layout, handles} = this._inputs(args)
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
        const jit = this._beginWarmup(ctx)
        try {
          ret = resolveUserReturn(this.fxn(...args))
          this._recordWarmup()
          this._finishWarmup(inputs)
          realizeReturn(ret, Tensor)
          if (ffi.poly_jit_end_capture(jit, []))
            throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT warmup failed')
        } finally {
          runtime._jitEffects = null
          ffi.poly_jit_free(jit)
        }
      } else if (this.cnt === 1) {
        // Match tinygrad/engine/jit.py:278-284: reject nested capture before
        // allocating or replacing this wrapper's private C JIT.
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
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
        runtime._jitEffects = runtime._jitCapture = this
        this._callbackActive = true
        try {
          ret = resolveUserReturn(callCaptureAuthor(() => this.fxn(...args)))
          this._publishGradients(inputs)
          outputs = realizeReturn(ret, Tensor)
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
          runtime._jitEffects = runtime._jitCapture = null
        }
        this._finishCapture(inputs, outputs, layout, sig, ret)
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        const status = ffi.poly_jit_run(this._jit, handles)
        if (status !== 0) this._throwReplayError(inputs, status)
        if (this._grads) this._publishGradients(inputs)
        ret = this.aliases.size ? replayReturn(this.ret, this.aliases, inputs, Tensor) : this.ret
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

    _invokeAsyncCallback(args, inputs, jit = this._jit) {
      const previous = runtime._jitCallbackActive
      runtime._jitCallbackActive = true
      try {
        const ret = this.fxn(...args)
        if (this.cnt) {
          this._publishGradients(inputs)
          runtime._jitEffects = null
        } else this._recordWarmup()
        return ret
      }
      finally {
        runtime._jitCallbackActive = previous
        ffi.poly_jit_set_author(jit, false)
      }
    }

    async _callAsyncBody(...args) {
      if (!ffi.poly_jit_new) throw new Error('polygrad core does not expose poly_jit')
      const callStart = nowMs()
      let replayed = false

      const {inputs, layout, handles} = this._inputs(args)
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

      let ret
      if (this.cnt === 0) {
        const jit = this._beginWarmup(ctx)
        try {
          ret = this._invokeAsyncCallback(args, inputs, jit)
          if (ret && typeof ret.then === 'function') ret = await ret
          const late = this._finishWarmup(inputs)
          await realizeReturnAsync([ret, ...late], Tensor)
          const status = runtime._usesAsyncHostBridge()
            ? await ffi.poly_jit_end_capture_async(jit, []) : ffi.poly_jit_end_capture(jit, [])
          if (status) throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT warmup failed')
        } finally {
          runtime._jitEffects = null
          ffi.poly_jit_free(jit)
        }
      } else if (this.cnt === 1) {
        if (runtime._jitCapture) {
          throw new Error('having TinyJit inside another TinyJit is not supported')
        }
        // Previously admitted operations could otherwise enter C after capture
        // starts. This call owns one lease; require the rest of the context idle.
        if (runtime._pendingAsync !== 1) throw new Error('JIT capture requires an idle Runtime; await pending operations first')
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
        runtime._jitEffects = runtime._jitCapture = this
        this._capturePending = []
        try {
          // Only the callback's initial stack may admit execution. Promise
          // continuations have no portable browser-local ownership identity.
          this._callbackActive = true
          try { ret = callCaptureAuthor(() => this._invokeAsyncCallback(args, inputs)) } finally { this._callbackActive = false }
          if (ret && typeof ret.then === 'function') ret = await ret
          if (this._capturePending.length) await Promise.all(this._capturePending)
          if (runtime._usesAsyncHostBridge()) {
            outputs = await realizeReturnAsync(ret, Tensor)
            // WeakRef.deref() keeps wrappers through this job only. Keep the
            // owners of borrowed handles through every Asyncify suspension.
            this._captureOwners = Tensor._liveTensorSnapshot().filter(t => t._ctx === ctx)
            if (await ffi.poly_jit_end_capture_async(this._jit, tensorHandles(this._captureOwners)) !== 0)
              throw diagnosticError(ffi.poly_ctx_error_copy(ctx), 'JIT capture failed')
          } else {
            // No unconditional await: synchronous authors close CPU capture
            // before another Promise continuation can observe it.
            this._callbackActive = true
            try { outputs = realizeReturn(ret, Tensor) } finally { this._callbackActive = false }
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
          runtime._jitEffects = runtime._jitCapture = null
        }
        this._finishCapture(inputs, outputs, layout, sig, ret)
      } else {
        if (!this.captured || !this._jit) throw new Error('jit has not captured')
        if (inputs.length !== this.inputCount) {
          throw new Error(`args mismatch in jit: expected ${this.inputCount} inputs, got ${inputs.length}`)
        }
        const run = ffi.poly_jit_run_async || ffi.poly_jit_run
        const status = await run(this._jit, handles)
        if (status !== 0) this._throwReplayError(inputs, status)
        if (this._grads) this._publishGradients(inputs)
        ret = this.aliases.size ? replayReturn(this.ret, this.aliases, inputs, Tensor) : this.ret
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

  // The core also invalidates captures when a fused initializer has no buffer.
  jit._invalidate = t => {
    for (const state of live) {
      if (!state.captured || !ffi.poly_jit_uses_tensor(state._jit, t._tensor)) continue
      if (state._activeAsync) throw new Error('await the pending JIT before replacing its state')
      state._clear()
    }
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
