'use strict'
const { diagnosticError } = require('../errors')


function dedup(items) {
  const out = []
  const seen = new Set()
  for (const item of items) {
    if (seen.has(item)) continue
    seen.add(item)
    out.push(item)
  }
  return out
}

function normalizeParams(params) {
  if (!params) return []
  if (Array.isArray(params)) return params
  return Array.from(params)
}

function parseOptions(lrOrOpts, defaults) {
  if (lrOrOpts != null && typeof lrOrOpts === 'object' && !lrOrOpts._tensor) return { ...defaults, ...lrOrOpts }
  return { ...defaults, lr: lrOrOpts == null ? defaults.lr : lrOrOpts }
}

function createBoundOptim(runtime) {
  const Tensor = runtime.Tensor
  const ffi = runtime._core.ffi

  // A step owns a context-wide rollback scope. Queue the entire operation on
  // WebGPU, including graph publication, separately from the Asyncify queue
  // used by individual transfers. Never wait for our own queue from inside it.
  let tail = null
  async function submit(optimizers) {
    if (!runtime._usesAsyncHostBridge()) return runtime._withAsync(() => runStep(optimizers, 'sync'))
    const prepared = optimizers.map(opt => opt._prepareStep())
    const owners = prepared.flatMap(p => p.owners)
    return Tensor._withOptimizerStep(owners, () => {
      const start = () => runStep(optimizers, 'async', prepared)
      const task = tail ? tail.then(start) : Promise.resolve(start())
      const end = () => { if (tail === fence) tail = null }
      const fence = task.then(end, end)
      tail = fence
      return task
    })
  }

  function runStep(optimizers, mode, prepared = optimizers.map(opt => opt._prepareStep())) {
    const ctx = runtime._core.ctx
    if (ffi.poly_optim_begin_step(ctx) !== 0) throw new Error('cannot begin optimizer step')
    let success = false, pending = false
    try {
      const scheduled = optimizers.flatMap((opt, i) => opt._buildStep(prepared[i]))
      if (mode === 'async' && scheduled.length) {
        const handles = prepared.flatMap(p => p.outputs)
        const done = Tensor._realizeHandlesAsync(ctx, handles).then(() => { success = true })
          .finally(() => ffi.poly_optim_end_step(ctx, success))
        pending = true
        return done
      }
      if (mode === 'sync' && scheduled.length) scheduled[0].realize(...scheduled.slice(1))
      success = true
      if (mode === 'schedule') return scheduled
    } finally {
      if (!pending) ffi.poly_optim_end_step(ctx, success)
    }
  }

  class Optimizer {
    constructor(params, lr = 0.001, opts = {}) {
      const lrTensor = lr instanceof Tensor ? lr : null
      this._disposed = false
      if (!lrTensor && Number(lr) < 0) throw new Error(`Invalid learning rate: ${lr}`)
      if (lr?._rt) Tensor._ownedHandle(lr)
      const allParams = normalizeParams(params)
      for (const p of allParams) if (p) Tensor._ownedHandle(p)
      this.params = dedup(allParams.filter(p => p && p.isParam))
      if (!this.params.length) throw new Error('optimizer must have at least one param')
      this.buffers = dedup(allParams.filter(p => p && !p.isParam))
      this.fused = Boolean(opts.fused)
      this.device = opts.device || this.params[0].device
      this._ctx = this.params[0]._ctx
      this._rt = this.params[0]._rt
      // Same supplied-storage contract as Python: never detach or copy a
      // caller-owned LR Tensor; the scheduled graph must see later writes.
      this.lr = lrTensor || new Tensor([Number(lr)], {
        dtype: runtime.defaultFloat === 'float64' ? 'float64' : 'float32',
        device: this.device, _ctx: this._ctx
      })
      // lr is replaceable; ownership stays with the Tensor we allocated.
      this._ownedLR = lrTensor ? null : this.lr
      this._validateLearningRate()
      const handles = this.params.map(p => Tensor._ownedHandle(p))
      if (ffi.poly_tensor_prepare_parameters(this._ctx, handles)) {
        throw new Error('cannot prepare optimizer parameters')
      }
    }

    _newOptimParam() {
      const shapes = this.fused ? [[this.params.reduce((n, p) => n + p.numel(), 0)]] : this.params.map(p => p.shape)
      return shapes.map(shape => Tensor.zeros(shape, {
        dtype: 'float32', device: this.device, _ctx: this._ctx
      }).is_param_(false))
    }

    zeroGrad() {
      for (const p of this.params) p.grad = null
    }

    zero_grad() { this.zeroGrad() }

    _config() {
      throw new Error('optimizer subclass must implement _config()')
    }

    _stateArgs() {
      return { m: null, v: null, bc1: null, bc2: null }
    }

    _scheduledEffects() {
      return [...this.params]
    }

    _validateLearningRate() {
      if (!(this.lr instanceof Tensor) || this.lr._ctx !== this._ctx) {
        throw new Error('learning rate Tensor must share the optimizer context')
      }
      const lrShape = this.lr.shape
      if (this.lr.device !== String(this.device).toUpperCase() ||
          !((lrShape.length === 0) || (lrShape.length === 1 && lrShape[0] === 1))) {
        throw new Error('learning rate Tensor must be scalar or shape [1] on the optimizer device')
      }
      if (this.lr.dtype !== 'float32' && this.lr.dtype !== 'float64') {
        throw new Error('learning rate Tensor must have at least float32 precision')
      }
    }

    _prepareStep() {
      if (this._disposed) throw new Error('optimizer has been disposed')
      // nn.optim.Optimizer.schedule_step uses the same training context as
      // dropout and BatchNorm; reject before publishing assignment effects.
      if (!Tensor.training) {
        throw new Error('TRAINING must be enabled to use the optimizer. Use Context({ TRAINING: 1 }, fn) or ContextAsync.')
      }
      const grads = []
      for (const p of this.params) {
        if (!p._grad) throw new Error('optimizer parameter has no gradient')
        grads.push(p._grad)
      }
      this._validateLearningRate()
      const state = this._stateArgs()
      // Disposal closes a wrapper immediately, even when its native lease is
      // still held. Snapshot handles and options at submission, including LR.
      const owners = [this.lr, ...this.params, ...grads, ...this.buffers, ...(state.m || []),
        ...(state.v || []), state.bc1, state.bc2].filter(t => t != null)
      for (const t of owners) Tensor._ownedHandle(t)
      const handles = list => list ? list.map(t => t._tensor) : null
      const scheduled = this._scheduledEffects()
      const args = [{...this._config(), fused: this.fused}, this.lr._tensor, handles(this.params),
        handles(grads), handles(state.m), handles(state.v), state.bc1?._tensor ?? null, state.bc2?._tensor ?? null]
      return {owners, scheduled, buffers: this.buffers, outputs: handles(scheduled.concat(this.buffers)), args}
    }

    _buildStep({scheduled, buffers, args}) {
      const result = ffi.poly_optim_build_step(this._ctx, ...args)
      if (!result) throw diagnosticError(ffi.poly_ctx_error_copy(this._ctx), 'optimizer step graph build failed')

      if (result.length !== scheduled.length) {
        throw new Error(
          `optimizer step graph returned ${result.length} tensors, expected ${scheduled.length}`
        )
      }
      return scheduled.concat(buffers)
    }

    scheduleStep() { return runStep([this], 'schedule') }
    schedule_step() { return this.scheduleStep() }
    step() { return runStep([this], 'sync') }
    stepAsync() { return submit([this]) }

    dispose() {
      if (this._disposed) return this._disposal
      this._disposed = true
      const state = this._stateArgs()
      // Parameters (including gradients), buffers and supplied LRs stay borrowed.
      const owned = [...(state.m || []), ...(state.v || []), state.bc1, state.bc2,
        this._ownedLR].filter(Boolean)
      return this._disposal = Promise.all(owned.map(t => t.dispose())).then(() => {})
    }
  }

  class OptimizerGroup {
    constructor(...optimizers) {
      this.optimizers = optimizers
      this._disposed = false
      this.params = optimizers.flatMap(o => o.params)
      this.buffers = optimizers.flatMap(o => o.buffers)
    }

    zeroGrad() {
      for (const opt of this.optimizers) opt.zeroGrad()
    }

    zero_grad() { this.zeroGrad() }

    _members() {
      if (this._disposed) throw new Error('optimizer group has been disposed')
      return this.optimizers.flatMap(opt => {
        if (opt instanceof OptimizerGroup) return opt._members()
        if (!(opt instanceof Optimizer)) throw new Error('optimizer belongs to another Runtime')
        return [opt]
      })
    }

    scheduleStep() { return runStep(this._members(), 'schedule') }
    schedule_step() { return this.scheduleStep() }
    step() { return runStep(this._members(), 'sync') }
    stepAsync() { return submit(this._members()) }

    dispose() {
      if (this._disposed) return this._disposal
      this._disposed = true
      const pending = dedup(this.optimizers).map(opt => {
        try { return opt.dispose() } catch (error) { return Promise.reject(error) }
      })
      // A failed child must not leave another child's cleanup running after
      // awaited group disposal returns control to the caller.
      return this._disposal = Promise.allSettled(pending).then(results => {
        const failed = results.find(result => result.status === 'rejected')
        if (failed) throw failed.reason
      })
    }
  }

  class SGD extends Optimizer {
    constructor(params, lrOrOpts = 0.001) {
      const opts = parseOptions(lrOrOpts, {
        lr: 0.001,
        momentum: 0,
        weightDecay: 0,
        nesterov: false,
        classic: false,
        fused: false,
        device: null
      })
      if (opts.momentum < 0) throw new Error(`Invalid momentum value: ${opts.momentum}`)
      super(params, opts.lr, opts)
      this.momentum = Number(opts.momentum || 0)
      this.weightDecay = Number(opts.weight_decay != null ? opts.weight_decay : (opts.weightDecay || 0))
      this.nesterov = Boolean(opts.nesterov)
      this.classic = Boolean(opts.classic)
      this.b = this.momentum
        ? this._newOptimParam()
        : []
      this.velocities = this.b
    }

    _config() {
      return {
        kind: runtime.OPTIM_SGD,
        beta1: 0,
        beta2: 0,
        eps: 0,
        weightDecay: this.weightDecay,
        momentum: this.momentum,
        nesterov: this.nesterov,
        classic: this.classic
      }
    }

    _stateArgs() {
      return { m: this.momentum ? this.b : null, v: null, bc1: null, bc2: null }
    }

    _scheduledEffects() {
      if (!this.momentum) return [...this.params]
      return [...this.b, ...this.params]
    }
  }

  class RMSprop extends Optimizer {
    constructor(params, lrOrOpts = .01) {
      const defaults = {lr: .01, alpha: .99, eps: 1e-8, momentum: 0, weightDecay: 0, device: null}
      const opts = parseOptions(lrOrOpts, defaults)
      for (const key of Object.keys(opts)) if (!(key in defaults)) throw new Error('unknown RMSprop option: '+key)
      for (const key of ['alpha', 'eps', 'momentum', 'weightDecay'])
        if (!Number.isFinite(opts[key]) || opts[key] < 0) throw new Error(key+' must be finite and nonnegative')
      if (opts.alpha > 1) throw new Error('alpha must not exceed one')
      if (!(opts.lr instanceof Tensor) && (!Number.isFinite(opts.lr) || opts.lr < 0))
        throw new Error('learning rate must be finite and nonnegative')
      super(params, opts.lr, opts)
      Object.assign(this, {alpha: opts.alpha, eps: opts.eps, momentum: opts.momentum, weightDecay: opts.weightDecay})
      const zeros = p => Tensor.zeros(p.shape, {
        dtype: p.dtype === 'float64' ? 'float64' : 'float32', device: this.device, _ctx: this._ctx
      }).is_param_(false)
      this.squareAvg = this.params.map(zeros)
      this.momentumBuffer = this.momentum ? this.params.map(zeros) : []
    }
    _config() {
      return {kind: 6, beta1: 0, beta2: this.alpha, eps: this.eps,
        weightDecay: this.weightDecay, momentum: this.momentum, nesterov: false, classic: false}
    }
    _stateArgs() {
      return {m: this.momentum ? this.momentumBuffer : null, v: this.squareAvg, bc1: null, bc2: null}
    }
    _scheduledEffects() { return [...this.momentumBuffer, ...this.squareAvg, ...this.params] }
  }

  class Adam extends Optimizer {
    constructor(params, lrOrOpts = 0.001) {
      const opts = parseOptions(lrOrOpts, {
        lr: 0.001,
        betas: null,
        b1: 0.9,
        b2: 0.999,
        eps: 1e-8,
        weightDecay: 0,
        fused: false,
        device: null
      })
      const weightDecay = opts.weight_decay != null ? opts.weight_decay : opts.weightDecay
      if (weightDecay) throw new Error('Adam weightDecay is not tinygrad-compatible; use AdamW')
      if (opts.betas) {
        opts.b1 = opts.betas[0]
        opts.b2 = opts.betas[1]
      }
      super(params, opts.lr, opts)
      this.b1 = Number(opts.b1)
      this.b2 = Number(opts.b2)
      this.eps = Number(opts.eps)
      this.weightDecay = 0
      this.m = this._newOptimParam()
      this.v = this._newOptimParam()
      this.b1_t = Tensor.ones(
        1, { dtype: 'float32', device: this.device, _ctx: this._ctx }
      ).is_param_(false)
      this.b2_t = Tensor.ones(
        1, { dtype: 'float32', device: this.device, _ctx: this._ctx }
      ).is_param_(false)
      this._bc1 = this.b1_t
      this._bc2 = this.b2_t
    }

    _kind() { return runtime.OPTIM_ADAM }

    _config() {
      return {
        kind: this._kind(),
        beta1: this.b1,
        beta2: this.b2,
        eps: this.eps,
        weightDecay: this.weightDecay,
        momentum: 0,
        nesterov: false,
        classic: false
      }
    }

    _stateArgs() {
      return { m: this.m, v: this.v, bc1: this.b1_t, bc2: this.b2_t }
    }

    _scheduledEffects() {
      return [this.b1_t, this.b2_t, ...this.m, ...this.v, ...this.params]
    }
  }

  class AdamW extends Adam {
    constructor(params, lrOrOpts = 0.001) {
      const opts = parseOptions(lrOrOpts, {
        lr: 0.001,
        betas: null,
        b1: 0.9,
        b2: 0.999,
        eps: 1e-8,
        weightDecay: 0.01,
        fused: false,
        device: null
      })
      if (opts.weight_decay != null) opts.weightDecay = opts.weight_decay
      if (opts.weightDecay < 0) throw new Error(`Invalid weightDecay value: ${opts.weightDecay}`)
      super(params, { ...opts, weightDecay: 0, weight_decay: 0 })
      this.weightDecay = Number(opts.weightDecay)
    }

    _kind() { return runtime.OPTIM_ADAMW }
  }

  class LARS extends SGD {
    constructor(params, lrOrOpts = .001) {
      const opts = parseOptions(lrOrOpts, {lr: .001, momentum: .9, weightDecay: 1e-4,
        nsSteps: 0, nsCoefficients: null, nesterov: false, classic: true, preWd: true, tcoef: .001})
      super(params, opts)
      this.nsSteps = opts.ns_steps == null ? opts.nsSteps : opts.ns_steps
      this.nsCoefficients = Array.from(opts.ns_coefficients || opts.nsCoefficients || [])
      this.preWd = opts.pre_wd == null ? opts.preWd : opts.pre_wd
      this.tcoef = opts.tcoef
    }
    _config() {
      return {...super._config(), kind: 4, nsSteps: this.nsSteps, nsCoefficients: this.nsCoefficients,
        preWd: this.preWd, tcoef: this.tcoef}
    }
  }

  function Muon(params, lrOrOpts = .001) {
    const opts = parseOptions(lrOrOpts, {lr: .001, momentum: .95, weightDecay: .1, nsSteps: 5,
      nsCoefficients: [3.4445, -4.775, 2.0315], nesterov: true})
    if (opts.fused) throw new Error('FUSE_OPTIM not allowed for Muon optimizer')
    return new LARS(params, {...opts, classic: false, preWd: false, pre_wd: false, tcoef: 0})
  }

  class LAMB extends AdamW {
    constructor(params, lrOrOpts = .001) {
      const opts = parseOptions(lrOrOpts, {lr: .001, eps: 1e-6, weightDecay: 0, adam: false})
      super(params, opts)
      this.adam = Boolean(opts.adam)
    }
    _kind() { return this.adam ? runtime.OPTIM_ADAMW : 5 }
  }

  return { Optimizer, OptimizerGroup, SGD, Adam, AdamW, LARS, LAMB, Muon, RMSprop }
}

module.exports = { createBoundOptim }
