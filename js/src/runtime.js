'use strict'

const { createContext } = require('./context')
const { createBoundModelClass } = require('./model')
const { createBoundJit, assertJitExecution } = require('./jit')
const { createBoundFunction } = require('./function')
const { createBoundModels } = require('./models')
const { createBoundModules } = require('./nn/modules')
const { createLinalg } = require('./linalg')
const { createBoundOptim } = require('./nn/optim')
const state = require('./nn/state')
const { createBoundTensorClass, normalizeLogicalPolicy } = require('./tensor')
const { createBoundTokenizerClass } = require('./tokenizer')
const { createBoundUopNamespace } = require('./uop/ops')
const { validateEnv } = require('./core/wasm_env')

function normalizeOptions(opts) {
  const options = opts ? { ...opts } : {}

  if (options.core == null) {
    options.core = 'auto'
  }
  if (options.device == null) {
    options.device = 'auto'
  }
  if (options.kernels != null && typeof options.kernels !== 'boolean') {
    throw new TypeError('kernels must be a boolean')
  }
  if (options.partition != null && !['base', 'cost'].includes(options.partition)) {
    throw new TypeError("partition must be 'base' or 'cost'")
  }
  if (options.webgpuSubmissionPolicy !== undefined) {
    if (!['batched-reuse', 'separate-fresh'].includes(options.webgpuSubmissionPolicy)) {
      throw new TypeError("webgpuSubmissionPolicy must be 'batched-reuse' or 'separate-fresh'")
    }
  }
  validateEnv(options.env)
  options.logical = normalizeLogicalPolicy(options.logical)

  return options
}

function checkWebGPUPolicy(options) {
  // Node resolves POLY_CORE/POLY_DEV/DEV after initial normalization. Check
  // compatibility here, using effective options, before allocating a core.
  if (options.webgpuSubmissionPolicy !== undefined &&
      (options.device !== 'webgpu' || options.core === 'native')) {
    throw new TypeError("webgpuSubmissionPolicy requires device='webgpu' with a Wasm core")
  }
}

class PolyRuntime {
  constructor(binding) {
    this._core = binding
    this._dtypeNames = Object.fromEntries(Object.entries(binding.dtypeIds).map(([name, id]) => [id, name]))
    const caps = binding && binding.caps
    this._lifetime = {
      alive: true,
      core: binding,
      asyncHost: Boolean(caps && caps.core === 'wasm' && caps.device === 'webgpu')
    }
    this._closing = false
    this._training = false
    this._contextDepth = 0
    this._asyncContext = false
    this._disposePromise = null
    this._activeAsync = 0
    this._jitCallbackActive = false
    this._pendingAsync = 0
    this._asyncDrain = []
    this.supportsModel = Boolean(binding.model)
    try {
      this.uop = createBoundUopNamespace(this)
      this.Tensor = createBoundTensorClass(this)
      this.linalg = createLinalg(this)
      this.jit = createBoundJit(this)
      this.function = createBoundFunction(this)
      this.compile = this.jit.compile
      this.jitAsync = this.jit.async
      this.compileAsync = this.jit.compileAsync
      this.Model = createBoundModelClass(this)
      this.models = createBoundModels(this)
      this.Tokenizer = createBoundTokenizerClass(this)
      this.ROLE_PARAM = this.Model.ROLE_PARAM
      this.ROLE_INPUT = this.Model.ROLE_INPUT
      this.ROLE_TARGET = this.Model.ROLE_TARGET
      this.ROLE_OUTPUT = this.Model.ROLE_OUTPUT
      this.ROLE_AUX = this.Model.ROLE_AUX
      this.OPTIM_NONE = this.Model.OPTIM_NONE
      this.OPTIM_SGD = this.Model.OPTIM_SGD
      this.OPTIM_ADAM = this.Model.OPTIM_ADAM
      this.OPTIM_ADAMW = this.Model.OPTIM_ADAMW
      const modules = createBoundModules(this)
      const optim = createBoundOptim(this)
      this.optim = optim
      this.nn = {
        ...modules,
        ...state,
        state,
        optim,
        Optimizer: optim.Optimizer,
        OptimizerGroup: optim.OptimizerGroup,
        SGD: optim.SGD,
        Adam: optim.Adam,
        AdamW: optim.AdamW
      }
    } catch (error) {
      // Namespace factories create no Tensor/Model handles. Only the UOp
      // namespace publishes a context lifetime before construction completes.
      this._lifetime.alive = false
      if (this.uop) this.uop._disposeAll()
      throw error
    }
  }

  get _context() {
    return this._trainingContext || (this._trainingContext = createContext(() => this))
  }

  get TRAINING() { return this._context.TRAINING }
  get Context() { return this._context.Context }
  get ContextAsync() { return this._context.ContextAsync }

  get core() { return this._core.caps.core }

  get device() { return this._core.caps.device }

  loadExtension(source) { return require('./extension').loadExtension(this, source) }

  // Compilation policy is shared by native contexts, or local to a Wasm module.
  // Set before compilation; changing it does not rewrite existing JIT captures.
  get noopt() { return this._core.ffi.poly_get_noopt() }

  get beam() { return this._core.ffi.poly_get_beam() }
  get tune() { return this._core.ffi.poly_get_tune() }

  get ignoreBeamCache() { return this._core.ffi.poly_get_ignore_beam_cache() }

  get beamCompare() { return this._core.ffi.poly_get_beam_compare() }

  get debug() { return this._core.ffi.poly_debug_level() }
  get maxKernelBuffers() { return this._core.ffi.poly_get_max_kernel_buffers() }
  get transcendental() { return this._core.ffi.poly_get_transcendental() }

  _setCompilerPolicy(name, setter, value) {
    if (!Number.isInteger(value) || value < -2147483648 || value > 2147483647) {
      throw new TypeError(`${name} must be an int32`)
    }
    if (!this._lifetime.alive || this._closing || this._asyncBusy) {
      throw new Error(`${name} requires a live idle runtime`)
    }
    return this._core.ffi[setter](value)
  }

  set debug(value) { this._setCompilerPolicy('DEBUG', 'poly_set_debug_level', value) }
  set maxKernelBuffers(value) { this._setCompilerPolicy('MAX_KERNEL_BUFFERS', 'poly_set_max_kernel_buffers', value) }
  set transcendental(value) { this._setCompilerPolicy('TRANSCENDENTAL', 'poly_set_transcendental', value) }
  set beamCompare(value) { this._setCompilerPolicy('BEAM_COMPARE', 'poly_set_beam_compare', value) }
  set ignoreBeamCache(value) { this._setCompilerPolicy('IGNORE_BEAM_CACHE', 'poly_set_ignore_beam_cache', value) }
  set beam(value) { this._setCompilerPolicy('BEAM', 'poly_set_beam', value) }
  set tune(value) {
    const policy = value === 'static' ? -1 : value === 'heuristic' ? 0 : value
    if (this._setCompilerPolicy('POLY_TUNE', 'poly_set_tune', policy) !== 0) {
      throw new RangeError('invalid POLY_TUNE budget')
    }
  }
  set noopt(value) { this._setCompilerPolicy('NOOPT', 'poly_set_noopt', value) }

  get caps() {
    // Public capability surface for tests and callers to avoid dispatching
    // unsupported dtype/backend combinations, mirroring tinygrad's checks.
    return { limits: null, ...this._core.caps }
  }

  _getDefaultDtype(kind) {
    const id = this._core.ffi[`poly_get_default_${kind}`]()
    return this._dtypeNames[id]
  }

  _setDefaultDtype(kind, name) {
    if (!this._lifetime.alive || this._closing || this._asyncBusy) {
      throw new Error('Default dtype changes require a live idle runtime')
    }
    const id = this._core.dtypeIds[name]
    if (id === undefined || this._core.ffi[`poly_set_default_${kind}`](id) !== 0) {
      throw new TypeError(`unknown dtype: ${name}`)
    }
  }

  get defaultFloat() { return this._getDefaultDtype('float') }
  set defaultFloat(name) { this._setDefaultDtype('float', name) }
  get defaultInt() { return this._getDefaultDtype('int') }
  set defaultInt(name) { this._setDefaultDtype('int', name) }

  withLogical(mode, fn) {
    if (typeof fn !== 'function') throw new TypeError('withLogical requires a synchronous function')
    const policy = normalizeLogicalPolicy(mode)
    const ffi = this._core && this._core.ffi
    if (!ffi || !ffi.poly_ctx_set_logical_policy || !ffi.poly_ctx_get_logical_policy) {
      throw new Error('logical policy requires current core support')
    }
    const oldPolicy = ffi.poly_ctx_get_logical_policy(this._core.ctx)
    if (ffi.poly_ctx_set_logical_policy(this._core.ctx, policy) !== 0) {
      throw new TypeError(`invalid logical policy ${String(mode)}`)
    }
    try {
      const result = fn()
      if (result && typeof result.then === 'function') {
        throw new TypeError('withLogical callback must be synchronous')
      }
      return result
    } finally {
      if (ffi.poly_ctx_set_logical_policy(this._core.ctx, oldPolicy) !== 0) {
        throw new Error('failed to restore logical policy')
      }
    }
  }

  stats() {
    if (this._asyncBusy) {
      throw new Error('polygrad runtime has active async work')
    }
    const coreStats = this._core && this._core.ffi && this._core.ffi.poly_ctx_stats
      ? this._core.ffi.poly_ctx_stats(this._core.ctx)
      : null
    return {
      core: this.core,
      device: this.device,
      caps: this.caps,
      coreStats,
      jit: this.jit && this.jit.stats ? this.jit.stats() : null
    }
  }

  collect() {
    if (this._asyncBusy) {
      throw new Error('polygrad runtime has active async work')
    }
    if (!this._core || !this._core.ffi || !this._core.ffi.poly_ctx_collect) {
      throw new Error('collect requires core collection support')
    }
    if (this._core.ffi.poly_ctx_collect(this._core.ctx) !== 0) {
      throw new Error('poly_ctx_collect failed')
    }
  }

  resetCounters() {
    if (!this._core || !this._core.ffi || !this._core.ffi.poly_ctx_reset_counters) {
      throw new Error('resetCounters requires core counter support')
    }
    this._core.ffi.poly_ctx_reset_counters(this._core.ctx)
  }

  // Explicit cache eviction is separate from collection; live Model/JIT owners
  // survive. Scheduling may rebuild after a clear. Never enter suspended Wasm.
  clearScheduleCache() { this._clearCaches(false) }
  clearCaches() { this._clearCaches(true) }

  _clearCaches(compiled) {
    if (this._closing || !this._core) throw new Error('polygrad runtime is disposed or closing')
    if (this._asyncBusy) throw new Error('polygrad runtime has active async work')
    const {ffi, ctx} = this._core
    const status = compiled ? ffi.poly_ctx_clear_caches(ctx) : ffi.poly_schedule_cache_clear(ctx)
    if (status !== 0) throw new Error('cache clear requires an idle runtime')
  }

  canRun(query) {
    const q = query || {}
    const caps = this.caps
    if (q.core && q.core !== 'auto' && q.core !== caps.core) return false
    if (q.device && q.device !== 'auto' && q.device !== caps.device) return false
    const dtype = normalizeCanRunDType(q.dtype || 'float32')
    if (dtype === 'float64' && caps.f64 === false) return false
    if (dtype === 'float16' && caps.f16 === false) return false
    if (q.shape != null && q.op == null) {
      throw new Error('canRun shape queries require an op')
    }
    if (q.op == null) return true
    if (!this._core || typeof this._core.canRunOp !== 'function') {
      throw new Error('canRun op/shape queries require core support')
    }
    const op = normalizeCanRunOp(q.op)
    const shape = normalizeCanRunShape(op, q.shape, q.shapes)
    const dtypeId = this._core.dtypeIds && this._core.dtypeIds[dtype]
    if (dtypeId == null || dtypeId < 0) return false
    const deviceId = canRunDeviceId(this._core, q.device || caps.device || 'auto')
    const rc = this._core.canRunOp(deviceId, op, dtypeId, shape)
    if (rc < 0) {
      throw new Error('canRun cannot prove this op/shape query')
    }
    return rc === 1
  }

  _usesAsyncHostBridge() {
    const caps = this._core && this._core.caps
    return Boolean(caps && caps.core === 'wasm' && caps.device === 'webgpu')
  }

  // Disposal waits only for local leases. Idle-only calls also exclude a
  // peer using the same Wasm stack, even if this runtime has no pending work.
  get _asyncBusy() {
    return this._activeAsync > 0 || !!this._core?.asyncifyPeerBusy
  }

  _beginAsync(cleanup = false, optimizer = false) {
    if (this._closing || !this._core) throw new Error('polygrad runtime has been disposed')
    if (this._modelCapture) {
      this._modelCapture.failed = true
      throw new Error('Asynchronous execution is not allowed during Model capture')
    }
    if (!cleanup) {
      assertJitExecution(this)
      if (!optimizer && this._pendingUpdates) throw new Error('wait for the pending optimizer step')
    }
    if (optimizer) this._pendingUpdates = (this._pendingUpdates || 0) + 1
    // Context lifetime also spans host I/O on synchronous devices. Keep this
    // separate from Asyncify admission: CPU calls do not suspend the C stack.
    const asyncHost = this._usesAsyncHostBridge()
    this._pendingAsync++
    if (asyncHost) this._activeAsync++
    let released = false
    return () => {
      if (released) return
      released = true
      if (asyncHost) this._activeAsync--
      if (optimizer) this._pendingUpdates--
      this._pendingAsync--
      if (this._pendingAsync === 0) {
        const waiters = this._asyncDrain.splice(0)
        for (const resolve of waiters) resolve()
      }
    }
  }

  _withAsync(fn, cleanup = false, optimizer = false) {
    let release
    try {
      release = this._beginAsync(cleanup, optimizer)
      const result = Promise.resolve(fn()).finally(release)
      if (!cleanup && this._jitCapture && this._jitCapture._callbackActive) {
        this._jitCapture._capturePending.push(result)
        result.catch(() => {}) // The JIT drains admitted work, including author rollback.
      }
      return result
    } catch (err) {
      if (release) release()
      return Promise.reject(err)
    }
  }

  _waitForAsync() {
    if (this._pendingAsync === 0) return Promise.resolve()
    return new Promise(resolve => this._asyncDrain.push(resolve))
  }

  dispose() {
    if (this._contextDepth) throw new Error('Runtime disposal is not allowed during a training context')
    if (this._modelCapture) throw new Error('Runtime disposal is not allowed during Model capture')
    if (this._disposePromise) return this._disposePromise
    if (!this._core) return undefined

    const core = this._core
    const asyncHost = this._usesAsyncHostBridge()
    this._closing = true
    // A failed extension close must not strand the remaining owners/context.
    const releases = [
      ...[...(this._extensions || [])].reverse().map(extension=>()=>extension.dispose()),
      ()=>this.Model && this.Model._disposeAll && this.Model._disposeAll(),
      ()=>this.jit && this.jit.disposeAll && this.jit.disposeAll(true),
      ()=>this.Tensor && this.Tensor._disposeAll && this.Tensor._disposeAll(),
      ()=>this.uop && this.uop._disposeAll && this.uop._disposeAll(),
      ()=>{ if (this._lifetime) this._lifetime.alive = false },
      ()=>core.destroy && core.destroy()
    ]

    if (!asyncHost && this._pendingAsync === 0) {
      let error
      for (const release of releases) { try { release() } catch(e) { error ||= e } }
      this._core = null
      if (error) throw error
      return undefined
    }

    this._disposePromise = this._waitForAsync().then(async () => {
      let error
      for (const release of releases) { try { await release() } catch(e) { error ||= e } }
      if (error) throw error
    }).finally(() => {
      this._core = null
    })
    return this._disposePromise
  }
}

function normalizeCanRunDType(dtype) {
  if (dtype == null) return 'float32'
  const d = String(dtype).toLowerCase()
  if (d === 'half') return 'float16'
  if (d === 'double') return 'float64'
  return d
}

function normalizeCanRunOp(op) {
  const raw = String(op)
  const s = raw.replace(/[A-Z]/g, c => '_' + c.toLowerCase()).replace(/-/g, '_').toLowerCase()
  if (s === 'reduce_sum') return 'reduce_sum'
  if (s === 'triangularsolve') return 'triangular_solve'
  return s
}

function normalizeShapeArray(shape, label) {
  if (!Array.isArray(shape)) throw new TypeError(`canRun ${label} must be an array`)
  return shape.map(x => {
    const v = Number(x)
    if (!Number.isSafeInteger(v) || v < 0) {
      throw new RangeError(`canRun ${label} contains invalid dimension ${x}`)
    }
    return v
  })
}

function normalizeCanRunShape(op, shape, shapes) {
  if (shapes != null) {
    if (!Array.isArray(shapes) || shapes.length === 0) {
      throw new TypeError('canRun shapes must be a non-empty array of shapes')
    }
    const ss = shapes.map((s, i) => normalizeShapeArray(s, `shapes[${i}]`))
    if (op === 'matmul' || op === 'dot') {
      if (ss.length < 2 || ss[0].length < 2 || ss[1].length < 2) {
        throw new Error('canRun matmul shapes must be [[m,k],[k,n]]')
      }
      const a = ss[0], b = ss[1]
      return [a[a.length - 2], a[a.length - 1], b[b.length - 1]]
    }
    if (op === 'triangular_solve' || op === 'solve' || op === 'lstsq') {
      if (ss.length < 2 || ss[0].length < 2 || ss[1].length < 1) {
        throw new Error(`canRun ${op} shapes must be [matrixShape, rhsShape]`)
      }
      const a = ss[0], b = ss[1]
      const rhs = b.length >= 2 ? b[b.length - 1] : null
      return rhs == null ? [a[a.length - 2], a[a.length - 1]] : [a[a.length - 2], a[a.length - 1], rhs]
    }
    return ss[0]
  }
  if (shape == null) throw new Error('canRun op queries require shape or shapes')
  return normalizeShapeArray(shape, 'shape')
}

function canRunDeviceId(core, device) {
  const name = device || 'auto'
  if (core.deviceIds && Object.prototype.hasOwnProperty.call(core.deviceIds, name)) {
    return core.deviceIds[name]
  }
  if (core.ffi && typeof core.ffi.poly_device_by_name === 'function') {
    return core.ffi.poly_device_by_name(name)
  }
  return 0
}

function runtimeFromCore(binding, options) {
  if (options.partition != null &&
      binding.ffi.poly_ctx_set_partition_policy(binding.ctx, Number(options.partition === 'cost')) !== 0) {
    throw new Error('failed to set partition policy')
  }
  if (options.kernels != null && binding.ffi.poly_ctx_set_kernel_policy(binding.ctx, Number(options.kernels)) !== 0) {
    throw new Error('failed to set kernel policy')
  }
  if (options.logical !== null && binding.ffi.poly_ctx_set_logical_policy(binding.ctx, options.logical) !== 0) {
    throw new TypeError(`invalid logical policy ${String(options.logical)}`)
  }
  return new PolyRuntime(binding)
}

function createRuntime(opts, resolveCore) {
  if (typeof resolveCore !== 'function') {
    throw new TypeError('polygrad: createRuntime requires a core resolver')
  }
  const options = normalizeOptions(opts)
  checkWebGPUPolicy(options)
  const binding = resolveCore(options.core, options)
  try {
    return runtimeFromCore(binding, options)
  } catch (error) {
    // WebGPU teardown may be deferred even when synchronous creation fails.
    // Preserve the construction error without leaving an unhandled rejection.
    try { binding.destroy()?.catch(() => {}) } finally { throw error }
  }
}

async function createRuntimeAsync(opts, resolveCore) {
  if (typeof resolveCore !== 'function') {
    throw new TypeError('polygrad: createRuntimeAsync requires a core resolver')
  }
  const options = normalizeOptions(opts)
  checkWebGPUPolicy(options)
  const binding = await resolveCore(options.core, options)
  try {
    return runtimeFromCore(binding, options)
  } catch (error) {
    try { await binding.destroy() } finally { throw error }
  }
}

module.exports = { PolyRuntime, createRuntime, createRuntimeAsync, normalizeOptions }
