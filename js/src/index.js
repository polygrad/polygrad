'use strict'

const { createRuntime, createRuntimeAsync, normalizeOptions } = require('./runtime')
const { PolyAsyncRequired, PolyWasmSyncUnsupported } = require('./errors')

let lastCompiler
function isExecutable(file) {
  const fs = require('node:fs')
  try {
    if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) return false
    fs.accessSync(file, fs.constants.X_OK)
    return true
  } catch { return false }
}

// Match the executable search in runtime_cpu.c. Cache absolute hits for
// unchanged settings. Relative paths depend on the caller's working directory.
function hasCPUCompiler() {
  const { CC, PATH, POLY_CPU_ORDERED_REDUCTIONS: ordered } = process.env
  if (lastCompiler && lastCompiler.CC === CC && lastCompiler.PATH === PATH &&
      lastCompiler.ordered === ordered) return true
  lastCompiler = undefined
  const compilers = CC !== undefined ? [CC] : ['clang']
  if (CC === undefined && (!ordered || ['0', 'false', 'False', 'no', 'NO'].includes(ordered))) {
    compilers.push('gcc')
  }
  const dirs = (PATH ?? '/bin:/usr/bin').split(':')
  for (const cc of compilers) {
    for (const dir of cc.includes('/') ? [''] : dirs) {
      const file = dir ? dir + '/' + cc : cc
      if (isExecutable(file)) {
        if (file.startsWith('/')) lastCompiler = { CC, PATH, ordered }
        return true
      }
    }
  }
  return false
}

function applyNodeEnv(options) {
  if (options.core === 'auto' && typeof process !== 'undefined' && process.env) {
    if (process.env.POLY_CORE) options.core = process.env.POLY_CORE
  }
  if (typeof process !== 'undefined' && process.env) {
    const env = options.core === 'wasm' ? { ...process.env, ...options.env } : process.env
    for (const key of ['BEAM', 'NOOPT', 'BEAM_COMPARE']) {
      if (!env[key]) continue
      const n = Number(env[key])
      if (!/^\s*[+-]?\d+\s*$/.test(env[key]) || !Number.isInteger(n) || n < -2147483648 || n > 2147483647) {
        throw new Error(`${key} must be a decimal int32`)
      }
    }
  }
  if (options.device === 'auto' && typeof process !== 'undefined' && process.env) {
    const target = process.env.POLY_DEV || process.env.DEV
    if (target) {
      const name = target.toLowerCase()
      // DEV is Target syntax, not a Tensor device's ordinal suffix.
      if (!['auto', 'host', 'cpu', 'interp', 'x86', 'cuda', 'hip', 'wasm', 'webgpu', 'cpu:x86'].includes(name)) {
        throw new Error(`Unsupported Polygrad device target: ${target} (POLY_DEV/DEV)`)
      }
      options.device = name === 'cpu:x86' ? 'x86' : name
    }
  }
  // Decide before creating a runtime. Retrying a failed graph can repeat effects.
  if (options.core === 'auto' && options.env === undefined && typeof process !== 'undefined' && process.platform === 'linux' &&
      /^(auto|cpu)$/i.test(options.device) && !hasCPUCompiler()) options.core = 'wasm'
  return options
}

function resolveNodeCore(name, opts) {
  if (opts.env !== undefined && name !== 'wasm') {
    throw new Error("polygrad: env requires core='wasm'; native settings use process.env")
  }
  if (name === 'wasm') {
    const { createWasmCoreSync } = require('./core/wasm')
    return createWasmCoreSync(opts.device, opts.env, opts.webgpuSubmissionPolicy)
  }

  if (name === 'native') {
    /* Native core validates and routes cpu/x86/cuda/hip/interp through the C
     * context. POLY_DEV is folded into opts.device above. */
    const { createNativeCore } = require('./core/native')
    return createNativeCore(opts.device)
  }

  if (name !== 'auto') {
    throw new Error(`polygrad: unknown core '${name}'`)
  }

  try {
    const { createNativeCore } = require('./core/native')
    return createNativeCore(opts.device)
  } catch (e) { /* fall through to WASM */ }

  const { createWasmCoreSync } = require('./core/wasm')
  return createWasmCoreSync(opts.device, opts.env, opts.webgpuSubmissionPolicy)
}

async function resolveNodeCoreAsync(name, opts) {
  if (opts.env !== undefined && name !== 'wasm') {
    throw new Error("polygrad: env requires core='wasm'; native settings use process.env")
  }
  if (name === 'wasm') {
    const { createWasmCoreAsync } = require('./core/wasm')
    return createWasmCoreAsync(opts.device, opts.env, opts.webgpuSubmissionPolicy)
  }

  if (name === 'native') {
    const { createNativeCore } = require('./core/native')
    return createNativeCore(opts.device)
  }

  if (name !== 'auto') {
    throw new Error(`polygrad: unknown core '${name}'`)
  }

  try {
    const { createNativeCore } = require('./core/native')
    return createNativeCore(opts.device)
  } catch (e) { /* fall through to WASM */ }

  const { createWasmCoreAsync } = require('./core/wasm')
  return createWasmCoreAsync(opts.device, opts.env, opts.webgpuSubmissionPolicy)
}

function create(opts) {
  const runtime = createRuntime(applyNodeEnv(normalizeOptions(opts)), resolveNodeCore)
  runtime._modelFiles = require('node:fs')
  return runtime
}

async function createAsync(opts) {
  const runtime = await createRuntimeAsync(applyNodeEnv(normalizeOptions(opts)), resolveNodeCoreAsync)
  runtime._modelFiles = require('node:fs')
  return runtime
}

let defaultRuntime = null

function getDefaultRuntime() {
  if (!defaultRuntime) defaultRuntime = create({ core: 'auto', device: 'auto' })
  return defaultRuntime
}

function disposeDefault() {
  if (defaultRuntime) defaultRuntime.dispose()
  defaultRuntime = null
}

function defaultGetter(name) {
  return {
    enumerable: true,
    get() { return getDefaultRuntime()[name] }
  }
}

const api = {
  ...require('./context').createContext(getDefaultRuntime),
  linalg: require('./linalg').createLinalg(),
  create,
  createAsync,
  getDefaultRuntime,
  disposeDefault,
  PolyAsyncRequired,
  PolyWasmSyncUnsupported
}

Object.defineProperties(api, {
  Tensor: defaultGetter('Tensor'),
  uop: defaultGetter('uop'),
  jit: defaultGetter('jit'),
  function: defaultGetter('function'),
  jitAsync: defaultGetter('jitAsync'),
  compile: defaultGetter('compile'),
  compileAsync: defaultGetter('compileAsync'),
  Model: defaultGetter('Model'),
  models: defaultGetter('models'),
  Tokenizer: defaultGetter('Tokenizer'),
  optim: defaultGetter('optim'),
  nn: defaultGetter('nn'),
  ROLE_PARAM: defaultGetter('ROLE_PARAM'),
  ROLE_INPUT: defaultGetter('ROLE_INPUT'),
  ROLE_TARGET: defaultGetter('ROLE_TARGET'),
  ROLE_OUTPUT: defaultGetter('ROLE_OUTPUT'),
  ROLE_AUX: defaultGetter('ROLE_AUX'),
  OPTIM_NONE: defaultGetter('OPTIM_NONE'),
  OPTIM_SGD: defaultGetter('OPTIM_SGD'),
  OPTIM_ADAM: defaultGetter('OPTIM_ADAM'),
  OPTIM_ADAMW: defaultGetter('OPTIM_ADAMW')
})

api.stats = () => getDefaultRuntime().stats()
api.canRun = (query) => getDefaultRuntime().canRun(query)

module.exports = api
