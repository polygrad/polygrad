/**
 * core/wasm_common.js -- Emscripten core binding for polygrad.
 *
 * Wraps an already-loaded C core compiled to WASM, builds the FFI table,
 * creates a context, and exposes heap/marshalling helpers. Execution stays in
 * the C core; JS only adapts memory and frontend calls.
 *
 * This is a core binding, not a device executor. It does not decide how
 * kernels are compiled or dispatched.
 */

'use strict'

const { PolyAsyncRequired, diagnosticError } = require('../errors')
const { readDiagnostic, writeDiagnostic, DIAGNOSTIC_SIZE } = require('./generated_diagnostic')
const generatedBindings = require('./generated')
const generatedDeviceCalls = require('./generated_device_calls')

// The sync loader shares this module across bindings. GPU state and its lazy
// initializer must belong to the module, regardless of a peer runtime's device.
async function ensureModuleWebGPU(Module) {
  if (Module.__polygradWebGpuState && Module.__polygradWebGpuState.device) {
    return Module.__polygradWebGpuState
  }
  if (Module.__polygradWebGpuInit) return Module.__polygradWebGpuInit

  Module.__polygradWebGpuInit = (async () => {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('polygrad: WebGPU not available')
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('polygrad: no WebGPU adapter found')

    const features = []
    const hasShaderF16 = adapter.features.has('shader-f16')
    if (hasShaderF16) features.push('shader-f16')
    if (adapter.features.has('timestamp-query')) features.push('timestamp-query')

    const device = await adapter.requestDevice({
      requiredFeatures: features,
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
        maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
        maxComputeWorkgroupSizeY: adapter.limits.maxComputeWorkgroupSizeY,
        maxComputeWorkgroupSizeZ: adapter.limits.maxComputeWorkgroupSizeZ,
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize
      }
    })

    const infinityBuf = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    })
    device.queue.writeBuffer(infinityBuf, 0, new Float32Array([Infinity]))

    Module.__polygradWebGpuState = {
      adapter,
      device,
      submissionPolicy: Module.__polygradWebGpuPolicy,
      adapterFeatures: [...adapter.features],
      hasShaderF16,
      infinityBuf,
      buffers: new Map(),
      bufferSizes: new Map(),
      bufferOffsets: new Map(),
      bufferViews: new Set(),
      nextBufferId: 1,
      pipelines: new Map(),
      pipelineKeyToId: new Map(),
      nextPipelineId: 1
    }
    return Module.__polygradWebGpuState
  })()

  try {
    return await Module.__polygradWebGpuInit
  } finally {
    Module.__polygradWebGpuInit = null
  }
}

/**
 * Wrap an already-loaded Emscripten module into a polygrad core binding.
 *
 * @param {object} Module - Ready Emscripten Module.
 * @param {string} device - Device name ('auto', 'cpu', 'wasm', 'interp', 'webgpu')
 * @param {string} webgpuSubmissionPolicy - Validated submission/readback policy.
 * @returns {object} Internal core object.
 */
function createWasmCoreFromModule(Module, device, webgpuSubmissionPolicy = 'batched-reuse') {
  // ABI validation precedes every other C call and marshalling allocation.

  const EXPECTED_ABI = 109
  const abi = Module._poly_abi_version()
  if (abi !== EXPECTED_ABI) {
    throw new Error(
      `polygrad WASM ABI mismatch: expected version ${EXPECTED_ABI}, got ${abi}. ` +
      'Rebuild polygrad.wasm or update the polygrad package.'
    )
  }
  if (typeof Module._poly_frontend_revision !== 'function' || Module._poly_frontend_revision() !== 1) {
    throw new Error('Polygrad frontend revision mismatch. Rebuild or install the matching core.')
  }
  if (typeof Module._poly_diagnostics_version !== 'function' || Module._poly_diagnostics_version() !== 1) {
    throw new Error('Polygrad diagnostic API missing or unsupported; rebuild the Wasm core to match this package')
  }

  const deviceName = device || 'auto'
  if (deviceName === 'webgpu') {
    // Sync runtimes share one module/GPU state. Never silently reconfigure a
    // live peer, including one whose lazy GPU initialization is still pending.
    if (Module.__polygradWebGpuPolicy && Module.__polygradWebGpuPolicy !== webgpuSubmissionPolicy) {
      throw new Error('polygrad: WebGPU policy already initialized; use createAsync() for a separate module')
    }
  }
  const invokeDevice = generatedDeviceCalls(Module)
  Module.__polygradHostBuffers = Module.__polygradHostBuffers || new Map()

  // wasm32 pointers span all 4GB. JS bitwise shifts are signed unless >>> is
  // used; normalize byte offsets too before passing them to TypedArray APIs.
  function malloc(nbytes) { return Module._malloc(nbytes) >>> 0 }

  // The backend receives an explicit borrowed C record. It writes only on
  // failure, using current heap views after awaits, before admission ends.
  Module.__polygradWriteWebGpuDiagnostic = (ptr, phase, error) => {
    if (!ptr) return
    const bytes = heapU8()
    const code = error && error.polygradCode || 'WEBGPU_VALIDATION_FAILED'
    writeDiagnostic(bytes, ptr, {version: 1, size: DIAGNOSTIC_SIZE, severity: 2,
      node_index: -1, range_kind: -1, code, phase, device: 'webgpu',
      native_domain: error && error.name || 'webgpu',
      message: error && error.message || String(error)})
  }

  // --- Heap accessors ---
  function heap32() {
    if (Module.HEAP32) return Module.HEAP32
    const mem = Module.wasmMemory || (Module.asm && Module.asm.memory)
    if (!mem) throw new Error('No wasmMemory')
    if (!Module.__heap32 || Module.__heap32.buffer !== mem.buffer) {
      Module.__heap32 = new Int32Array(mem.buffer)
    }
    return Module.__heap32
  }

  function heapU8() {
    if (Module.HEAPU8) return Module.HEAPU8
    const mem = Module.wasmMemory || (Module.asm && Module.asm.memory)
    if (!mem) throw new Error('No wasmMemory')
    if (!Module.__heapU8 || Module.__heapU8.buffer !== mem.buffer) {
      Module.__heapU8 = new Uint8Array(mem.buffer)
    }
    return Module.__heapU8
  }

  function heapF64() {
    if (Module.HEAPF64) return Module.HEAPF64
    const mem = Module.wasmMemory || (Module.asm && Module.asm.memory)
    if (!mem) throw new Error('No wasmMemory')
    if (!Module.__heapF64 || Module.__heapF64.buffer !== mem.buffer) {
      Module.__heapF64 = new Float64Array(mem.buffer)
    }
    return Module.__heapF64
  }

  function heapF32() {
    if (Module.HEAPF32) return Module.HEAPF32
    const mem = Module.wasmMemory || (Module.asm && Module.asm.memory)
    if (!mem) throw new Error('No wasmMemory')
    if (!Module.__heapF32 || Module.__heapF32.buffer !== mem.buffer) {
      Module.__heapF32 = new Float32Array(mem.buffer)
    }
    return Module.__heapF32
  }

  // --- Scratch pointers ---
  let _diagnosticPtr = 0
  let _scratchLenPtr = 0, _scratchNumelPtr = 0, _scratchAxisPtr = 0
  let _scratchOutShapePtr = 0, _scratchOutNdimPtr = 0
  let _scratchPtrArrayPtr = 0
  let _scratchPtrArrayCap = 0

  // --- Int64 marshalling helpers ---
  function writeInt64Array(arr) {
    if (!arr.length) return 0
    const ptr = malloc(arr.length * 8)
    if (!ptr) throw new Error('Tensor argument allocation failed')
    for (let i = 0; i < arr.length; i++) {
      const base = (ptr >>> 2) + i * 2
      const val = arr[i]
      if (typeof val === 'bigint') {
        new DataView(heap32().buffer).setBigInt64(ptr + i * 8, val, true)
        continue
      }
      heap32()[base] = val & 0xFFFFFFFF
      // Preserve the high word; floor also gives two's-complement negatives.
      heap32()[base + 1] = Math.floor(val / 0x100000000)
    }
    return ptr
  }

  function writeInt64Scratch(arr) {
    for (let i = 0; i < arr.length; i++) {
      const base = (_scratchAxisPtr >>> 2) + i * 2
      const val = arr[i]
      if (typeof val === 'bigint') {
        new DataView(heap32().buffer).setBigInt64(_scratchAxisPtr + i * 8, val, true)
        continue
      }
      heap32()[base] = val & 0xFFFFFFFF
      heap32()[base + 1] = Math.floor(val / 0x100000000)
    }
    return _scratchAxisPtr
  }

  function readOutShape() {
    const ndim = heap32()[_scratchOutNdimPtr >>> 2]
    return readShapeFromPtr(_scratchOutShapePtr, ndim)
  }

  function readUopShape(ctx, uop) {
    if (!uop) return []
    const ndim = Module._poly_uop_ndim(ctx, uop)
    if (ndim <= 0) return []
    const dimsPtr = Module._poly_uop_max_shape_dims(ctx, uop)
    if (!dimsPtr) return []
    return readShapeFromPtr(dimsPtr, ndim)
  }

  function readInt64At(ptr) {
    const base = ptr >>> 2
    const lo = heap32()[base] >>> 0
    const hi = heap32()[base + 1]
    return hi >= 0
      ? hi * 0x100000000 + lo
      : -(~hi * 0x100000000 + (~lo >>> 0) + 1)
  }

  function callUopPair(fn, args, name) {
    const outPtr = malloc(8)
    try {
      const rc = fn(...args, outPtr, outPtr + 4)
      if (rc !== 0) throw new Error(`${name} failed (rc=${rc})`)
      const h32 = heap32()
      return [h32[outPtr >>> 2], h32[(outPtr >>> 2) + 1]]
    } finally {
      Module._free(outPtr)
    }
  }

  function callTensorOutputs(fn, args, name, count, optional = false) {
    if (optional && !args.pop()) return fn(...args, 0)
    const ptr = malloc(count * 4)
    if (!ptr) throw new Error('Tensor result allocation failed')
    heap32().fill(0, ptr >>> 2, (ptr >>> 2) + count)
    let transferred = false
    try {
      const first = optional ? fn(...args, ptr + 4) : 0
      if (optional) heap32()[ptr >>> 2] = first
      const rc = optional ? 0 : fn(...args, ...Array.from({ length: count }, (_, i) => ptr + 4 * i))
      if (rc !== 0) throw new Error(`${name} failed (rc=${rc})`)
      if (optional && !first) return null
      const result = Array.from({ length: count }, (_, i) => heap32()[(ptr >>> 2) + i] >>> 0)
      transferred = true
      return result
    } finally {
      // Output slots own references until all handles have reached the caller.
      if (!transferred) {
        for (let i = 0; i < count; i++) {
          const tensor = heap32()[(ptr >>> 2) + i] >>> 0
          if (tensor) Module._poly_tensor_release(tensor)
        }
      }
      Module._free(ptr)
    }
  }

  function readShapeFromPtr(ptr, ndim) {
    const shape = []
    for (let i = 0; i < ndim; i++) shape.push(readInt64At(ptr + i * 8))
    return shape
  }

  function shapeNumel(shape) {
    if (!shape || shape.length === 0) return 1
    let numel = 1
    for (const d of shape) numel *= d
    return numel
  }

  function writePtrArray(arr) {
    if (!arr || arr.length === 0) return 0
    const ptr = malloc(arr.length * 4)
    const h32 = heap32()
    for (let i = 0; i < arr.length; i++) h32[(ptr >>> 2) + i] = arr[i] || 0
    return ptr
  }

  function writeCString(s) {
    const bytes = new TextEncoder().encode(String(s))
    const ptr = malloc(bytes.length + 1)
    heapU8().set(bytes, ptr)
    heapU8()[ptr + bytes.length] = 0
    return ptr
  }

  function writePtrArrayScratch(arr) {
    if (!arr || arr.length === 0) return 0
    if (arr.length > _scratchPtrArrayCap) {
      if (_scratchPtrArrayPtr) Module._free(_scratchPtrArrayPtr)
      _scratchPtrArrayCap = Math.max(arr.length, _scratchPtrArrayCap ? _scratchPtrArrayCap * 2 : 8)
      _scratchPtrArrayPtr = malloc(_scratchPtrArrayCap * 4)
    }
    const h32 = heap32()
    for (let i = 0; i < arr.length; i++) h32[(_scratchPtrArrayPtr >>> 2) + i] = arr[i] || 0
    return _scratchPtrArrayPtr
  }

  function writeI32Array(arr) {
    if (!arr || arr.length === 0) return 0
    const ptr = malloc(arr.length * 4)
    const h32 = heap32()
    for (let i = 0; i < arr.length; i++) h32[(ptr >>> 2) + i] = arr[i] | 0
    return ptr
  }

  function readPtrArray(ptr, n) {
    const out = new Array(n)
    const h32 = heap32()
    for (let i = 0; i < n; i++) out[i] = h32[(ptr >>> 2) + i] >>> 0
    return out
  }

  const ctxStatsFields = [
    'arenaBytes',
    'arenaHighWater',
    'scratchBytes',
    'scratchHighWater',
    'cseEntries',
    'toProgramCacheEntries',
    'runtimeCacheEntries',
    'shapeCacheEntries',
    'bufferEntries',
    'bufferOwnedBytes',
    'bufferOwnedCurrentBytes',
    'bufferOwnedSourceBytes',
    'tensorRecords',
    'compiledArtifactBytes',
    'runtimeArtifactEntries',
    'launchCount',
    'runtimeCacheHits',
    'runtimeCacheMisses',
    'bufferReadCount',
    'bufferReadBytes',
    'bufferWriteCount',
    'bufferWriteBytes',
    'bufferCopyCount',
    'bufferCopyBytes'
  ]

  function readCtxStats(ctx) {
    const ptr = malloc(136)
    try {
      const rc = Module._poly_ctx_stats(ctx, ptr)
      if (rc !== 0) throw new Error('poly_ctx_stats failed (rc=' + rc + ')')
      const h32 = heap32()
      const out = {}
      for (let i = 0; i < ctxStatsFields.length; i++) {
        out[ctxStatsFields[i]] = h32[(ptr >>> 2) + i] >>> 0
      }
      const view = new DataView(heapU8().buffer)
      const readU64 = (offset) => {
        const lo = view.getUint32(ptr + offset, true)
        const hi = view.getUint32(ptr + offset + 4, true)
        return hi * 0x100000000 + lo
      }
      out.globalOps = readU64(96)
      out.globalMem = readU64(104)
      out.timeSumS = view.getFloat64(ptr + 112, true)
      out.kernelCount = readU64(120)
      out.memUsed = readU64(128)
      return out
    } finally {
      Module._free(ptr)
    }
  }

  function canRunOp(device, op, dtypeId, shape) {
    const dims = Array.from(shape || [])
    const opPtr = allocString(op)
    const shapePtr = dims.length > 0 ? writeInt64Array(dims) : 0
    try {
      return Module._poly_can_run_op(ctx, device, opPtr, dtypeId, shapePtr, dims.length)
    } finally {
      if (shapePtr) Module._free(shapePtr)
      Module._free(opPtr)
    }
  }

  function writeOptimConfig(cfg) {
    /* wasm32 PolyOptimConfig is 80 bytes. Coefficients follow it in the same
     * allocation and are borrowed only until the synchronous builder returns.
     * Native uses its C layout; Python uses ctypes rather than these offsets. */
    const coefficients = cfg.nsCoefficients || []
    const ptr = malloc(80 + coefficients.length * 8)
    if (!ptr) throw new Error('optimizer config allocation failed')
    const u8 = heapU8()
    const h32 = heap32()
    const f64 = heapF64()
    u8.fill(0, ptr, ptr + 80)
    h32[ptr >>> 2] = cfg.kind || 0
    const base = ptr >>> 3
    f64[base + 1] = cfg.beta1 == null ? 0.9 : cfg.beta1
    f64[base + 2] = cfg.beta2 == null ? 0.999 : cfg.beta2
    f64[base + 3] = cfg.eps == null ? 1e-8 : cfg.eps
    f64[base + 4] = cfg.weightDecay == null ? 0 : cfg.weightDecay
    f64[base + 5] = cfg.momentum == null ? 0 : cfg.momentum
    u8[ptr + 48] = cfg.nesterov ? 1 : 0
    u8[ptr + 49] = cfg.classic ? 1 : 0
    f64[base + 7] = cfg.tcoef || 0
    h32[(ptr + 64) >>> 2] = cfg.nsSteps || 0
    h32[(ptr + 68) >>> 2] = coefficients.length
    h32[(ptr + 72) >>> 2] = coefficients.length ? ptr + 80 : 0
    u8[ptr + 76] = cfg.preWd ? 1 : 0
    f64.set(coefficients, (ptr + 80) >>> 3)
    return ptr
  }

  function callWithInt64(fn, ctx, uop, arr, ...extra) {
    if (arr.length <= 8) {
      return fn(ctx, uop, writeInt64Scratch(arr), ...extra)
    }
    const ptr = writeInt64Array(arr)
    try { return fn(ctx, uop, ptr, ...extra) }
    finally { Module._free(ptr) }
  }

  function callWithArrays(fn, args, indices) {
    const allocations = []
    try {
      for (const index of indices) {
        const values = args[index]
        const doubles = values instanceof Float64Array
        if (doubles && values.byteLength > 0xffffffff) throw new RangeError('double array too large')
        const ptr = values instanceof Uint32Array ? writePtrArray(values) :
          doubles ? malloc(values.byteLength) : writeInt64Array(values)
        if (!ptr && values.length) throw new Error('Tensor argument allocation failed')
        allocations.push(ptr)
        if (doubles) heapF64().set(values, ptr >>> 3)
        args[index] = ptr
      }
      return fn(...args)
    } finally {
      for (const ptr of allocations) if (ptr) Module._free(ptr)
    }
  }

  function allocString(str) {
    const bytes = new TextEncoder().encode(str + '\0')
    const ptr = malloc(bytes.length)
    if (!ptr) throw new Error('Wasm string allocation failed')
    heapU8().set(bytes, ptr)
    return ptr
  }

  // Lookup device ID by name via C API. 
  // This allows the C core to control the device enum and supported devices, and avoids hardcoding IDs in JS.
  function coreDeviceId(name) {
    const ptr = allocString(name)
    try { return Module._poly_device_by_name(ptr) }
    finally { Module._free(ptr) }
  }

  function coreDeviceName(device) {
    const ptr = Module._poly_device_name(device)
    return ptr ? Module.UTF8ToString(ptr) : 'auto'
  }

  function coreDTypeId(name) {
    const ptr = allocString(name)
    try { return Module._poly_dtype_id_by_name(ptr) }
    finally { Module._free(ptr) }
  }

  const AUTO_DEVICE_ID = coreDeviceId('auto')

  // Public cpu and runtime-default auto resolve to the wasm execution backend
  // on wasm targets. AUTO_DEVICE_ID remains the core's device-less graph value.
  const DEVICE_IDS = {
    auto: coreDeviceId('wasm'),
    cpu: coreDeviceId('wasm'),
    interp: coreDeviceId('interp'),
    wasm: coreDeviceId('wasm'),
    webgpu: coreDeviceId('webgpu')
  }
  const HOST_DEVICE_ID = coreDeviceId('host')
  const DTYPE_IDS = {
    bool: coreDTypeId('bool'),
    int8: coreDTypeId('int8'),
    uint8: coreDTypeId('uint8'),
    int16: coreDTypeId('int16'),
    uint16: coreDTypeId('uint16'),
    int32: coreDTypeId('int32'),
    uint32: coreDTypeId('uint32'),
    int64: coreDTypeId('int64'),
    uint64: coreDTypeId('uint64'),
    float16: coreDTypeId('float16'),
    bfloat16: coreDTypeId('bfloat16'),
    fp8e4m3: coreDTypeId('fp8e4m3'),
    fp8e5m2: coreDTypeId('fp8e5m2'),
    fp8e4m3fnuz: coreDTypeId('fp8e4m3fnuz'),
    fp8e5m2fnuz: coreDTypeId('fp8e5m2fnuz'),
    float32: coreDTypeId('float32'),
    float64: coreDTypeId('float64'),
    weakint: coreDTypeId('weakint'),
    weakfloat: coreDTypeId('weakfloat')
  }

  function storageInfo(dtypeId) {
    if (dtypeId === DTYPE_IDS.bool || dtypeId === DTYPE_IDS.uint8 ||
        dtypeId === DTYPE_IDS.fp8e4m3 || dtypeId === DTYPE_IDS.fp8e5m2 ||
        dtypeId === DTYPE_IDS.fp8e4m3fnuz || dtypeId === DTYPE_IDS.fp8e5m2fnuz)
      return [Uint8Array, 1]
    if (dtypeId === DTYPE_IDS.int8) return [Int8Array, 1]
    if (dtypeId === DTYPE_IDS.int16) return [Int16Array, 2]
    if (dtypeId === DTYPE_IDS.uint16 || dtypeId === DTYPE_IDS.float16 ||
        dtypeId === DTYPE_IDS.bfloat16) return [Uint16Array, 2]
    if (dtypeId === DTYPE_IDS.int32) return [Int32Array, 4]
    if (dtypeId === DTYPE_IDS.uint32) return [Uint32Array, 4]
    if (dtypeId === DTYPE_IDS.int64) return [BigInt64Array, 8]
    if (dtypeId === DTYPE_IDS.uint64) return [BigUint64Array, 8]
    if (dtypeId === DTYPE_IDS.float32) return [Float32Array, 4]
    if (dtypeId === DTYPE_IDS.float64) return [Float64Array, 8]
    throw new Error(`polygrad: unsupported storage dtype id ${dtypeId}`)
  }

  function copyModelStorage(dataPtr, numel, dtypeId) {
    dataPtr >>>= 0
    if (!dataPtr) return null
    const [AT, itemsize] = storageInfo(dtypeId)
    const bytes = heapU8().buffer.slice(dataPtr, dataPtr + numel * itemsize)
    return new AT(bytes)
  }

  function modelBindingDTypeId(arr) {
    if (arr instanceof Int8Array) return DTYPE_IDS.int8
    if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return DTYPE_IDS.uint8
    if (arr instanceof Int16Array) return DTYPE_IDS.int16
    if (arr instanceof Uint16Array) return DTYPE_IDS.uint16
    if (arr instanceof Int32Array) return DTYPE_IDS.int32
    if (arr instanceof Uint32Array) return DTYPE_IDS.uint32
    if (typeof BigInt64Array !== 'undefined' && arr instanceof BigInt64Array) return DTYPE_IDS.int64
    if (typeof BigUint64Array !== 'undefined' && arr instanceof BigUint64Array) return DTYPE_IDS.uint64
    if (arr instanceof Float32Array) return DTYPE_IDS.float32
    if (arr instanceof Float64Array) return DTYPE_IDS.float64
    return -1
  }

  function packModelBindings(names, values) {
    if (names.length !== values.length) throw new TypeError('polygrad: mismatched Model bindings')
    const allocations = []
    const alloc = size => {
      const ptr = malloc(Math.max(1, size))
      if (!ptr) throw new Error('Model binding allocation failed')
      allocations.push(ptr)
      return ptr
    }
    const free = () => { for (const ptr of allocations) Module._free(ptr) }
    const string = value => {
      const bytes = new TextEncoder().encode(value + '\0')
      const ptr = alloc(bytes.length)
      heapU8().set(bytes, ptr)
      return ptr
    }
    try {
      // wasm32 PolyIOBinding: name, data, nbytes, dtype_id, Tensor, shape, ndim.
      const ptr = alloc(names.length * 28)
      for (let i = 0; i < names.length; i++) {
        const namePtr = string(names[i])
        const shaped = values[i] && Array.isArray(values[i].shape) ? values[i] : null
        const value = shaped ? shaped.data : values[i]
        const shapePtr = shaped ? alloc(Math.max(1, shaped.shape.length) * 8) : 0
        if (shaped) {
          const view = new DataView(heapU8().buffer)
          shaped.shape.forEach((dim, j) => view.setBigInt64(shapePtr + j*8, BigInt(dim), true))
        }
        // C exports may return a wasm32 pointer as a signed i32. It is still
        // a Tensor handle above 2GB, not a host TypedArray or an invalid input.
        const tensor = Number.isInteger(value) && value >= -0x80000000 && value <= 0xffffffff
          ? value >>> 0 : 0
        const dtype = tensor ? 0 : modelBindingDTypeId(value)
        if (dtype < 0) throw new TypeError('polygrad: unsupported Model binding TypedArray')
        const dataPtr = tensor ? 0 : alloc(value.byteLength)
        if (!tensor) heapU8().set(new Uint8Array(value.buffer, value.byteOffset, value.byteLength), dataPtr)
        const base = (ptr >>> 2) + i * 7
        heap32().set([namePtr, dataPtr, tensor ? 0 : value.byteLength, dtype, tensor,
          shapePtr, shaped ? shaped.shape.length : 0], base)
      }
      // Entrypoint/loss/output marshalling shares the same checked owner.
      return { ptr, alloc, string, free }
    } catch (err) { free(); throw err }
  }
  if (!(deviceName in DEVICE_IDS))
    throw new Error('polygrad: unsupported device \'' + deviceName + '\'')
  const resolvedDeviceName = deviceName === 'auto' ? 'wasm' : deviceName
  const deviceId = DEVICE_IDS[deviceName]
  async function ensureWebGPU() {
    if (deviceName !== 'webgpu') {
      throw new Error('polygrad: WebGPU state requested for non-webgpu runtime')
    }
    return ensureModuleWebGPU(Module)
  }

  if (!Module.__polygradEnsureWebGPU) {
    Module.__polygradEnsureWebGPU = () => ensureModuleWebGPU(Module)
  }

  function allocBytes(bytes) {
    const ptr = malloc(bytes.length || 1)
    if (bytes.length > 0) heapU8().set(bytes, ptr)
    return ptr
  }

  function readCString(ptr) {
    ptr >>>= 0
    if (!ptr) return null
    const bytes = heapU8()
    let end = ptr
    while (bytes[end] !== 0) end++
    return new TextDecoder().decode(bytes.subarray(ptr, end))
  }

  // --- Build FFI table ---
  const cwrapName = Module.cwrap('poly_op_name', 'string', ['number'])
  const cwrapReshape = Module.cwrap('poly_uop_reshape', 'number', ['number', 'number', 'number', 'number'])
  const cwrapExpand = Module.cwrap('poly_uop_expand', 'number', ['number', 'number', 'number', 'number'])
  const cwrapPermute = Module.cwrap('poly_uop_permute', 'number', ['number', 'number', 'number', 'number'])
  const cwrapShrink = Module.cwrap('poly_uop_shrink', 'number', ['number', 'number', 'number', 'number'])
  const cwrapFlip = Module.cwrap('poly_uop_flip', 'number', ['number', 'number', 'number', 'number'])
  const cwrapPad = Module.cwrap('poly_uop_pad', 'number', ['number', 'number', 'number', 'number'])

  // Build OPS enum
  const ops = {}
  const opCount = Module._poly_op_count()
  for (let i = 0; i < opCount; i++) {
    const name = cwrapName(i)
    if (name) ops[name] = i
  }

  function requireSyncBackend(method, asyncMethod) {
    if (deviceName === 'webgpu') throw new PolyAsyncRequired(method, asyncMethod)
  }

  // The sync loader shares one suspended C stack across contexts. Serialize
  // admission and marshalling per Module, but close each context independently.
  const queue = Module.__polygradAsyncify ||= {tail:Promise.resolve(), owner:0}
  let asyncifyClosing = false
  let asyncifyDestroyed = false
  let asyncifyDestroyPromise = null
  function enqueueAsyncify(fn) {
    if (asyncifyClosing) {
      return Promise.reject(new Error('polygrad WASM core is closing'))
    }
    const run = queue.tail.then(fn)
    queue.tail = run.catch(() => {})
    return run
  }

  // Only a pending device call can suspend C. A synchronous release may
  // wake an idle peer before the queue's next promise reaction.
  async function callDevice(name, args) {
    queue.owner = ctx
    try { return await invokeDevice(name, args) } finally { queue.owner = 0 }
  }

  function destroyCoreNow() {
    if (asyncifyDestroyed) return
    asyncifyDestroyed = true
    ffi.poly_ctx_destroy(ctx)
    const gpu = Module.__polygradWebGpuState
    if (gpu && gpu.readbackStaging) {
      gpu.readbackStaging.destroy()
      gpu.readbackStaging = null
    }
    freeScratch()
  }

  function freeScratch() {
    if (_diagnosticPtr) Module._free(_diagnosticPtr)
    _diagnosticPtr = 0
    if (_scratchPtrArrayPtr) {
      Module._free(_scratchPtrArrayPtr)
      _scratchPtrArrayPtr = 0
      _scratchPtrArrayCap = 0
    }
    Module._free(_scratchLenPtr)
    Module._free(_scratchNumelPtr)
    Module._free(_scratchAxisPtr)
    Module._free(_scratchOutShapePtr)
    Module._free(_scratchOutNdimPtr)
  }

  async function destroyCoreAsync() {
    /* Pinned support/hcq.py:511-515 synchronizes queued device work before
     * device finalization.  Asyncify queue-idle only proves that JS submitted
     * the work, so join WebGPU's device queue before releasing C-owned buffers. */
    try {
      const state = Module.__polygradWebGpuState
      if (state && state.device) await state.device.queue.onSubmittedWorkDone()
    } finally {
      destroyCoreNow()
    }
  }

  function realizeUopsSync(ctx, uops) {
    requireSyncBackend('poly_realize_uops', 'poly_realize_uops_async')
    const n = uops.length
    if (n === 0) return []
    const inPtr = malloc(n * 4)
    const outPtr = malloc(n * 4)
    const h32 = heap32()
    for (let i = 0; i < n; i++) h32[(inPtr >>> 2) + i] = uops[i]
    for (let i = 0; i < n; i++) h32[(outPtr >>> 2) + i] = 0
    const rc = Module._poly_realize_uops(ctx, inPtr, n, outPtr)
    const out = new Array(n)
    if (rc === 0) {
      const h32b = heap32()
      for (let i = 0; i < n; i++) out[i] = h32b[(outPtr >>> 2) + i]
    }
    Module._free(inPtr)
    Module._free(outPtr)
    return rc === 0 ? out : null
  }

  async function realizeUopsAsync(ctx, uops) {
    if (deviceName !== 'webgpu' || !Module.ccall) return realizeUopsSync(ctx, uops)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      const n = uops.length
      if (n === 0) return []
      const inPtr = malloc(n * 4)
      const outPtr = malloc(n * 4)
      try {
        const h32 = heap32()
        for (let i = 0; i < n; i++) h32[(inPtr >>> 2) + i] = uops[i]
        for (let i = 0; i < n; i++) h32[(outPtr >>> 2) + i] = 0
        const rc = await callDevice('poly_realize_uops', [ctx, inPtr, n, outPtr])
        const out = new Array(n)
        if (rc === 0) {
          const h32b = heap32()
          for (let i = 0; i < n; i++) out[i] = h32b[(outPtr >>> 2) + i]
        }
        return rc === 0 ? out : null
      } finally {
        Module._free(inPtr)
        Module._free(outPtr)
      }
    })
  }

  function copyContextDiagnostic(ctx) {
    // Reserved at startup: copying a C failure must not itself require malloc.
    if (Module._poly_ctx_error_copy(ctx, _diagnosticPtr, DIAGNOSTIC_SIZE) < 0) {
      throw new Error('no completed diagnostic for this context')
    }
    return readDiagnostic(heapU8(), _diagnosticPtr)
  }

  function createCheckedContext() {
    if (!_diagnosticPtr) _diagnosticPtr = malloc(DIAGNOSTIC_SIZE)
    if (!_diagnosticPtr) throw new Error('diagnostic buffer allocation failed')
    try {
      const ctx = Module._poly_ctx_new_checked(_diagnosticPtr, DIAGNOSTIC_SIZE)
      if (!ctx) throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr))
      return ctx
    } catch (error) {
      Module._free(_diagnosticPtr)
      _diagnosticPtr = 0
      throw error
    }
  }

  function realizeTensorsSync(ctx, tensors) {
    requireSyncBackend('poly_realize_tensors', 'poly_realize_tensors_async')
    const n = tensors.length
    if (n === 0) return []
    let inPtr = 0, outPtr = 0
    try {
      inPtr = malloc(n * 4)
      outPtr = malloc(n * 4)
      if (!inPtr || !outPtr) throw new Error('realization argument allocation failed')
      const h32 = heap32()
      for (let i = 0; i < n; i++) h32[(inPtr >>> 2) + i] = tensors[i]
      for (let i = 0; i < n; i++) h32[(outPtr >>> 2) + i] = 0
      const rc = Module._poly_realize_tensors(ctx, inPtr, n, outPtr)
      if (rc !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_realize_tensors failed')
      const out = new Array(n), h32b = heap32()
      for (let i = 0; i < n; i++) out[i] = h32b[(outPtr >>> 2) + i]
      return out
    } finally {
      if (inPtr) Module._free(inPtr)
      if (outPtr) Module._free(outPtr)
    }
  }

  async function realizeTensorsAsync(ctx, tensors) {
    if (deviceName !== 'webgpu' || !Module.ccall) return realizeTensorsSync(ctx, tensors)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      // A prepared batch may need to publish its assignments within the
      // same admission as realization. Never enqueue recursively.
      const realize = batch => realizeAdmitted(ctx, batch)
      return typeof tensors === 'function' ? tensors(realize) : realize(tensors)
    })
  }

  async function realizeAdmitted(ctx, tensors) {
    const n = tensors.length
    if (n === 0) return []
    let inPtr = 0, outPtr = 0
    try {
      inPtr = malloc(n * 4)
      outPtr = malloc(n * 4)
      if (!inPtr || !outPtr) throw new Error('realization argument allocation failed')
      const h32 = heap32()
      for (let i = 0; i < n; i++) h32[(inPtr >>> 2) + i] = tensors[i]
      for (let i = 0; i < n; i++) h32[(outPtr >>> 2) + i] = 0
      const rc = await callDevice('poly_realize_tensors', [ctx, inPtr, n, outPtr])
      // Snapshot inside admission, before cleanup or the next queued operation.
      if (rc !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_realize_tensors failed')
      const out = new Array(n)
      if (rc === 0) {
        const h32b = heap32()
        for (let i = 0; i < n; i++) out[i] = h32b[(outPtr >>> 2) + i]
      }
      return rc === 0 ? out : null
    } finally {
      Module._free(inPtr)
      Module._free(outPtr)
    }
  }

  function jitRunSync(jit, tensors) {
    requireSyncBackend('poly_jit_run', 'poly_jit_run_async')
    const ptr = writePtrArrayScratch(tensors)
    return Module._poly_jit_run(jit, ptr, tensors.length)
  }

  function jitPrepareInputsSync(ctx, tensors, realize) {
    if (realize) requireSyncBackend('poly_jit_prepare_inputs', 'poly_jit_prepare_inputs_async')
    // A nonblocking probe can run while another Asyncify call is suspended.
    // Its argument storage must not overwrite that call's queued scratch.
    const ptr = writePtrArray(tensors)
    try { return Module._poly_jit_prepare_inputs(ctx, ptr, tensors.length, +!!realize) }
    finally { Module._free(ptr) }
  }

  async function jitPrepareInputsAsync(ctx, tensors) {
    if (deviceName !== 'webgpu' || !Module.ccall) return jitPrepareInputsSync(ctx, tensors, true)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      const ptr = writePtrArrayScratch(tensors)
      const status = await callDevice('poly_jit_prepare_inputs', [ctx, ptr, tensors.length, 1])
      if (status === -1) throw diagnosticError(copyContextDiagnostic(ctx), 'JIT operation failed')
      return status
    })
  }

  async function jitRunAsync(jit, tensors) {
    if (deviceName !== 'webgpu' || !Module.ccall) return jitRunSync(jit, tensors)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      const ptr = writePtrArrayScratch(tensors)
      const status = await callDevice('poly_jit_run', [jit, ptr, tensors.length])
      if (status === -1) throw diagnosticError(copyContextDiagnostic(ctx), 'JIT operation failed')
      return status
    })
  }

  function jitEndCaptureSync(jit, tensors) {
    requireSyncBackend('poly_jit_end_capture', 'poly_jit_end_capture_async')
    const ptr = writePtrArrayScratch(tensors)
    return Module._poly_jit_end_capture(jit, ptr, tensors.length)
  }

  async function jitEndCaptureAsync(jit, tensors) {
    if (deviceName !== 'webgpu' || !Module.ccall) return jitEndCaptureSync(jit, tensors)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      const ptr = writePtrArrayScratch(tensors)
      const status = await callDevice('poly_jit_end_capture', [jit, ptr, tensors.length])
      if (status === -1) throw diagnosticError(copyContextDiagnostic(ctx), 'JIT operation failed')
      return status
    })
  }

  function bufferReadSync(ctx, buf, nbytes) {
    requireSyncBackend('poly_buffer_read', 'poly_buffer_read_async')
    if (nbytes <= 0) return new Uint8Array(0)
    if (nbytes !== (nbytes >>> 0)) throw new RangeError('buffer read exceeds wasm32')
    // Take an owned copy before the next Wasm call can reuse the storage.
    const src = Module._poly_wasm_buffer_read_ptr?.(ctx, buf, nbytes) >>> 0
    if (src) return heapU8().slice(src, src + nbytes)
    const dst = malloc(nbytes)
    try {
      const rc = Module._poly_buffer_read(ctx, buf, dst, nbytes)
      if (rc !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_buffer_read failed (rc=' + rc + ')')
      return heapU8().slice(dst, dst + nbytes)
    } finally {
      Module._free(dst)
    }
  }

  async function bufferReadAsync(ctx, buf, nbytes) {
    if (deviceName !== 'webgpu' || !Module.ccall) return bufferReadSync(ctx, buf, nbytes)
    if (nbytes <= 0) return new Uint8Array(0)
    return enqueueAsyncify(async () => {
      await ensureWebGPU()
      const dst = malloc(nbytes)
      try {
        const rc = await callDevice('poly_buffer_read', [ctx, buf, dst, nbytes])
        if (rc !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_buffer_read failed (rc=' + rc + ')')
        return heapU8().slice(dst, dst + nbytes)
      } finally {
        Module._free(dst)
      }
    })
  }

  function tensorEinsum(ctx, formula, operands, dtypeId) {
    const n = operands.length
    const tensorPtrs = malloc(Math.max(1, n) * 4)
    let formulaPtr
    try {
      for (let i = 0; i < n; i++) heap32()[(tensorPtrs >>> 2) + i] = operands[i]
      formulaPtr = allocString(formula)
      return dtypeId === undefined
        ? Module._poly_tensor_einsum(ctx, formulaPtr, tensorPtrs, n)
        : Module._poly_tensor_einsum_dtype_by_id(ctx, formulaPtr, tensorPtrs, n, dtypeId)
    } finally {
      if (formulaPtr) Module._free(formulaPtr)
      Module._free(tensorPtrs)
    }
  }

  const ffi = {
    ...generatedBindings(Module, callWithInt64, callWithArrays, callTensorOutputs),
    // Simple ops (no int64 arrays)
    poly_ctx_new: createCheckedContext,
    poly_ctx_error_copy: copyContextDiagnostic,
    poly_ctx_destroy: Module._poly_ctx_destroy,
    poly_ctx_set_logical_policy: Module._poly_ctx_set_logical_policy,
    poly_ctx_set_kernel_policy: Module._poly_ctx_set_kernel_policy,
    poly_ctx_get_logical_policy: Module._poly_ctx_get_logical_policy,
    poly_get_noopt: Module._poly_get_noopt,
    poly_get_beam: Module._poly_get_beam,
    poly_set_beam: Module._poly_set_beam,
    poly_get_ignore_beam_cache: Module._poly_get_ignore_beam_cache,
    poly_set_ignore_beam_cache: Module._poly_set_ignore_beam_cache,
    poly_get_beam_compare: Module._poly_get_beam_compare,
    poly_set_beam_compare: Module._poly_set_beam_compare,
    poly_get_default_float: Module._poly_get_default_float,
    poly_get_default_int: Module._poly_get_default_int,
    poly_set_default_float: Module._poly_set_default_float,
    poly_set_default_int: Module._poly_set_default_int,
    poly_set_noopt: Module._poly_set_noopt,
    poly_uop_const_int_decimal: (ctx, val) => {
      const ptr = allocString(val)
      try { return Module._poly_uop_const_int_decimal(ctx, ptr) }
      finally { Module._free(ptr) }
    },
    poly_uop_variable_by_id: (ctx, name, lo, hi, dtype, multiple, param) => {
      const ptr = allocString(name)
      try { return Module._poly_uop_variable_by_id(ctx, ptr, lo, hi, dtype, BigInt(multiple), param) }
      finally { Module._free(ptr) }
    },
    poly_uop_str: (raw) => {
      const ptr = Module._poly_uop_str(raw)
      try { return ptr ? Module.UTF8ToString(ptr) : '' }
      finally { Module._free(ptr) }
    },
    poly_uop_sink_n: (ctx, stores) => {
      const ptr = writePtrArray(stores || [])
      try {
        return Module._poly_uop_sink_n(ctx, ptr, (stores || []).length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_index: (ctx, base, indices) => {
      const idx = indices || []
      const ptr = writePtrArray(idx)
      try {
        return Module._poly_uop_index(ctx, base, ptr, idx.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_set: (ctx, addr, value, ranges) => {
      const rs = ranges || []
      const ptr = rs.length ? writePtrArray(rs) : 0
      try {
        return Module._poly_uop_set(ctx, addr, value, ptr, rs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_group: (ctx, srcs) => {
      const xs = srcs || []
      const ptr = writePtrArray(xs)
      try {
        return Module._poly_uop_group(ctx, ptr, xs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_end: (ctx, body, ranges) => {
      const rs = ranges || []
      const ptr = writePtrArray(rs)
      try {
        return Module._poly_uop_end(ctx, body, ptr, rs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_sink: (ctx, srcs) => {
      const xs = srcs || []
      const ptr = writePtrArray(xs)
      try {
        return Module._poly_uop_sink(ctx, ptr, xs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_sink_ex: (ctx, srcs, name, optimize) => {
      const xs = srcs || []
      const ptr = writePtrArray(xs)
      const namePtr = name ? writeCString(String(name)) : 0
      try {
        return Module._poly_uop_sink_ex(ctx, ptr, xs.length, namePtr, optimize ? 1 : 0)
      } finally {
        if (ptr) Module._free(ptr)
        if (namePtr) Module._free(namePtr)
      }
    },
    poly_uop_call: (ctx, body, args) => {
      const xs = args || []
      const ptr = writePtrArray(xs)
      try {
        return Module._poly_uop_call(ctx, body, ptr, xs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_reduce: (ctx, op, expr, ranges) => {
      const rs = ranges || []
      const ptr = writePtrArray(rs)
      try {
        return Module._poly_uop_reduce(ctx, op, expr, ptr, rs.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_uop_numel: (ctx, uop) => Number(Module._poly_uop_numel(ctx, uop)),
    poly_buffer_from_host: (ctx, typedArray, nbytes, dtypeId, dims, ndim) => {
      const dimsPtr = (dims && ndim > 0) ? writeInt64Array(Array.from(dims)) : 0
      const uop = Module._poly_buffer_from_host(ctx, 0, nbytes, dtypeId, dimsPtr, ndim)
      if (dimsPtr) Module._free(dimsPtr)
      const buffer = uop ? Module._poly_uop_buffer(ctx, uop) : 0
      const bufferKey = buffer ? Module._poly_buffer_get_key(ctx, buffer) : 0
      if (bufferKey) {
        const bytes = new Uint8Array(typedArray.buffer, typedArray.byteOffset, nbytes).slice()
        Module.__polygradHostBuffers.set(String(bufferKey), bytes)
      }
      return uop
    },
    poly_tensor_from_host_by_id: (ctx, typedArray, nbytes, dtypeId, dims, ndim) => {
      const dimsPtr = (dims && ndim > 0) ? writeInt64Array(Array.from(dims)) : 0
      const tensor = Module._poly_tensor_from_host_by_id(
        ctx, 0, nbytes, dtypeId, dimsPtr, ndim
      )
      if (dimsPtr) Module._free(dimsPtr)
      const root = tensor ? Module._poly_tensor_uop_physical(tensor) : 0
      const buffer = root ? Module._poly_uop_buffer(ctx, root) : 0
      const bufferKey = buffer ? Module._poly_buffer_get_key(ctx, buffer) : 0
      if (bufferKey) {
        const bytes = new Uint8Array(typedArray.buffer, typedArray.byteOffset, nbytes).slice()
        Module.__polygradHostBuffers.set(String(bufferKey), bytes)
      }
      return tensor
    },
    poly_tensor_full_int_by_id: (
      ctx, shape, ndim, value, dtypeId, targetDevice, dtypeExplicit, buffer
    ) => {
      const dimsPtr = writeInt64Array(shape || [])
      try {
        return Module._poly_tensor_full_int_by_id(
          ctx, dimsPtr, ndim, BigInt(value), dtypeId, targetDevice,
          dtypeExplicit ? 1 : 0, buffer ? 1 : 0
        )
      } finally {
        if (dimsPtr) Module._free(dimsPtr)
      }
    },
    poly_tensor_full_float_by_id: (
      ctx, shape, ndim, value, dtypeId, targetDevice, dtypeExplicit, buffer
    ) => {
      const ptr = writeInt64Array(shape || [])
      try { return Module._poly_tensor_full_float_by_id(ctx, ptr, ndim, value, dtypeId, targetDevice, dtypeExplicit ? 1 : 0, buffer ? 1 : 0) }
      finally { Module._free(ptr) }
    },
    poly_tensor_full_uint_by_id: (
      ctx, shape, ndim, value, dtypeId, targetDevice, dtypeExplicit, buffer
    ) => {
      const dimsPtr = writeInt64Array(shape || [])
      try {
        return Module._poly_tensor_full_uint_by_id(
          ctx, dimsPtr, ndim, BigInt(value), dtypeId, targetDevice,
          dtypeExplicit ? 1 : 0, buffer ? 1 : 0
        )
      } finally {
        if (dimsPtr) Module._free(dimsPtr)
      }
    },
    poly_tensor_full_invalid_by_id: (ctx, shape, ndim, dtype, device, buffer) => {
      const ptr = writeInt64Array(shape)
      try { return Module._poly_tensor_full_invalid_by_id(ctx, ptr, ndim, dtype, device, buffer ? 1 : 0) }
      finally { if (ptr) Module._free(ptr) }
    },
    poly_tensor_manual_seed: (ctx, seed) =>
      Module._poly_tensor_manual_seed(ctx, BigInt(seed)),
    poly_tensor_rand_by_id: (ctx, shape, ndim, dtypeId, targetDevice, contiguous) => {
      const dimsPtr = writeInt64Array(shape || [])
      try {
        return Module._poly_tensor_rand_by_id(
          ctx, dimsPtr, ndim, dtypeId, targetDevice, contiguous
        )
      } finally {
        if (dimsPtr) Module._free(dimsPtr)
      }
    },
    poly_tensor_randn_by_id: (ctx, shape, ndim, dtypeId, targetDevice) => {
      const dimsPtr = writeInt64Array(shape || [])
      try {
        return Module._poly_tensor_randn_by_id(ctx, dimsPtr, ndim, dtypeId, targetDevice)
      } finally {
        if (dimsPtr) Module._free(dimsPtr)
      }
    },

    poly_uop_has_buffer_identity: (uop) => !!Module._poly_uop_has_buffer_identity(uop),
    poly_uop_get_buffer_identity: (uop) => Module._poly_uop_get_buffer_identity(uop),
    poly_uop_op: (uop) => Module._poly_uop_op(uop),
    poly_uop_device: (uop) => Module._poly_uop_device(uop),
    poly_uop_device_names: (ctx, uop) => {
      const out = malloc(8)
      if (!out) throw new Error('device metadata allocation failed')
      try {
        const count = Module._poly_uop_device_names(ctx, uop, out, out + 4)
        if (count < 0) throw new Error('poly_uop_device_names failed')
        // The query can grow memory. Reacquire views, then copy borrowed names.
        const names = heap32()[out >>> 2] >>> 0
        const isTuple = heapU8()[out + 4] !== 0
        const values = Array.from({ length: count }, (_, i) =>
          Module.UTF8ToString(heap32()[(names >>> 2) + i] >>> 0))
        return isTuple ? values : count ? values[0] : null
      } finally { Module._free(out) }
    },
    poly_uop_dtype_id: (ctx, uop) => Module._poly_uop_dtype_id(ctx, uop),
    poly_uop_key: (uop) => BigInt(uop || 0),
    poly_uop_n_src: (uop) => Module._poly_uop_n_src(uop || 0),
    poly_uop_call_grad_fxn_key: (uop) => Module._poly_uop_call_grad_fxn_key(uop || 0) >>> 0,
    poly_uop_reachable: (ctx, root, target) =>
      !!Module._poly_uop_reachable(ctx, root || 0, target || 0),
    poly_uop_substitute: (ctx, root, from, to) => {
      const n = Math.min(from.length, to.length)
      if (n <= 0) return root
      const fromPtr = malloc(n * 4)
      const toPtr = malloc(n * 4)
      const h32 = heap32()
      for (let i = 0; i < n; i++) {
        h32[(fromPtr >>> 2) + i] = from[i] || 0
        h32[(toPtr >>> 2) + i] = to[i] || 0
      }
      const out = Module._poly_uop_substitute(ctx, root, fromPtr, toPtr, n)
      Module._free(fromPtr)
      Module._free(toPtr)
      return out
    },
    poly_buffer_get_ptr: (ctx, buf) => Module._poly_buffer_get_ptr(ctx, buf),
    poly_buffer_is_allocated: (ctx, buf) => !!Module._poly_buffer_is_allocated(ctx, buf),
    poly_buffer_get_key: (ctx, buf) => Module._poly_buffer_get_key(ctx, buf),
    poly_device_by_name: (name) => {
      const key = String(name).toLowerCase()
      if (key === 'auto') return AUTO_DEVICE_ID
      return DEVICE_IDS[key] !== undefined ? DEVICE_IDS[key] : coreDeviceId(key)
    },
    poly_device_name: (device) => coreDeviceName(device),
    poly_device_is_host_addressable: (device) =>
      Boolean(Module._poly_device_is_host_addressable(device)),
    poly_tensor_function: (ctx, results, logical, physical, name, allowImplicit, precompile, precompileBackward) => {
      const n = results.length, m = physical.length
      const ptr = malloc((2*n + 2*m) * 4)
      let namePtr = 0
      const logicalPtr = ptr + n*4, physicalPtr = logicalPtr + m*4, outputsPtr = physicalPtr + m*4
      try {
        namePtr = allocString(name)
        heap32().set([...results, ...logical.map(x => x || 0), ...physical, ...Array(n).fill(0)], ptr >>> 2)
        const rc = Module._poly_tensor_function(ctx, ptr, n, logicalPtr, physicalPtr, m,
          namePtr, +allowImplicit, +precompile, +precompileBackward, outputsPtr)
        const outputs = readPtrArray(outputsPtr, n)
        if (rc !== 0) {
          for (const output of outputs) if (output) Module._poly_tensor_release(output)
          throw new Error(rc === -2 ? 'function has implicit buffer(s), but allowImplicit=false' : 'poly_tensor_function failed')
        }
        return outputs
      } finally {
        if (namePtr) Module._free(namePtr)
        Module._free(ptr)
      }
    },
    poly_tensor_custom_kernel: (ctx, body, inputs, gradFxnKey) => {
      const n = inputs.length
      if (n <= 0) return null
      const inputsPtr = malloc(n * 4)
      const outputsPtr = malloc(n * 4)
      const h32 = heap32()
      try {
        for (let i = 0; i < n; i++) h32[(inputsPtr >>> 2) + i] = inputs[i] || 0
        if (Module._poly_tensor_custom_kernel(
          ctx, body, inputsPtr, n, gradFxnKey >>> 0, outputsPtr
        ) !== 0) {
          return null
        }
        /* C graph construction may grow Wasm memory. Reacquire HEAP32 before
         * reading outputs, as the realization and gradient bridges do. */
        return readPtrArray(outputsPtr, n)
      } finally {
        Module._free(inputsPtr)
        Module._free(outputsPtr)
      }
    },
    poly_tensor_empty_uop_name_by_id: (ctx, dtypeId, shape, ndim, device) => {
      if (!Array.isArray(shape) || shape.length !== ndim) {
        throw new RangeError('polygrad: shape length does not match ndim')
      }
      const dimsPtr = writePtrArray(shape || [])
      // Match integer-device factories and to(): public CPU means Wasm here.
      // Preserve named storage paths instead of reducing them to backend IDs.
      const key = String(device).toLowerCase()
      const namePtr = allocString(DEVICE_IDS[key] !== undefined ? coreDeviceName(DEVICE_IDS[key]) : device)
      try {
        return Module._poly_tensor_empty_uop_name_by_id(ctx, dtypeId, dimsPtr, ndim, namePtr)
      } finally {
        Module._free(dimsPtr)
        Module._free(namePtr)
      }
    },
    poly_tensor_create_with_roots: (ctx, logical, physical, role, device) =>
      Module._poly_tensor_create_with_roots(ctx, logical, physical, role, device),
    poly_tensor_create_result_like: (ctx, input, logical, physical, role, device) =>
      Module._poly_tensor_create_result_like(ctx, input, logical || 0, physical, role, device),
    poly_tensor_capture_begin: ctx => Module._poly_tensor_capture_begin(ctx),
    poly_tensor_capture_end: capture => Module._poly_tensor_capture_end(capture),
    poly_tensor_capture_rng: (capture, index) => {
      const ptr = malloc(8)
      if (!ptr) throw new Error('Model capture RNG allocation failed')
      try {
        const device = Module._poly_tensor_capture_rng(capture, index, ptr, ptr+4)
        if (device < 0) return null
        return {device, tensors:[heap32()[ptr>>>2], heap32()[(ptr>>>2)+1]]}
      } finally { Module._free(ptr) }
    },
    poly_tensor_capture_wrap: (capture, states, mutable, outputs) => {
      if (states.length !== mutable.length || states.length >= 65535 || !outputs.length || outputs.length > 65535)
        throw new Error('invalid Model capture arity')
      const size = 8*(states.length+outputs.length)
      const ptr = malloc(Math.max(size,4))
      if (!ptr) throw new Error('Model capture allocation failed')
      try {
        const flags = ptr+4*states.length, source = flags+4*states.length, result = source+4*outputs.length
        heap32().set(states,ptr>>>2); heap32().set(mutable,flags>>>2); heap32().set(outputs,source>>>2)
        if (Module._poly_tensor_capture_wrap(capture,ptr,flags,states.length,source,outputs.length,result) !== 0)
          throw new Error('Model capture requires declared AUX effects and prohibits effectful materialization')
        return Array.from(heap32().subarray(result>>>2,(result>>>2)+outputs.length))
      } finally { Module._free(ptr) }
    },
    poly_tensor_release: (tensor) => Module._poly_tensor_release(tensor),
    poly_uop_retain: (ctx, uop) => Module._poly_uop_retain(ctx, uop),
    poly_uop_release: (ctx, uop) => Module._poly_uop_release(ctx, uop),
    poly_tensor_replace_roots: (ctx, tensor, logical, physical, role, device) =>
      Module._poly_tensor_replace_roots(
        ctx, tensor, logical || 0, physical || 0, role, device
      ),
    poly_tensor_to_device_name: (ctx, tensor, device) => {
      // Preserve the established public CPU -> Wasm execution alias, without
      // reducing named storage devices (DISK paths) to backend-only enums.
      const key = String(device).toLowerCase()
      const ptr = allocString(DEVICE_IDS[key] !== undefined ? coreDeviceName(DEVICE_IDS[key]) : device)
      try { return Module._poly_tensor_to_device_name(ctx, tensor, ptr) }
      finally { Module._free(ptr) }
    },
    poly_tensor_repeat: (ctx, src, repeats) => callWithInt64(Module._poly_tensor_repeat, ctx, src, repeats, repeats.length),
    poly_tensor_stack: (ctx, inputs, dim) => {
      const ptr = writePtrArray(inputs)
      try { return Module._poly_tensor_stack(ctx, ptr, inputs.length, dim) }
      finally { Module._free(ptr) }
    },
    poly_tensor_cat: (ctx, inputs, dim) => {
      const ptr = writePtrArray(inputs)
      try { return Module._poly_tensor_cat(ctx, ptr, inputs.length, dim) }
      finally { Module._free(ptr) }
    },
    poly_tensor_scatter: (ctx, self, dim, index, src, reduce) => {
      const reducePtr = allocString(reduce)
      const result = Module._poly_tensor_scatter(ctx, self, dim, index, src, reducePtr)
      Module._free(reducePtr)
      return result
    },
    poly_tensor_scatter_reduce: (ctx, self, dim, index, src, reduce, includeSelf) => {
      const reducePtr = allocString(reduce)
      const result = Module._poly_tensor_scatter_reduce(
        ctx, self, dim, index, src, reducePtr, includeSelf ? 1 : 0
      )
      Module._free(reducePtr)
      return result
    },
    poly_tensor_einsum: tensorEinsum,
    poly_tensor_einsum_dtype_by_id: tensorEinsum,
    poly_tensor_interpolate: (ctx, tensor, size, nSize, mode, align) => {
      const sp = writeInt64Array(size), mp = allocString(mode)
      try { return Module._poly_tensor_interpolate(ctx, tensor, sp, nSize, mp, align ? 1 : 0) }
      finally { if (sp) Module._free(sp); if (mp) Module._free(mp) }
    },
    poly_tensor_max_unpool2d: (ctx, tensor, indices, kernel, nk, stride, dilation, padding, np, output, no) => {
      const kp = writeInt64Array(kernel), sp = writeInt64Array(stride), dp = writeInt64Array(dilation)
      const pp = writeInt64Array(padding), op = writeInt64Array(output)
      try { return Module._poly_tensor_max_unpool2d(ctx, tensor, indices, kp, nk, sp, dp, pp, np, op, no) }
      finally { for (const ptr of [kp, sp, dp, pp, op]) if (ptr) Module._free(ptr) }
    },
    poly_tensor_conv_transpose2d: (ctx, tensor, weight, bias, groups, stride, dilation, padding, nPadding, outputPadding, nOutputPadding) => {
      const sp = writeInt64Array(stride), dp = writeInt64Array(dilation)
      const pp = writeInt64Array(padding), op = writeInt64Array(outputPadding)
      try { return Module._poly_tensor_conv_transpose2d(ctx, tensor, weight, bias || 0, groups, sp, dp, pp, nPadding, op, nOutputPadding) }
      finally { for (const ptr of [sp, dp, pp, op]) if (ptr) Module._free(ptr) }
    },
    poly_tensor_conv2d: (
      ctx, tensor, weight, bias, groups, stride, dilation, padding, nPadding
    ) => {
      const stridePtr = writeInt64Array(stride)
      const dilationPtr = writeInt64Array(dilation)
      const paddingPtr = writeInt64Array(padding)
      try {
        return Module._poly_tensor_conv2d(
          ctx, tensor, weight, bias || 0, groups, stridePtr, dilationPtr, paddingPtr, nPadding
        )
      } finally {
        if (stridePtr) Module._free(stridePtr)
        if (dilationPtr) Module._free(dilationPtr)
        if (paddingPtr) Module._free(paddingPtr)
      }
    },
    poly_tensor_conv2d_dtype_by_id: (
      ctx, tensor, weight, bias, groups, stride, dilation, padding, nPadding, dtypeId
    ) => {
      const stridePtr = writeInt64Array(stride)
      const dilationPtr = writeInt64Array(dilation)
      const paddingPtr = writeInt64Array(padding)
      try {
        return Module._poly_tensor_conv2d_dtype_by_id(
          ctx, tensor, weight, bias || 0, groups, stridePtr, dilationPtr, paddingPtr, nPadding,
          dtypeId
        )
      } finally {
        if (stridePtr) Module._free(stridePtr)
        if (dilationPtr) Module._free(dilationPtr)
        if (paddingPtr) Module._free(paddingPtr)
      }
    },
    poly_tensor_getitem: (ctx, tensor, kinds, starts, sizes, steps, indices, n) => {
      const ptrs = []
      try {
        ptrs.push(writeI32Array(kinds))
        ptrs.push(writePtrArray(starts))
        ptrs.push(writePtrArray(sizes))
        ptrs.push(writeInt64Array(steps))
        ptrs.push(writePtrArray(indices))
        return Module._poly_tensor_getitem(ctx, tensor, ...ptrs, n)
      } finally { for (const ptr of ptrs) if (ptr) Module._free(ptr) }
    },
    poly_tensor_setitem: (ctx, tensor, kinds, starts, sizes, steps, indices, n, value) => {
      const ptrs = []
      try {
        ptrs.push(writeI32Array(kinds))
        ptrs.push(writePtrArray(starts))
        ptrs.push(writePtrArray(sizes))
        ptrs.push(writeInt64Array(steps))
        ptrs.push(writePtrArray(indices))
        return Module._poly_tensor_setitem(ctx, tensor, ...ptrs, n, value)
      } finally { for (const ptr of ptrs) if (ptr) Module._free(ptr) }
    },
    poly_tensor_logical_policy: (tensor) => Module._poly_tensor_logical_policy(tensor),
    poly_tensor_logical_state: (tensor) => Module._poly_tensor_logical_state(tensor),
    poly_tensor_set_logical_policy: (ctx, tensor, policy) =>
      Module._poly_tensor_set_logical_policy(ctx, tensor, policy),
    poly_tensor_device: (tensor) => Module._poly_tensor_device(tensor),
    poly_set_frontend_buffer_release: (fn) => {
      Module.__polygradFrontendBufferRelease = fn
      if (!Module.__polygradFrontendBufferReleasePtr) {
        Module.__polygradFrontendBufferReleasePtr = Module.addFunction((bufferKey) => {
          if (Module.__polygradFrontendBufferRelease) {
            Module.__polygradFrontendBufferRelease(bufferKey)
          }
        }, 'vi')
      }
      Module._poly_set_frontend_buffer_release(Module.__polygradFrontendBufferReleasePtr)
    },
    poly_ctx_set_frontend_buffer_release: (ctx, fn) => {
      Module.__polygradFrontendBufferRelease = fn
      if (!Module.__polygradFrontendBufferReleasePtr) {
        Module.__polygradFrontendBufferReleasePtr = Module.addFunction((bufferKey) => {
          if (Module.__polygradFrontendBufferRelease) {
            Module.__polygradFrontendBufferRelease(bufferKey)
          }
        }, 'vi')
      }
      Module._poly_ctx_set_frontend_buffer_release(ctx, Module.__polygradFrontendBufferReleasePtr)
    },

    // Batched raw-UOp/tensor realize helpers.
    poly_realize_uops: realizeUopsSync,
    poly_realize_uops_async: realizeUopsAsync,
    poly_realize_tensors: realizeTensorsSync,
    poly_realize_tensors_async: realizeTensorsAsync,

    poly_jit_new: (ctx) => Module._poly_jit_new(ctx),
    poly_jit_free: (jit) => Module._poly_jit_free(jit),
    poly_jit_set_prune: (jit, prune) => Module._poly_jit_set_prune(jit, Boolean(prune)),
    poly_jit_set_strict_shapes: (jit, strict) => Module._poly_jit_set_strict_shapes(jit, Boolean(strict)),
    poly_jit_begin_capture: (jit, tensors) => {
      const ptr = writePtrArray(tensors)
      try {
        return Module._poly_jit_begin_capture(jit, ptr, tensors.length)
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_jit_end_capture: jitEndCaptureSync,
    poly_jit_end_capture_async: jitEndCaptureAsync,
    poly_jit_cancel_capture: (jit) => Module._poly_jit_cancel_capture(jit),
    poly_jit_is_captured: (jit) => Boolean(Module._poly_jit_is_captured(jit)),
    poly_jit_schedule_count: (jit) => Module._poly_jit_schedule_count(jit),
    poly_jit_run: jitRunSync,
    poly_jit_run_async: jitRunAsync,
    poly_jit_prepare_inputs: jitPrepareInputsSync,
    poly_jit_prepare_inputs_async: jitPrepareInputsAsync,

    poly_optim_build_step: (ctx, cfg, lr, params, grads, mTensors, vTensors, bc1, bc2) => {
      const n = params.length
      const count = cfg && cfg.fused ? 1 : n
      if (grads.length !== n || (mTensors && mTensors.length !== count) ||
          (vTensors && vTensors.length !== count)) throw new Error('invalid optimizer array length')
      const cfgPtr = writeOptimConfig(cfg || {})
      const paramsPtr = writePtrArray(params)
      const gradsPtr = writePtrArray(grads)
      const mPtr = writePtrArray(mTensors)
      const vPtr = writePtrArray(vTensors)
      let outPtr = 0
      try {
        /* src/nn/optim.c owns the optimizer math. JS only marshals PolyTensor*
         * arrays and receives the tensors whose AFTER/STORE effects must be
         * realized together. */
        const needed = Module._poly_optim_build_step_ex(
          ctx, +!!(cfg && cfg.fused), cfgPtr, lr, paramsPtr, gradsPtr, n, mPtr, vPtr, bc1 || 0, bc2 || 0, 0, 0
        )
        if (needed < 0) return null
        outPtr = malloc(Math.max(1, needed) * 4)
        const rc = Module._poly_optim_build_step_ex(
          ctx, +!!(cfg && cfg.fused), cfgPtr, lr, paramsPtr, gradsPtr, n, mPtr, vPtr,
          bc1 || 0, bc2 || 0, outPtr, needed
        )
        if (rc < 0) return null
        return readPtrArray(outPtr, rc)
      } finally {
        if (outPtr) Module._free(outPtr)
        if (vPtr) Module._free(vPtr)
        if (mPtr) Module._free(mPtr)
        if (gradsPtr) Module._free(gradsPtr)
        if (paramsPtr) Module._free(paramsPtr)
        Module._free(cfgPtr)
      }
    },

    // Backend-aware readback helpers.
    poly_buffer_read: bufferReadSync,
    poly_buffer_read_async: bufferReadAsync,
    poly_buffer_ensure_allocated: (ctx, buf, device) => {
      if (Module._poly_buffer_ensure_allocated(ctx, buf, device) !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_buffer_ensure_allocated failed')
    },
    poly_buffer_ensure_device_allocated: (ctx, buf, device) => {
      if (deviceName === 'webgpu' && device === DEVICE_IDS.webgpu &&
          !(Module.__polygradWebGpuState && Module.__polygradWebGpuState.device)) return
      const rc = Module._poly_buffer_ensure_device_allocated(ctx, buf, device)
      if (rc !== 0) {
        throw new Error('poly_buffer_ensure_device_allocated failed (rc=' + rc + ')')
      }
    },
    poly_buffer_write: (ctx, buf, src) => {
      let bytes
      if (src instanceof Uint8Array) {
        bytes = src
      } else if (ArrayBuffer.isView(src)) {
        bytes = new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
      } else if (src instanceof ArrayBuffer) {
        bytes = new Uint8Array(src)
      } else {
        throw new TypeError('poly_buffer_write expects a TypedArray or ArrayBuffer')
      }
      const nbytes = bytes.byteLength
      const useFrontendHostKey = deviceName === 'webgpu' &&
        !(Module.__polygradWebGpuState && Module.__polygradWebGpuState.device)
      if (useFrontendHostKey) {
        // This is a complete HOST snapshot, not a write into Wasm storage
        // followed by its replacement. Prepare bytes before C publication;
        // failed attachment must leave the previous C/JS binding untouched.
        const [, itemsize] = storageInfo(Module._poly_uop_dtype_id(ctx, buf))
        const expected = Number(Module._poly_uop_numel(ctx, buf)) * itemsize
        if (!nbytes || !Number.isSafeInteger(expected) || nbytes !== expected)
          throw new Error('poly_buffer_write requires a complete host snapshot')
        const frontendBytes = bytes.slice()
        const rc = Module._poly_buffer_set(ctx, buf, 0, nbytes, HOST_DEVICE_ID)
        if (rc !== 0) throw new Error('poly_buffer_set failed (rc=' + rc + ')')
        const bufferKey = Module._poly_buffer_get_key(ctx, buf)
        if (!bufferKey) throw new Error('poly_buffer_set did not create a frontend host key')
        Module.__polygradHostBuffers.set(String(bufferKey), frontendBytes)
        return
      }
      const ptr = nbytes ? malloc(nbytes) : 0
      if (nbytes && !ptr) throw new Error('poly_buffer_write allocation failed')
      try {
        if (nbytes) heapU8().set(bytes, ptr)
        const rc = Module._poly_buffer_write(ctx, buf, ptr, nbytes)
        if (rc !== 0) throw diagnosticError(copyContextDiagnostic(ctx), 'poly_buffer_write failed (rc=' + rc + ')')
      } finally {
        if (ptr) Module._free(ptr)
      }
    },
    poly_ctx_collect: (ctx) => Module._poly_ctx_collect(ctx),
    poly_schedule_cache_clear: (ctx) => Module._poly_schedule_cache_clear(ctx),
    poly_ctx_stats: readCtxStats,
    poly_ctx_reset_counters: (ctx) => Module._poly_ctx_reset_counters(ctx),
    poly_tensor_prepare_parameters: (ctx, params) => {
      const ptr = writePtrArray(params)
      try { return Module._poly_tensor_prepare_parameters(ctx, ptr, params.length) }
      finally { Module._free(ptr) }
    },
    poly_tensor_gradient_targets: (ctx, loss, candidates) => {
      const n = candidates.length
      if (!n) return new Uint8Array()
      // Borrowed wasm32 handles followed by one selection byte per wrapper.
      const ptr = n <= 0xffffffff / 5 && malloc(n * 5)
      if (!ptr) throw new Error('gradient target allocation failed')
      try {
        heap32().set(candidates, ptr >>> 2)
        const selected = ptr + n * 4
        if (Module._poly_tensor_gradient_targets(ctx, loss, ptr, n, selected))
          throw new Error('gradient target discovery failed')
        return heapU8().slice(selected, selected + n)
      } finally { Module._free(ptr) }
    },
    poly_uop_grad_many: (ctx, loss, initialGrad, targets) => {
      const n = targets.length
      const wrtsPtr = malloc(n * 4)
      const outPtr = malloc(n * 4)
      const presentPtr = malloc(n)
      const h32 = heap32()
      const u8 = heapU8()
      for (let i = 0; i < n; i++) {
        h32[(wrtsPtr >>> 2) + i] = targets[i] || 0
        h32[(outPtr >>> 2) + i] = 0
        u8[presentPtr + i] = 0
      }
      /* Match tinygrad's single gradient pass over all live targets. The
       * pointer arrays are wasm32 handles, so each slot is 4 bytes. */
      const rc = Module._poly_uop_grad_many_ex(
        ctx, loss || 0, initialGrad || 0, wrtsPtr, n, outPtr, presentPtr
      )
      if (rc !== 0) {
        Module._free(wrtsPtr)
        Module._free(outPtr)
        Module._free(presentPtr)
        return null
      }
      /* Any C call may grow Emscripten memory. Reacquire the heap views before
       * reading result pointers, just as the realization bridges above do. */
      const h32b = heap32()
      const u8b = heapU8()
      const grads = new Array(n)
      const present = new Array(n)
      for (let i = 0; i < n; i++) {
        grads[i] = h32b[(outPtr >>> 2) + i]
        present[i] = u8b[presentPtr + i] !== 0
      }
      Module._free(wrtsPtr)
      Module._free(outPtr)
      Module._free(presentPtr)
      return { grads, present }
    },
    poly_uop_ndim: (ctx, uop) => Module._poly_uop_ndim(ctx, uop),
    poly_uop_max_shape_dims: readUopShape,

    // Shape-taking ops
    poly_uop_reshape: (ctx, uop, shape, len) => callWithInt64(cwrapReshape, ctx, uop, shape, len),
    poly_uop_expand: (ctx, uop, shape, len) => callWithInt64(cwrapExpand, ctx, uop, shape, len),
    poly_uop_permute: (ctx, uop, order, len) => callWithInt64(cwrapPermute, ctx, uop, order, len),
    poly_uop_flip: (ctx, uop, axes, len) => callWithInt64(cwrapFlip, ctx, uop, axes, len),

    poly_uop_shrink: (ctx, uop, flat, npairs) => {
      const ptr = writeInt64Array(flat)
      const result = cwrapShrink(ctx, uop, ptr, npairs)
      Module._free(ptr)
      return result
    },

    poly_uop_shrink_symbolic: (ctx, uop, starts, sizes, ndim) => {
      const n = Number(ndim)
      const startsPtr = malloc(n * 4)
      const sizesPtr = malloc(n * 4)
      const h32 = heap32()
      for (let i = 0; i < n; i++) {
        h32[(startsPtr >>> 2) + i] = starts[i] || 0
        h32[(sizesPtr >>> 2) + i] = sizes[i] || 0
      }
      const result = Module._poly_uop_shrink_symbolic(ctx, uop, startsPtr, sizesPtr, n)
      Module._free(startsPtr)
      Module._free(sizesPtr)
      return result
    },

    poly_uop_pad: (ctx, uop, flat, npairs) => {
      const ptr = writeInt64Array(flat)
      const result = cwrapPad(ctx, uop, ptr, npairs)
      Module._free(ptr)
      return result
    },

    poly_uop_pad_value: (ctx, uop, flat, npairs, value) => {
      const ptr = writeInt64Array(flat)
      const result = Module._poly_uop_pad_value(ctx, uop, ptr, npairs, value)
      Module._free(ptr)
      return result
    },

    poly_uop_pool: (ctx, uop, k, nk, stride, dilation) => {
      const kPtr = writeInt64Array(k)
      const stridePtr = writeInt64Array(stride)
      const dilationPtr = writeInt64Array(dilation)
      const result = Module._poly_uop_pool(ctx, uop, kPtr, nk, stridePtr, dilationPtr)
      Module._free(kPtr)
      Module._free(stridePtr)
      Module._free(dilationPtr)
      return result
    },

    poly_uop_max_pool2d: (ctx, x, k, nk, stride, dilation, padding, npadding) => {
      const kPtr = writeInt64Array(k)
      const stridePtr = writeInt64Array(stride)
      const dilationPtr = writeInt64Array(dilation)
      const paddingPtr = writeInt64Array(padding)
      const result = Module._poly_uop_max_pool2d(
        ctx, x, kPtr, nk, stridePtr, dilationPtr, paddingPtr, npadding
      )
      Module._free(kPtr)
      Module._free(stridePtr)
      Module._free(dilationPtr)
      Module._free(paddingPtr)
      return result
    },

    poly_uop_conv2d: (ctx, x, weight, bias, groups, stride, dilation, padding, npadding) => {
      const stridePtr = writeInt64Array(stride)
      const dilationPtr = writeInt64Array(dilation)
      const paddingPtr = writeInt64Array(padding)
      const result = Module._poly_uop_conv2d(
        ctx, x, weight, bias || 0, groups, stridePtr, dilationPtr, paddingPtr, npadding
      )
      Module._free(stridePtr)
      Module._free(dilationPtr)
      Module._free(paddingPtr)
      return result
    },

    poly_uop_batchnorm: (ctx, x, weight, bias, mean, invstd, axes, naxes) => {
      const axesPtr = writeInt64Array(axes)
      const result = Module._poly_uop_batchnorm(
        ctx, x, weight || 0, bias || 0, mean, invstd, axesPtr, naxes
      )
      Module._free(axesPtr)
      return result
    },

    poly_uop_reduce_axis: (ctx, op, uop, axes, naxes) => {
      if (axes.length <= 8) {
        return Module._poly_uop_reduce_axis(ctx, op, uop, writeInt64Scratch(axes), naxes)
      }
      const ptr = writeInt64Array(axes)
      const result = Module._poly_uop_reduce_axis(ctx, op, uop, ptr, naxes)
      Module._free(ptr)
      return result
    },

    // Shape-on-UOp: C computes shapes internally, JS passes bare UOp pointers.
    poly_uop_qr: (ctx, uop) => callUopPair(Module._poly_uop_qr, [ctx, uop], 'poly_uop_qr'),
    poly_uop_qr_ex: (ctx, uop, mode) => callUopPair(Module._poly_uop_qr_ex, [ctx, uop, mode], 'poly_uop_qr_ex'),
    poly_uop_scatter: (ctx, self, dim, index, src, reduce) => {
      const reducePtr = allocString(reduce || '')
      const result = Module._poly_uop_scatter(ctx, self, dim, index, src, reducePtr)
      Module._free(reducePtr)
      return result
    },
    poly_uop_scatter_reduce: (ctx, self, dim, index, src, reduce, includeSelf) => {
      const reducePtr = allocString(reduce)
      const result = Module._poly_uop_scatter_reduce(ctx, self, dim, index, src, reducePtr, includeSelf ? 1 : 0)
      Module._free(reducePtr)
      return result
    },
    poly_uop_sort: (ctx, uop, dim, descending) =>
      callUopPair(Module._poly_uop_sort, [ctx, uop, dim, descending ? 1 : 0], 'poly_uop_sort'),
    poly_uop_topk: (ctx, uop, k, dim, largest, sorted) =>
      callUopPair(
        Module._poly_uop_topk,
        [ctx, uop, BigInt(k), dim, largest ? 1 : 0, sorted ? 1 : 0],
        'poly_uop_topk'
      ),

    poly_uop_einsum: (ctx, formula, operands) => {
      const n = operands.length
      const tensorPtrs = malloc(n * 4)
      for (let i = 0; i < n; i++) {
        heap32()[(tensorPtrs >>> 2) + i] = operands[i]._uop
      }
      const formulaPtr = allocString(formula)
      const result = Module._poly_uop_einsum(ctx, formulaPtr, tensorPtrs, n)
      Module._free(formulaPtr)
      Module._free(tensorPtrs)
      return { uop: result, shape: readUopShape(ctx, result) }
    },

    poly_uop_rearrange: (ctx, formula, uop, shape, kwargs) => {
      const names = Object.keys(kwargs)
      const values = names.map(k => kwargs[k])
      const n = names.length
      const formulaPtr = allocString(formula)
      let namesPtr = 0
      let valuesPtr = 0
      if (n > 0) {
        namesPtr = allocString(names.join(' '))
        valuesPtr = writeInt64Array(values)
      }
      const result = Module._poly_uop_rearrange(ctx, formulaPtr, uop, namesPtr, valuesPtr, n)
      Module._free(formulaPtr)
      if (namesPtr) Module._free(namesPtr)
      if (valuesPtr) Module._free(valuesPtr)
      return { uop: result, shape: readUopShape(ctx, result) }
    },
    poly_tensor_rearrange: (ctx, formula, tensor, kwargs) => {
      const names = Object.keys(kwargs)
      const values = names.map(k => kwargs[k])
      const n = names.length
      const formulaPtr = allocString(formula)
      let namesPtr = 0
      let valuesPtr = 0
      if (n > 0) {
        namesPtr = allocString(names.join(' '))
        valuesPtr = writeInt64Array(values)
      }
      const result = Module._poly_tensor_rearrange(
        ctx, formulaPtr, tensor, namesPtr, valuesPtr, n
      )
      Module._free(formulaPtr)
      if (namesPtr) Module._free(namesPtr)
      if (valuesPtr) Module._free(valuesPtr)
      return result
    },

    // Composed elementwise ops
    poly_uop_rand: (ctx, shape, ndim, seed) => {
      const shPtr = writeInt64Array(shape)
      const result = Module._poly_uop_rand(ctx, shPtr, ndim, BigInt(seed))
      Module._free(shPtr)
      return result
    },
    poly_uop_randn: (ctx, shape, ndim, seed) => {
      const shPtr = writeInt64Array(shape)
      const result = Module._poly_uop_randn(ctx, shPtr, ndim, BigInt(seed))
      Module._free(shPtr)
      return result
    },
    poly_uop_full: Module._poly_uop_full,
    // Shape-on-UOp: C reads shape from UOp internally.
    poly_abi_version: Module._poly_abi_version,
    poly_op_count: Module._poly_op_count
  }

  // No C owner is published until context and scratch allocation both succeed.
  const ctx = ffi.poly_ctx_new()
  if (!ctx) throw new Error('polygrad: poly_ctx_new failed; check POLY_LOGICAL, DEFAULT_FLOAT/INT and allocations')
  try {
    if (Module._poly_ctx_set_preferred_device) Module._poly_ctx_set_preferred_device(ctx, deviceId)
    _scratchLenPtr = malloc(4)
    _scratchNumelPtr = malloc(8)
    _scratchAxisPtr = malloc(64) // 8 dims * 8 bytes
    _scratchOutShapePtr = malloc(64)
    _scratchOutNdimPtr = malloc(4)
    if (!_scratchLenPtr || !_scratchNumelPtr || !_scratchAxisPtr || !_scratchOutShapePtr || !_scratchOutNdimPtr) {
      throw new Error('Wasm scratch allocation failed')
    }
  } catch (error) {
    try { ffi.poly_ctx_destroy(ctx) } finally { freeScratch() }
    throw error
  }
  if (deviceName === 'webgpu') Module.__polygradWebGpuPolicy = webgpuSubmissionPolicy

  /* WebGPU startup is asynchronous, while Model construction is graph and
   * package construction and remains synchronous. Keep set_device's real bulk
   * migration semantics: defer only the call, then run it exactly once after
   * the async device exists and before the first device-facing operation. */
  const pendingModelDevices = new Set()
  function configureModelDevice(inst) {
    if (!inst) return null
    if (deviceName === 'webgpu') {
      pendingModelDevices.add(inst)
      return inst
    }
    if (Module._poly_model_set_device(inst, deviceId) !== 0) {
      Module._poly_model_free(inst)
      throw new Error('polygrad: set_device failed for device ' + deviceName)
    }
    return inst
  }

  async function ensureModelDevice(inst) {
    if (!inst || !pendingModelDevices.has(inst)) return
    await ensureWebGPU()
    if (await callDevice('poly_model_set_device', [inst, deviceId]) !== 0) {
      throw new Error('polygrad: set_device failed for device ' + deviceName)
    }
    pendingModelDevices.delete(inst)
  }

  // --- Model API ---
  const transformer = {
    available(inst) { return Boolean(Module._poly_transformer_available(inst)) },
    fromModel(inst) {
      const error = malloc(DIAGNOSTIC_SIZE)
      try {
        const result = Module._poly_transformer_from_model(inst, error)
        if (!result) throw diagnosticError(readDiagnostic(heapU8(), error), 'Transformer adoption failed')
        return result
      } finally { Module._free(error) }
    },
    free(handle) {
      pendingModelDevices.delete(Module._poly_transformer_model(handle))
      Module._poly_transformer_free(handle)
    },
    lastError(handle) {
      Module._poly_transformer_error_copy(handle, _diagnosticPtr, DIAGNOSTIC_SIZE)
      return readDiagnostic(heapU8(), _diagnosticPtr)
    },
    decodePosition(instPtr) { return Module._poly_transformer_position(instPtr) },
    rewind(instPtr, position) { return Module._poly_transformer_rewind(instPtr, position) },
    start(handle, tokens) {
      const input = allocBytes(new Uint8Array(tokens.buffer, tokens.byteOffset, tokens.byteLength))
      try {
        if (deviceName === 'webgpu' && Module.ccall)
          return ensureModelDevice(Module._poly_transformer_model(handle))
            .then(() => callDevice('poly_transformer_start', [handle, input, tokens.length])).finally(() => Module._free(input))
        const rc = Module._poly_transformer_start(handle, input, tokens.length)
        Module._free(input)
        return rc
      } catch (error) { Module._free(input); throw error }
    },
    next(handle, temperature) {
      const output = malloc(4)
      const read = status => ({status, token:heap32()[output >>> 2]})
      try {
        if (deviceName === 'webgpu' && Module.ccall)
          return ensureModelDevice(Module._poly_transformer_model(handle))
            .then(() => callDevice('poly_transformer_next', [handle, temperature, output])).then(read).finally(() => Module._free(output))
        const result = read(Module._poly_transformer_next(handle, temperature, output))
        Module._free(output)
        return result
      } catch (error) { Module._free(output); throw error }
    },
    appendTokens(instPtr, tokens, reuse = false) {
      const operation = reuse ? 'poly_transformer_prefill' : 'poly_transformer_append'
      const g = instPtr
      const vocab = Module._poly_transformer_vocab(g)
      if (vocab <= 0) throw new Error('Model has no checked decoder entrypoints')
      let input = 0, output = 0
      const cleanup = () => { Module._free(input); Module._free(output) }
      const read = rc => rc === 0 ? heapF32().slice(output >>> 2, (output >>> 2) + vocab) : null
      try {
        input = malloc(tokens.byteLength || 4)
        output = malloc(vocab * 4)
        heap32().set(tokens, input >>> 2)
        const args = [g, input, tokens.length, output, vocab]
        if (deviceName === 'webgpu' && Module.ccall) {
          return ensureModelDevice(Module._poly_transformer_model(instPtr)).then(() => callDevice(operation, args)).then(read).finally(cleanup)
        }
        const call = reuse ? Module._poly_transformer_prefill : Module._poly_transformer_append
        const result = read(call(...args))
        cleanup()
        return result
      } catch (error) { cleanup(); throw error }
    },
  }

  const model = {
    fromIR(irBytes, weightsBytes) {
      const irPtr = allocBytes(irBytes)
      let weightsPtr = 0
      let weightsLen = 0
      if (weightsBytes && weightsBytes.length > 0) {
        weightsPtr = allocBytes(weightsBytes)
        weightsLen = weightsBytes.length
      }
      // Preserve synchronous host staging; WebGPU placement stays deferred.
      const inst = Module._poly_model_from_ir_into(ctx, irPtr, irBytes.length, weightsPtr,
        weightsLen, deviceName === 'webgpu' ? DEVICE_IDS.interp : deviceId, _diagnosticPtr)
      const error = inst ? null : diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'IR import failed')
      Module._free(irPtr)
      if (weightsPtr) Module._free(weightsPtr)
      if (error) throw error
      return configureModelDevice(inst)
    },

    fromProgram(programBytes, weightsBytes) {
      const programPtr = allocBytes(programBytes)
      let weightsPtr = 0
      let weightsLen = 0
      if (weightsBytes && weightsBytes.length > 0) {
        weightsPtr = allocBytes(weightsBytes)
        weightsLen = weightsBytes.length
      }
      const inst = Module._poly_model_from_program(
        programPtr, programBytes.length, weightsPtr, weightsLen, _diagnosticPtr)
      const error = inst ? null : diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'program import failed')
      Module._free(programPtr)
      if (weightsPtr) Module._free(weightsPtr)
      if (error) throw error
      return inst
    },

    async fromProgramAsync(programBytes, weightsBytes) {
      if (deviceName !== 'webgpu') return this.fromProgram(programBytes, weightsBytes)
      await ensureWebGPU()
      const programPtr = allocBytes(programBytes)
      let weightsPtr = 0
      try {
        if (weightsBytes && weightsBytes.length) weightsPtr = allocBytes(weightsBytes)
        const inst = await callDevice('poly_model_from_program', [programPtr, programBytes.length, weightsPtr, weightsPtr ? weightsBytes.length : 0, _diagnosticPtr])
        if (!inst) throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'program import failed')
        return inst
      } finally {
        Module._free(programPtr)
        if (weightsPtr) Module._free(weightsPtr)
      }
    },

    lastError(inst) {
      Module._poly_model_error_copy(inst, _diagnosticPtr, DIAGNOSTIC_SIZE)
      return readDiagnostic(heapU8(), _diagnosticPtr)
    },

    typeName(index) { return readCString(Module._poly_model_type_name(index)) || null },
    typeCapabilities(index) { return Module._poly_model_type_capabilities(index) },

    async fromConfigAsync(ctxPtr, json, family) {
      if (deviceName === 'webgpu') await ensureWebGPU()
      return this.fromConfig(ctxPtr, json, family, deviceName === 'webgpu')
    },

    fromConfig(ctxPtr, json, family, async = false) {
      const bytes = new TextEncoder().encode(json)
      if (bytes.length > 1048576) throw new Error('configuration exceeds 1048576 JSON bytes')
      const ptr = allocBytes(bytes)
      const familyPtr = family ? allocBytes(new TextEncoder().encode(family + '\0')) : 0
      // Shared diagnostic size/layout comes from the C binding generator.
      const err = malloc(DIAGNOSTIC_SIZE)
      const cleanup = () => { if (ptr) Module._free(ptr); if (familyPtr) Module._free(familyPtr); if (err) Module._free(err) }
      if (!ptr || !err || (family && !familyPtr)) {
        cleanup()
        throw new Error('configuration allocation failed')
      }
      const finish = model => {
        if (!model) throw diagnosticError(readDiagnostic(heapU8(), err), 'Model construction failed')
        return async ? model : configureModelDevice(model)
      }
      // Synchronous construction prepares host state; existing deferred placement
      // applies it before WebGPU execution. Async construction may initialize there.
      const target = deviceName === 'webgpu' && !async ? DEVICE_IDS.interp : deviceId
      if (async) {
        try {
          return callDevice('poly_model_from_config', [ctxPtr, familyPtr, ptr, bytes.length, target, err]).then(finish).finally(cleanup)
        } catch (error) { cleanup(); throw error }
      }
      try { return finish(Module._poly_model_from_config(ctxPtr, familyPtr, ptr, bytes.length, target, err)) }
      finally { cleanup() }
    },

    free(instPtr) {
      pendingModelDevices.delete(instPtr)
      Module._poly_model_free(instPtr)
    },
    paramCount(instPtr) { return Module._poly_model_param_count(instPtr) },
    paramName(instPtr, i) { return readCString(Module._poly_model_param_name(instPtr, i)) },
    paramShape(instPtr, i) {
      const ndim = Module._poly_model_param_shape(instPtr, i, _scratchOutShapePtr, 8)
      return readShapeFromPtr(_scratchOutShapePtr, ndim)
    },
    paramData(instPtr, i) {
      const name = this.paramName(instPtr, i)
      for (let j = 0; name && j < this.bufCount(instPtr); j++)
        if (this.bufName(instPtr, j) === name) return this.bufData(instPtr, j)
      return null
    },
    paramDtypeId(instPtr, i) { return Module._poly_model_param_dtype_id(instPtr, i) },
    paramTrainable(instPtr, i) {
      return Boolean(Module._poly_model_param_trainable(instPtr, i))
    },
    setParamTrainable(instPtr, i, trainable) {
      return Module._poly_model_set_param_trainable(instPtr, i, Boolean(trainable))
    },
    bufCount(instPtr) { return Module._poly_model_buf_count(instPtr) },
    bufName(instPtr, i) { return readCString(Module._poly_model_buf_name(instPtr, i)) },
    bufRole(instPtr, i) { return Module._poly_model_buf_role(instPtr, i) },
    bufTrainable(instPtr, i) {
      return Boolean(Module._poly_model_buf_trainable(instPtr, i))
    },
    setBufTrainable(instPtr, i, trainable) {
      return Module._poly_model_set_buf_trainable(instPtr, i, Boolean(trainable))
    },
    bufShape(instPtr, i) {
      const ndim = Module._poly_model_buf_shape(instPtr, i, _scratchOutShapePtr, 8)
      return readShapeFromPtr(_scratchOutShapePtr, ndim)
    },
    bufCurrentShape(instPtr, i) {
      const ndim = Module._poly_model_buf_current_shape(instPtr, i, _scratchOutShapePtr, 8)
      if (ndim < 0) throw new Error('polygrad: invalid buffer index')
      return readShapeFromPtr(_scratchOutShapePtr, ndim)
    },
    bufShapeBounds(instPtr, i) {
      const ptr = malloc(128)
      if (!ptr) throw new Error('polygrad: shape query allocation failed')
      try {
        const ndim = Module._poly_model_buf_shape_bounds(instPtr, i, ptr, ptr + 64, 8)
        if (ndim < 0) throw new Error('polygrad: invalid buffer index')
        const lower = readShapeFromPtr(ptr, ndim), upper = readShapeFromPtr(ptr + 64, ndim)
        return lower.map((lo, d) => [lo, upper[d]])
      } finally { Module._free(ptr) }
    },
    bufData(instPtr, i) {
      const run = () => {
        const dtypeId = this.bufDtypeId(instPtr, i)
        const [AT, itemsize] = storageInfo(dtypeId)
        const numel = shapeNumel(this.bufCurrentShape(instPtr, i))
        const nbytes = numel * itemsize
        if (!nbytes) return new AT(0)
        const dst = malloc(nbytes)
        if (!dst) throw new Error('polygrad: buffer read allocation failed')
        const read = rc => {
          if (rc !== 0) throw diagnosticError(this.lastError(instPtr), 'polygrad: buffer read failed')
          return copyModelStorage(dst, numel, dtypeId)
        }
        if (deviceName === 'webgpu' && Module.ccall)
          return callDevice('poly_model_read_buf', [instPtr, i, dst, nbytes]).then(read).finally(() => Module._free(dst))
        try { return read(Module._poly_model_read_buf(instPtr, i, dst, nbytes)) }
        finally { Module._free(dst) }
      }
      return deviceName === 'webgpu' ? ensureModelDevice(instPtr).then(run) : run()
    },
    bufDataMany(instPtr, indices) {
      const run = () => {
        const n = indices.length
        if (!n) return []
        // One allocation owns descriptors and aligned output storage across the
        // device wait. No heap view or Model buffer pointer survives that wait.
        let bytes = Math.ceil(n * 12 / 8) * 8
        const specs = indices.map(index => {
          const dtypeId = this.bufDtypeId(instPtr, index)
          const [, itemsize] = storageInfo(dtypeId)
          const numel = shapeNumel(this.bufCurrentShape(instPtr, index)), offset = bytes
          const size = numel * itemsize
          bytes += Math.ceil(size / 8) * 8
          return {index, dtypeId, numel, size, offset}
        })
        if (!Number.isSafeInteger(bytes) || bytes > 0xffffffff) throw new Error('polygrad: output read size overflow')
        const ptr = malloc(bytes)
        if (!ptr) throw new Error('polygrad: output read allocation failed')
        const finish = rc => {
          if (rc !== 0) throw diagnosticError(this.lastError(instPtr), 'polygrad: output read failed (rc=' + rc + ')')
          return specs.map(s => copyModelStorage(ptr + s.offset, s.numel, s.dtypeId))
        }
        try {
          const heap = heap32()
          specs.forEach((s, i) => {
            heap[(ptr >>> 2) + i] = s.index
            heap[(ptr >>> 2) + n + i] = ptr + s.offset
            heap[(ptr >>> 2) + n * 2 + i] = s.size
          })
          const args = [instPtr, ptr, ptr + n * 4, ptr + n * 8, n]
          if (deviceName === 'webgpu')
            return callDevice('poly_model_read_bufs', args).then(finish).finally(() => Module._free(ptr))
          const result = finish(Module._poly_model_read_bufs(...args))
          Module._free(ptr)
          return result
        } catch (error) { Module._free(ptr); throw error }
      }
      return deviceName === 'webgpu' ? ensureModelDevice(instPtr).then(run) : run()
    },
    writeBuf(instPtr, i, array) {
      const [AT, itemsize] = storageInfo(this.bufDtypeId(instPtr, i))
      const nbytes = shapeNumel(this.bufShape(instPtr, i)) * itemsize
      if (!(array instanceof AT) || array.byteLength !== nbytes)
        throw new TypeError('polygrad: buffer write requires exact storage dtype and extent')
      const run = () => {
        const ptr = allocBytes(new Uint8Array(array.buffer, array.byteOffset, array.byteLength))
        if (nbytes && !ptr) throw new Error('polygrad: buffer write allocation failed')
        if (deviceName === 'webgpu' && Module.ccall)
          return callDevice('poly_model_write_buf', [instPtr, i, ptr, nbytes]).finally(() => Module._free(ptr))
        try { return Module._poly_model_write_buf(instPtr, i, ptr, nbytes) }
        finally { Module._free(ptr) }
      }
      return deviceName === 'webgpu' ? ensureModelDevice(instPtr).then(run) : run()
    },
    bufDtypeId(instPtr, i) { return Module._poly_model_buf_dtype_id(instPtr, i) },
    exportWeights(instPtr, flags) {
      const exportFlags = flags == null ? 3 : flags
      if (deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(() => {
          return callDevice('poly_model_export_weights_ex', [instPtr, _scratchLenPtr, exportFlags]).then(bytesPtr => {
            if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
            const len = heap32()[_scratchLenPtr >>> 2]
            const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
            Module._free(bytesPtr)
            return bytes
          })
        })
      }
      const bytesPtr = Module._poly_model_export_weights_ex(instPtr, _scratchLenPtr, exportFlags)
      if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
      const len = heap32()[_scratchLenPtr >>> 2]
      const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
      Module._free(bytesPtr)
      return bytes
    },
    importWeights(instPtr, bytes) {
      if (deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(async () => {
          const bytesPtr = allocBytes(bytes)
          try { return await callDevice('poly_model_import_weights', [instPtr, bytesPtr, bytes.length]) }
          finally { Module._free(bytesPtr) }
        })
      }
      const bytesPtr = allocBytes(bytes)
      try { return Module._poly_model_import_weights(instPtr, bytesPtr, bytes.length) }
      finally { Module._free(bytesPtr) }
    },
    exportIR(instPtr) {
      const bytesPtr = Module._poly_model_export_ir(instPtr, _scratchLenPtr)
      if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
      const len = heap32()[_scratchLenPtr >>> 2]
      const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
      Module._free(bytesPtr)
      return bytes
    },
    exportProgram(instPtr) {
      if (deviceName === 'webgpu') {
        return ensureModelDevice(instPtr).then(() => {
          const bytesPtr = Module._poly_model_export_program(instPtr, _scratchLenPtr)
          if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
          const len = heap32()[_scratchLenPtr >>> 2]
          const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
          Module._free(bytesPtr)
          return bytes
        })
      }
      const bytesPtr = Module._poly_model_export_program(instPtr, _scratchLenPtr)
      if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
      const len = heap32()[_scratchLenPtr >>> 2]
      const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
      Module._free(bytesPtr)
      return bytes
    },
    saveBundle(instPtr, flags) {
      const exportFlags = flags == null ? 3 : flags
      if (deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(() => {
          return callDevice('poly_model_save_bundle_ex', [instPtr, _scratchLenPtr, exportFlags]).then(bytesPtr => {
            if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
            const len = heap32()[_scratchLenPtr >>> 2]
            const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
            Module._free(bytesPtr)
            return bytes
          })
        })
      }
      const bytesPtr = Module._poly_model_save_bundle_ex(instPtr, _scratchLenPtr, exportFlags)
      if (!bytesPtr) {
              const error = this.lastError(instPtr)
              if (error.severity === 2) throw diagnosticError(error)
              return null
            }
      const len = heap32()[_scratchLenPtr >>> 2]
      const bytes = new Uint8Array(heapU8().buffer.slice(bytesPtr >>> 0, (bytesPtr >>> 0) + len))
      Module._free(bytesPtr)
      return bytes
    },
    fromBundle(bytes) {
      const ptr = allocBytes(bytes)
      const inst = Module._poly_model_from_bundle_into(ctx, ptr, bytes.length,
        deviceName === 'webgpu' ? DEVICE_IDS.interp : deviceId, _diagnosticPtr)
      const error = inst ? null : diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'bundle import failed')
      Module._free(ptr)
      if (error) throw error
      return configureModelDevice(inst)
    },

    async fromBindingsAsync(ctxPtr, bindings, entries) {
      if (deviceName === 'webgpu') await ensureWebGPU()
      return this.fromBindings(ctxPtr, bindings, entries, deviceName === 'webgpu')
    },

    fromBindings(ctxPtr, bindings, entries, async = false) {
      const bindingNames = bindings.map(b => b.name)
      const bindingRoles = bindings.map(b => b.role | 0)
      const bindingTensors = bindings.map(b => b.tensor || 0)
      const bindingFlags = bindings.map(b => b.flags || 0)
      const entryNames = entries.map(e => e.name)
      const entryInputs = entries.flatMap(e => e.inputs || [])
      const entryInputCounts = entries.map(e => (e.inputs || []).length)
      const entryOutputs = entries.flatMap(e => e.outputs || [])
      const entryOutputCounts = entries.map(e => (e.outputs || []).length)
      const entryObjectives = entries.map(e => e.objective || null)
      const entryFlags = entries.map(e => e.flags || 0)

      const stringPtrs = []
      const allocStringArray = (items, nullable = false) => {
        const ptr = malloc(Math.max(1, items.length) * 4)
        for (let i = 0; i < items.length; i++) {
          const item = items[i]
          const sp = nullable && item == null ? 0 : allocString(item)
          if (sp) stringPtrs.push(sp)
          heap32()[(ptr >>> 2) + i] = sp
        }
        return ptr
      }

      const bindingNamesPtr = allocStringArray(bindingNames)
      const bindingRolesPtr = writeI32Array(bindingRoles)
      const bindingTensorsPtr = writePtrArray(bindingTensors)
      const bindingFlagsPtr = writeI32Array(bindingFlags)
      const entryNamesPtr = allocStringArray(entryNames)
      const entryInputsPtr = allocStringArray(entryInputs)
      const entryInputCountsPtr = writeI32Array(entryInputCounts)
      const entryOutputsPtr = allocStringArray(entryOutputs)
      const entryOutputCountsPtr = writeI32Array(entryOutputCounts)
      const entryObjectivesPtr = allocStringArray(entryObjectives, true)
      const entryFlagsPtr = writeI32Array(entryFlags)
      // Shared diagnostic size/layout comes from the C binding generator.
      const errorPtr = malloc(DIAGNOSTIC_SIZE)
      heapU8().fill(0, errorPtr, errorPtr + DIAGNOSTIC_SIZE)

      const cleanup = () => {
        Module._free(errorPtr)
        for (const p of stringPtrs) Module._free(p)
        Module._free(bindingNamesPtr)
        if (bindingRolesPtr) Module._free(bindingRolesPtr)
        if (bindingTensorsPtr) Module._free(bindingTensorsPtr)
        if (bindingFlagsPtr) Module._free(bindingFlagsPtr)
        Module._free(entryNamesPtr)
        if (entryInputsPtr) Module._free(entryInputsPtr)
        if (entryInputCountsPtr) Module._free(entryInputCountsPtr)
        if (entryOutputsPtr) Module._free(entryOutputsPtr)
        if (entryOutputCountsPtr) Module._free(entryOutputCountsPtr)
        if (entryObjectivesPtr) Module._free(entryObjectivesPtr)
        if (entryFlagsPtr) Module._free(entryFlagsPtr)
      }
      const args = [ctxPtr,
        bindingNamesPtr, bindingRolesPtr, bindingTensorsPtr, bindingFlagsPtr, bindings.length,
        entryNamesPtr, entryInputsPtr, entryInputCountsPtr,
        entryOutputsPtr, entryOutputCountsPtr, entryObjectivesPtr, entryFlagsPtr,
        entries.length, 0, errorPtr]
      const finish = inst => {
        if (!inst) throw diagnosticError(readDiagnostic(heapU8(), errorPtr), 'Model construction failed')
        return async ? inst : configureModelDevice(inst)
      }
      try {
        if (async) {
          // Sealing uses this runtime's preferred device, now initialized.
          // Keep argument storage alive across snapshot realization/readback.
          return callDevice('poly_model_from_binding_arrays', args).then(finish).finally(cleanup)
        }
        const inst = Module._poly_model_from_binding_arrays(...args)
        const result = finish(inst)
        cleanup()
        return result
      } catch (err) {
        cleanup()
        throw err
      }
    },

    defineModules(inst, modules) {
      const stringPtrs = []
      const namePtrs = malloc(Math.max(1, modules.length) * 4)
      for (let i = 0; i < modules.length; i++) {
        const p = allocString(modules[i].name)
        stringPtrs.push(p)
        heap32()[(namePtrs >>> 2) + i] = p
      }
      const flatInputs = modules.flatMap(m => m.inputs || [])
      const inputPtrs = writePtrArray(flatInputs)
      const inputCounts = writeI32Array(modules.map(m => (m.inputs || []).length))
      const outputPtrs = writePtrArray(modules.map(m => m.output))
      try {
        return Module._poly_model_define_module_arrays(
          inst, namePtrs, inputPtrs, inputCounts, outputPtrs, modules.length
        )
      } finally {
        for (const p of stringPtrs) Module._free(p)
        Module._free(namePtrs)
        if (inputPtrs) Module._free(inputPtrs)
        if (inputCounts) Module._free(inputCounts)
        if (outputPtrs) Module._free(outputPtrs)
      }
    },

    setDevice(inst, device) {
      // Match module maps: only the public CPU alias maps to this Wasm core.
      const name = String(device).toLowerCase() === 'cpu' ? coreDeviceName(DEVICE_IDS.cpu) : device
      const place = () => callDevice('poly_model_set_device_name', [inst, name])
      if (deviceName === 'webgpu')
        return ensureModelDevice(inst).then(place)
      return invokeDevice('poly_model_set_device_name', [inst, name], false)
    },

    setDeviceMap(inst, entries) {
      const moduleStrings = entries.map(e => allocString(e.module))
      // Model placement shares Tensor's public CPU -> Wasm alias. Preserve
      // other exact names (including DISK paths) and reject AUTO in the core.
      const deviceStrings = entries.map(e => allocString(
        String(e.device).toLowerCase() === 'cpu' ? coreDeviceName(DEVICE_IDS.cpu) : e.device
      ))
      const modulePtrs = writePtrArray(moduleStrings)
      const devicePtrs = writePtrArray(deviceStrings)
      const cleanup = () => {
        for (const p of moduleStrings) Module._free(p)
        for (const p of deviceStrings) Module._free(p)
        if (modulePtrs) Module._free(modulePtrs)
        if (devicePtrs) Module._free(devicePtrs)
      }
      // Migration may read back GPU state. Keep both the C call and its
      // argument storage alive through Asyncify rewind, as uniform place does.
      const place = () => callDevice('poly_model_set_device_map_arrays', [inst, modulePtrs, devicePtrs, entries.length])
      if (deviceName === 'webgpu') {
        return ensureModelDevice(inst).then(place).finally(cleanup)
      }
      const rc = Module._poly_model_set_device_map_arrays(inst, modulePtrs, devicePtrs, entries.length)
      cleanup()
      return rc
    },

    async hfImportNew(config, batch, length) {
      if (deviceName === 'webgpu') await ensureWebGPU()
      const ptr = allocString(config)
      try {
        const result = Module._poly_hf_import_new(ctx, ptr, batch, length, deviceId, _diagnosticPtr) >>> 0
        if (!result) throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'HF import failed')
        return result
      }
      finally { Module._free(ptr) }
    },
    hfImportAddFile(session, header, size) {
      const ptr = allocBytes(header)
      try { return Module._poly_hf_import_add_file(session, ptr, header.length, BigInt(size)) }
      finally { Module._free(ptr) }
    },
    hfImportBuild(session) { return callDevice('poly_hf_import_build', [session]) },
    hfImportRequest(session) {
      const ptr = Module._poly_hf_import_request(session)
      return ptr ? readCString(ptr >>> 0) : null
    },
    async hfImportFeed(session, bytes) {
      const ptr = allocBytes(bytes)
      try { return await callDevice('poly_hf_import_feed', [session, ptr, bytes.length]) }
      finally { Module._free(ptr) }
    },
    hfImportFinish(session) { return Module._poly_hf_import_finish(session) >>> 0 },
    hfImportFree(session) { Module._poly_hf_import_free(session) },

    loadHF(configBytes, weightFilesBytes, maxBatch, maxSeqLen) {
      const cfgPtr = allocBytes(configBytes)
      const n = weightFilesBytes.length
      const ptrArr = malloc(n * 4)
      const lenArr = malloc(n * 8)
      const filePtrs = []
      for (let i = 0; i < n; i++) {
        const fp = allocBytes(weightFilesBytes[i])
        filePtrs.push(fp)
        heap32()[(ptrArr >>> 2) + i] = fp
        heap32()[(lenArr >>> 2) + i * 2] = weightFilesBytes[i].length
        heap32()[(lenArr >>> 2) + i * 2 + 1] = 0
      }
      const inst = Module._poly_hf_load_into(
        ctx, cfgPtr, configBytes.length, ptrArr, lenArr, n,
        maxBatch || 1, maxSeqLen || 0, deviceName === 'webgpu' ? DEVICE_IDS.interp : deviceId, _diagnosticPtr)
      const error = inst ? null : diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'HF import failed')
      for (const fp of filePtrs) Module._free(fp)
      Module._free(ptrArr); Module._free(lenArr); Module._free(cfgPtr)
      if (error) throw error
      return configureModelDevice(inst)
    },

    loadGGUF(ggufBytes, maxBatch, maxSeqLen, capacity, chunk) {
      const ptr = allocBytes(ggufBytes)
      const inst = Module._poly_gguf_load_into(
        ctx, ptr, BigInt(ggufBytes.length), maxBatch || 1, maxSeqLen || 0, capacity, chunk,
        deviceName === 'webgpu' ? DEVICE_IDS.interp : deviceId, _diagnosticPtr)
      const error = inst ? null : diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'GGUF import failed')
      Module._free(ptr)
      if (error) throw error
      return configureModelDevice(inst)
    },

    loadONNX(bytes, dimensions, external) {
      const allocated = []
      const own = ptr => { allocated.push(ptr); return ptr }
      try {
        const data = own(allocBytes(bytes)), dims = own(allocString(dimensions))
        const names = own(malloc(external.length * 4)), buffers = own(malloc(external.length * 4))
        const lengths = own(malloc(external.length * 8)), options = own(malloc(20))
        for (let i = 0; i < external.length; i++) {
          const name = own(allocString(external[i][0])), buffer = own(allocBytes(external[i][1]))
          heap32()[(names >>> 2) + i] = name
          heap32()[(buffers >>> 2) + i] = buffer
          new DataView(heapU8().buffer).setBigInt64(lengths + i * 8, BigInt(external[i][1].length), true)
        }
        // PolyOnnxOptions is four Wasm32 pointers followed by an int count.
        heap32().set([dims, names, buffers, lengths, external.length], options >>> 2)
        const inst = Module._poly_onnx_load_into(ctx, data, BigInt(bytes.length), options,
          deviceName === 'webgpu' ? DEVICE_IDS.interp : deviceId, _diagnosticPtr)
        if (!inst) throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'ONNX import failed')
        return configureModelDevice(inst)
      } finally { for (const ptr of allocated) Module._free(ptr) }
    },

    planHF(files, index) {
      const listing = allocString(files)
      let idx = 0, out = 0
      try {
        idx = index == null ? 0 : allocString(index)
        const size = Module._poly_hf_plan(listing, idx, 0, 0, _diagnosticPtr)
        if (size < 0) throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'checkpoint planning failed')
        out = malloc(size)
        if (!out || Module._poly_hf_plan(listing, idx, out, size, _diagnosticPtr) !== size)
          throw new Error('checkpoint planning failed')
        return readCString(out)
      } finally { Module._free(out); Module._free(idx); Module._free(listing) }
    },

    importLastError(session) {
      if (!session) return null
      Module._poly_hf_import_error_copy(session, _diagnosticPtr, DIAGNOSTIC_SIZE)
      return readDiagnostic(heapU8(), _diagnosticPtr)
    },

    tokenizerFromGGUF(ggufBytes) {
      let ptr = 0, outPtr = 0, decoded = 0
      try {
        ptr = allocBytes(ggufBytes)
        outPtr = malloc(4)
        const status = Module._poly_gguf_decode(ptr, BigInt(ggufBytes.length), outPtr, _diagnosticPtr)
        decoded = heap32()[outPtr >>> 2]
        if (status !== 0 || !decoded)
          throw diagnosticError(readDiagnostic(heapU8(), _diagnosticPtr), 'invalid GGUF tokenizer data')
        return Module._poly_tokenizer_from_gguf(decoded) || null
      } finally {
        if (decoded) Module._poly_gguf_decoded_free(decoded)
        if (outPtr) Module._free(outPtr)
        if (ptr) Module._free(ptr)
      }
    },

    tokenizerFromJSON(jsonBytes, strict) {
      let ptr = 0, diagnosticPtr = 0, handle = 0
      try {
        ptr = allocBytes(jsonBytes)
        diagnosticPtr = malloc(DIAGNOSTIC_SIZE)
        if (!ptr || !diagnosticPtr) throw new Error('tokenizer argument allocation failed')
        handle = Module._poly_tokenizer_from_json_checked(ptr, jsonBytes.length, strict ? 1 : 0, diagnosticPtr, DIAGNOSTIC_SIZE)
        const diagnostic = readDiagnostic(heapU8(), diagnosticPtr)
        if (!handle) throw diagnosticError(diagnostic)
        return { handle, diagnostic }
      } catch (error) {
        if (handle) Module._poly_tokenizer_free(handle)
        throw error
      } finally {
        if (diagnosticPtr) Module._free(diagnosticPtr)
        if (ptr) Module._free(ptr)
      }
    },

    tokenize(tokPtr, text) {
      const bytes = new TextEncoder().encode(String(text))
      if (bytes.length >= 0x7fffffff) throw new RangeError('polygrad: tokenize input too large')
      const textPtr = malloc(bytes.length || 1)
      if (!textPtr) throw new Error('polygrad: tokenize allocation failed')
      let idsPtr = 0
      try {
        heapU8().set(bytes, textPtr)
        const n = Module._poly_tokenize_utf8(tokPtr, textPtr, bytes.length, 0, 0x7fffffff)
        if (n < 0) throw new Error('polygrad: tokenization failed')
        if (n > 0xffffffff / 4) throw new RangeError('polygrad: token array too large')
        idsPtr = malloc((n || 1) * 4)
        if (!idsPtr) throw new Error('polygrad: tokenize allocation failed')
        if (Module._poly_tokenize_utf8(tokPtr, textPtr, bytes.length, idsPtr, n) !== n)
          throw new Error('polygrad: tokenization failed')
        return new Int32Array(heap32().subarray(idsPtr >>> 2, (idsPtr >>> 2) + n))
      } finally {Module._free(idsPtr); Module._free(textPtr)}
    },

    detokenize(tokPtr, ids) {
      if (ids.length > 0x7fffffff || ids.length > Math.floor(0x7fffffff / 4))
        throw new RangeError('polygrad: token array too large')
      const idsPtr = malloc((ids.length || 1) * 4)
      if (!idsPtr) throw new Error('polygrad: decode allocation failed')
      let bufPtr = 0
      try {
        for (let i = 0; i < ids.length; i++) heap32()[(idsPtr >>> 2) + i] = ids[i]
        const len = Module._poly_detokenize(tokPtr, idsPtr, ids.length, 0, 0)
        if (len < 0 || len >= 0x7fffffff) throw new Error('polygrad: decode failed')
        bufPtr = malloc(len + 1)
        if (!bufPtr) throw new Error('polygrad: decode allocation failed')
        if (Module._poly_detokenize(tokPtr, idsPtr, ids.length, bufPtr, len + 1) !== len)
          throw new Error('polygrad: decode failed')
        // The first U+FEFF is token content, including at the start of a string.
        return new TextDecoder('utf-8', {ignoreBOM:true}).decode(heapU8().subarray(bufPtr, bufPtr + len))
      } finally {
        if (bufPtr) Module._free(bufPtr)
        Module._free(idsPtr)
      }
    },

    tokenizerFree(tokPtr) { Module._poly_tokenizer_free(tokPtr) },
    tokenizerVocabSize(tokPtr) { return Module._poly_tokenizer_vocab_size(tokPtr) },
    tokenizerBosId(tokPtr) { return Module._poly_tokenizer_bos_id(tokPtr) },
    tokenizerEosId(tokPtr) { return Module._poly_tokenizer_eos_id(tokPtr) },

    setLearningRate(instPtr, lr) { return Module._poly_model_set_learning_rate(instPtr, lr) },
    setOptimizerGroups(instPtr, json) { return ffi.poly_model_set_optimizer_groups(instPtr, json) },
    setOptimizer(instPtr, kind, lr, beta1, beta2, eps, weightDecay, momentum, nesterov, classic) {
      return Module._poly_model_set_optimizer_ex(
        instPtr, kind, lr, beta1, beta2, eps, weightDecay, momentum || 0, !!nesterov, !!classic)
    },

    resetTransient(instPtr) {
      if (deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(() =>
          callDevice('poly_model_reset_transient', [instPtr]))
      }
      return Module._poly_model_reset_transient(instPtr)
    },
    control(instPtr, entrypoint, name, variable) {
      const entryPtr = allocString(entrypoint), namePtr = allocString(name)
      try { return Module._poly_model_control(instPtr, entryPtr, namePtr, variable) }
      finally { Module._free(entryPtr); Module._free(namePtr) }
    },

    call(instPtr, entrypoint, names, arrays, controls = [], tensorOutputs = false, capture = false, hostSpecs = null) {
      const n = names.length
      const bindings = packModelBindings(names, arrays)
      const bindingPtr = bindings.ptr
      const cleanup = bindings.free
      let entrypointPtr, count, outputPtr, controlPtr, sizesPtr
      try {
        entrypointPtr = bindings.string(entrypoint)
        // wasm32 PolyControlBinding has an 8-byte-aligned int64 at offset 8.
        controlPtr = controls.length ? bindings.alloc(controls.length * 16) : 0
        for (let i = 0; i < controls.length; i++) {
          const namePtr = bindings.string(controls[i][0])
          heap32()[(controlPtr + i * 16) >>> 2] = namePtr
          new DataView(heapU8().buffer).setBigInt64(controlPtr + i * 16 + 8, controls[i][1], true)
        }
        count = hostSpecs ? hostSpecs.length : tensorOutputs ? Module._poly_model_entrypoint_output_count(instPtr, entrypointPtr) : 0
        if (count < 0) throw new Error('Model Tensor output signature failed')
        outputPtr = tensorOutputs || hostSpecs ? bindings.alloc(Math.max(1, count) * 4) : 0
        sizesPtr = hostSpecs ? bindings.alloc(Math.max(1, count) * 4) : 0
      } catch (error) { cleanup(); throw error }
      const finish = rc => {
        if (hostSpecs) {
          if (rc !== 0) throw diagnosticError(this.lastError(instPtr), 'Model call/read failed')
          // C owns exact current extents until this call returns. Copy then
          // release every snapshot even if conversion of a later output fails.
          const pointers = readPtrArray(outputPtr, count)
          try {
            return hostSpecs.map((s, i) => {
              const dtype = this.bufDtypeId(instPtr, s.index)
              const [, itemsize] = storageInfo(dtype)
              const size = heap32()[(sizesPtr >>> 2) + i] >>> 0
              return copyModelStorage(pointers[i], size / itemsize, dtype)
            })
          } finally { for (const ptr of pointers) Module._free(ptr) }
        }
        if (!tensorOutputs) return rc
        if (rc !== 0) throw diagnosticError(this.lastError(instPtr), 'Model Tensor call failed')
        return readPtrArray(outputPtr, count)
      }
      const symbol = hostSpecs ? 'poly_model_call_read' : tensorOutputs ? 'poly_model_call_tensors_with_controls' : 'poly_model_call_with_controls'
      const args = [instPtr, entrypointPtr, bindingPtr, n, controlPtr, controls.length]
      if (tensorOutputs) args.push(outputPtr, count)
      if (hostSpecs) args.push(outputPtr, sizesPtr, count)
      if (!capture && deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(() => {
          return callDevice(symbol, args)
        }).then(finish).finally(cleanup)
      }
      try {
        const rc = hostSpecs ? Module._poly_model_call_read(...args) : tensorOutputs
          ? Module._poly_model_call_tensors_with_controls(...args)
          : Module._poly_model_call_with_controls(...args)
        return finish(rc)
      } finally { cleanup() }
    },

    callAndCollect(instPtr, entrypoint, names, arrays, controls, specs) {
      return this.call(instPtr, entrypoint, names, arrays, controls, false, false, specs)
    },

    callTensors(instPtr, entrypoint, names, arrays, controls = [], capture = false) {
      return this.call(instPtr, entrypoint, names, arrays, controls, true, capture)
    },

    forward(instPtr, names, arrays) {
      return this.call(instPtr, 'forward', names, arrays)
    },

    entrypointOutputCount(instPtr, entrypoint) {
      const ptr = allocString(entrypoint)
      const count = Module._poly_model_entrypoint_output_count(instPtr, ptr)
      Module._free(ptr)
      return count
    },

    entrypoints(instPtr) {
      return Array.from({ length: Module._poly_model_entrypoint_count(instPtr) }, (_, i) => {
        const namePtr = Module._poly_model_entrypoint_name(instPtr, i)
        const objective = Module._poly_model_entrypoint_objective(instPtr, namePtr)
        return {
          name: readCString(namePtr), objective: objective ? readCString(objective) : null,
          inputs: Array.from({ length: Module._poly_model_entrypoint_input_count(instPtr, namePtr) },
            (_, j) => readCString(Module._poly_model_entrypoint_input_name(instPtr, namePtr, j))),
          outputs: Array.from({ length: Module._poly_model_entrypoint_output_count(instPtr, namePtr) },
            (_, j) => readCString(Module._poly_model_entrypoint_output_name(instPtr, namePtr, j)))
        }
      })
    },

    entrypointOutputName(instPtr, entrypoint, i) {
      const ptr = allocString(entrypoint)
      const namePtr = Module._poly_model_entrypoint_output_name(instPtr, ptr, i)
      Module._free(ptr)
      return namePtr ? readCString(namePtr) : null
    },

    trainStep(instPtr, names, arrays, entrypoint = null) {
      const n = names.length
      const bindings = packModelBindings(names, arrays)
      const bindingPtr = bindings.ptr
      const cleanup = bindings.free
      let lossPtr, entryPtr
      try {
        lossPtr = bindings.alloc(4)
        entryPtr = entrypoint == null ? 0 : bindings.string(entrypoint)
      } catch (error) { cleanup(); throw error }
      const readLoss = (rc) => rc === 0 ? heapF32()[lossPtr >>> 2] : null
      if (deviceName === 'webgpu' && Module.ccall) {
        return ensureModelDevice(instPtr).then(() => {
          return callDevice('poly_model_train_step', [instPtr, entryPtr, bindingPtr, n, lossPtr])
        }).then(readLoss).finally(cleanup)
      }
      try {
        return readLoss(Module._poly_model_train_step(instPtr, entryPtr, bindingPtr, n, lossPtr))
      } finally { cleanup() }
    }
  }

  return {
    Module,
    deviceName,
    deviceId,
    deviceIds: DEVICE_IDS,
    dtypeIds: DTYPE_IDS,
    ffi,
    ctx,
    ops,
    model,
    transformer,
    int64: BigInt,
    readShape: readOutShape,
    canRunOp,
    enqueueAsync: enqueueAsyncify,
    get asyncifyPeerBusy() { return queue.owner !== 0 && queue.owner !== ctx },
    get caps() {
      const limits = Module.__polygradWebGpuState?.device?.limits
      return {
        simd: true,
        f16: deviceName !== 'webgpu' || !!Module.__polygradWebGpuState?.hasShaderF16,
        f64: deviceName !== 'webgpu',
        core: 'wasm',
        device: resolvedDeviceName,
        ...(deviceName === 'webgpu' ? {webgpuSubmissionPolicy} : {}),
        // These are limits of the requested device, not total available GPU RAM.
        limits: limits ? {
          maxBufferSize: limits.maxBufferSize,
          maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize
        } : null
      }
    },
    // Heap/marshalling helpers for frontend adapters and host buffer views.
    heap32,
    heapU8,
    heapF32,
    heapF64,
    allocBytes,
    allocString,
    readCString,
    _scratchLenPtr,
    registerHostBuffer(bufferKey, value) {
      Module.__polygradHostBuffers.set(String(bufferKey), value)
    },
    unregisterHostBuffer(bufferKey) {
      Module.__polygradHostBuffers.delete(String(Number(bufferKey) >>> 0))
    },
    destroy() {
      if (asyncifyDestroyPromise) return asyncifyDestroyPromise
      if (asyncifyDestroyed) return undefined
      if (deviceName !== 'webgpu') {
        asyncifyClosing = true
        destroyCoreNow()
        return undefined
      }
      asyncifyDestroyPromise = enqueueAsyncify(destroyCoreAsync)
      asyncifyClosing = true
      return asyncifyDestroyPromise
    }
  }
}

module.exports = { createWasmCoreFromModule }
