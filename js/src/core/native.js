'use strict'

function loadNativeBinding() {
  try {
    return require('../../build/Release/polygrad_napi.node')
  } catch {
    try {
      return require('../../build/Debug/polygrad_napi.node')
    } catch {
      return null
    }
  }
}

function checkNativeBinding(binding) {
  const EXPECTED_ABI = 109

  const abi = binding.poly_abi_version()
  if (abi !== EXPECTED_ABI) {
    throw new Error(
      `polygrad native ABI mismatch: expected version ${EXPECTED_ABI}, got ${abi}. ` +
      'Rebuild the native addon with: npm run build:native'
    )
  }

  if (typeof binding.poly_frontend_revision !== 'function' || binding.poly_frontend_revision() !== 1) {
    throw new Error('Polygrad frontend revision mismatch. Rebuild or install the matching core.')
  }
  if (typeof binding.poly_diagnostics_version !== 'function' || binding.poly_diagnostics_version() !== 1) {
    throw new Error('Polygrad diagnostic API missing or unsupported; rebuild the native addon to match this package')
  }
}

function createNativeCore(device) {
  const binding = loadNativeBinding()
  if (!binding) {
    throw new Error('polygrad: core=\'native\' unavailable (N-API addon not built)')
  }
  checkNativeBinding(binding)

  const dtypeIds = {
    bool: binding.poly_dtype_id_by_name('bool'),
    int8: binding.poly_dtype_id_by_name('int8'),
    uint8: binding.poly_dtype_id_by_name('uint8'),
    int16: binding.poly_dtype_id_by_name('int16'),
    uint16: binding.poly_dtype_id_by_name('uint16'),
    int32: binding.poly_dtype_id_by_name('int32'),
    uint32: binding.poly_dtype_id_by_name('uint32'),
    int64: binding.poly_dtype_id_by_name('int64'),
    uint64: binding.poly_dtype_id_by_name('uint64'),
    float16: binding.poly_dtype_id_by_name('float16'),
    bfloat16: binding.poly_dtype_id_by_name('bfloat16'),
    fp8e4m3: binding.poly_dtype_id_by_name('fp8e4m3'),
    fp8e5m2: binding.poly_dtype_id_by_name('fp8e5m2'),
    fp8e4m3fnuz: binding.poly_dtype_id_by_name('fp8e4m3fnuz'),
    fp8e5m2fnuz: binding.poly_dtype_id_by_name('fp8e5m2fnuz'),
    float32: binding.poly_dtype_id_by_name('float32'),
    float64: binding.poly_dtype_id_by_name('float64'),
    weakint: binding.poly_dtype_id_by_name('weakint'),
    weakfloat: binding.poly_dtype_id_by_name('weakfloat')
  }

  const nativeDevice = resolveNativeDevice(binding, device)
  const deviceId = nativeDevice.id

  function setModelDevice(inst) {
    if (!inst) return inst
    if (binding.poly_model_set_device(inst, deviceId) !== 0) {
      binding.poly_model_free(inst)
      throw new Error(`polygrad: set_device failed for native device '${nativeDevice.name}'`)
    }
    return inst
  }

  const ops = {}
  const opCount = binding.poly_op_count()
  for (let i = 0; i < opCount; i++) {
    const name = binding.poly_op_name(i)
    if (name) ops[name] = i
  }

  const transformer = {
    available(inst) { return binding.poly_transformer_available(inst) },
    fromModel(inst) { return binding.poly_transformer_from_model(inst) },
    free(handle) { binding.poly_transformer_free(handle) },
    lastError(handle) { return binding.poly_transformer_error_copy(handle) },
    decodePosition(handle) { return binding.poly_transformer_position(handle) },
    rewind(handle, position) { return binding.poly_transformer_rewind(handle, position) },
    start(handle, tokens) { return binding.poly_transformer_start(handle, tokens) },
    next(handle, temperature) {
      const output = new Int32Array(1)
      const status = binding.poly_transformer_next(handle, temperature, output)
      return {status, token:output[0]}
    },
    appendTokens(handle, tokens, reuse = false) {
      const n = binding.poly_transformer_vocab(handle)
      const result = new Float32Array(n)
      const call = reuse ? binding.poly_transformer_prefill : binding.poly_transformer_append
      return call(handle, tokens, result) === 0 ? result : null
    }
  }

  const model = {
    lastError(inst) { return binding.poly_model_error_copy(inst) },
    typeName(index) { return binding.poly_model_type_name(index) },
    typeCapabilities(index) { return binding.poly_model_type_capabilities(index) },
    fromConfig(ctxPtr, json, family) {
      return binding.poly_model_from_config(ctxPtr, family || '', json, deviceId)
    },
    fromIR(irBytes, weightsBytes) {
      return binding.poly_model_from_ir_into(irBytes, weightsBytes ?? null, ctx)
    },
    fromProgram(programBytes, weightsBytes) {
      return binding.poly_model_from_program(programBytes, weightsBytes ?? null)
    },
    free(inst) {
      binding.poly_model_free(inst)
    },
    paramCount(inst) {
      return binding.poly_model_param_count(inst)
    },
    paramName(inst, i) {
      return binding.poly_model_param_name(inst, i)
    },
    paramShape(inst, i) {
      return binding.poly_model_param_shape(inst, i)
    },
    paramData(inst, i) {
      return binding.poly_model_param_data(inst, i)
    },
    paramDtypeId(inst, i) {
      return binding.poly_model_param_dtype_id(inst, i)
    },
    paramTrainable(inst, i) {
      return binding.poly_model_param_trainable(inst, i)
    },
    setParamTrainable(inst, i, trainable) {
      return binding.poly_model_set_param_trainable(inst, i, trainable)
    },
    bufCount(inst) {
      return binding.poly_model_buf_count(inst)
    },
    bufName(inst, i) {
      return binding.poly_model_buf_name(inst, i)
    },
    bufRole(inst, i) {
      return binding.poly_model_buf_role(inst, i)
    },
    bufTrainable(inst, i) {
      return binding.poly_model_buf_trainable(inst, i)
    },
    setBufTrainable(inst, i, trainable) {
      return binding.poly_model_set_buf_trainable(inst, i, trainable)
    },
    bufShape(inst, i) {
      return binding.poly_model_buf_shape(inst, i)
    },
    bufCurrentShape(inst, i) {
      return binding.poly_model_buf_current_shape(inst, i)
    },
    bufShapeBounds(inst, i) {
      return binding.poly_model_buf_shape_bounds(inst, i)
    },
    bufData(inst, i) {
      return binding.poly_model_buf_data(inst, i)
    },
    bufDataMany(inst, indices) {
      return binding.poly_model_read_bufs(inst, indices)
    },
    writeBuf(inst, i, array) {
      return binding.poly_model_write_buf(inst, i, array)
    },
    bufDtypeId(inst, i) {
      return binding.poly_model_buf_dtype_id(inst, i)
    },
    exportWeights(inst, flags) {
      return binding.poly_model_export_weights(inst, flags)
    },
    importWeights(inst, bytes) {
      return binding.poly_model_import_weights(inst, bytes)
    },
    exportIR(inst) {
      return binding.poly_model_export_ir(inst)
    },
    exportProgram(inst) {
      return binding.poly_model_export_program(inst)
    },
    saveBundle(inst, flags) {
      return binding.poly_model_save_bundle(inst, flags)
    },
    fromBundle(bytes) {
      return binding.poly_model_from_bundle_into(bytes, ctx)
    },
    fromBindings(ctxPtr, bindings, entries) {
      const bindingNames = bindings.map(b => b.name)
      const bindingRoles = bindings.map(b => b.role)
      const bindingTensors = bindings.map(b => b.tensor)
      const bindingFlags = bindings.map(b => b.flags || 0)
      const entryNames = entries.map(e => e.name)
      const entryInputs = entries.flatMap(e => e.inputs || [])
      const entryInputCounts = entries.map(e => (e.inputs || []).length)
      const entryOutputs = entries.flatMap(e => e.outputs || [])
      const entryOutputCounts = entries.map(e => (e.outputs || []).length)
      const entryObjectives = entries.map(e => e.objective || null)
      const entryFlags = entries.map(e => e.flags || 0)
      const inst = binding.poly_model_from_binding_arrays(
        ctxPtr,
        bindingNames, bindingRoles, bindingTensors, bindingFlags,
        entryNames, entryInputs, entryInputCounts, entryOutputs, entryOutputCounts,
        entryObjectives, entryFlags
      )
      return setModelDevice(inst)
    },
    defineModules(inst, modules) {
      return binding.poly_model_define_module_arrays(
        inst,
        modules.map(m => m.name),
        modules.flatMap(m => m.inputs || []),
        modules.map(m => (m.inputs || []).length),
        modules.map(m => m.output)
      )
    },
    setDeviceMap(inst, entries) {
      return binding.poly_model_set_device_map_arrays(
        inst, entries.map(e => e.module), entries.map(e => e.device)
      )
    },
    setDevice(inst, device) {
      return binding.poly_model_set_device_name(inst, String(device))
    },
    planHF(files, index) {
      return binding.poly_hf_plan(files, index)
    },
    loadHF(configBytes, weightFilesBytes, maxBatch, maxSeqLen) {
      return binding.poly_hf_load_into(configBytes, weightFilesBytes,
        maxBatch || 1, maxSeqLen || 0, deviceId, ctx)
    },
    hfImportNew(config, batch, length) { return binding.poly_hf_import_new(ctx, config, batch, length, deviceId) },
    hfImportAddFile(session, header, size) { return binding.poly_hf_import_add_file(session, Buffer.from(header.buffer, header.byteOffset, header.byteLength), size) },
    hfImportBuild(session) { return binding.poly_hf_import_build(session) },
    hfImportRequest(session) { return binding.poly_hf_import_request(session) },
    hfImportFeed(session, bytes) { return binding.poly_hf_import_feed(session, Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)) },
    hfImportFinish(session) { return binding.poly_hf_import_finish(session) },
    hfImportFree(session) { binding.poly_hf_import_free(session) },
    loadGGUF(ggufBytes, maxBatch, maxSeqLen, capacity, chunk) {
      return binding.poly_gguf_load_into(
        ggufBytes, maxBatch || 1, maxSeqLen || 0, capacity, chunk, deviceId, ctx)
    },
    loadONNX(bytes, dimensions, external) {
      return binding.poly_onnx_load_into(bytes, dimensions, external, deviceId, ctx)
    },
    importLastError(session) {
      return session ? binding.poly_hf_import_error_copy(session) : null
    },
    tokenizerFromGGUF(ggufBytes) {
      return binding.poly_tokenizer_from_gguf(ggufBytes)
    },
    tokenizerFromJSON(jsonBytes, strict) {
      return binding.poly_tokenizer_from_json(jsonBytes, strict)
    },
    tokenize(tokPtr, text) { return binding.poly_tokenize(tokPtr, text) },
    detokenize(tokPtr, ids) {
      return binding.poly_detokenize(tokPtr, Array.from(ids))
    },
    tokenizerFree(tokPtr) { binding.poly_tokenizer_free(tokPtr) },
    tokenizerVocabSize(tokPtr) { return binding.poly_tokenizer_vocab_size(tokPtr) },
    tokenizerBosId(tokPtr) { return binding.poly_tokenizer_bos_id(tokPtr) },
    tokenizerEosId(tokPtr) { return binding.poly_tokenizer_eos_id(tokPtr) },
    setLearningRate(inst, lr) { return binding.poly_model_set_learning_rate(inst, lr) },
    setOptimizerGroups(inst, json) { return binding.poly_model_set_optimizer_groups(inst, json) },
    setOptimizer(inst, kind, lr, beta1, beta2, eps, weightDecay, momentum, nesterov, classic) {
      return binding.poly_model_set_optimizer(
        inst, kind, lr, beta1, beta2, eps, weightDecay, momentum || 0, !!nesterov, !!classic
      )
    },
    forward(inst, names, arrays) {
      return binding.poly_model_forward(inst, names, arrays)
    },
    resetTransient(inst) { return binding.poly_model_reset_transient(inst) },
    control(inst, entrypoint, name, variable) {
      return binding.poly_model_control(inst, entrypoint, name, variable)
    },
    call(inst, entrypoint, names, arrays, controls = []) {
      return binding.poly_model_call(inst, entrypoint, names, arrays, false, controls)
    },
    callTensors(inst, entrypoint, names, arrays, controls = []) {
      return binding.poly_model_call(inst, entrypoint, names, arrays, true, controls)
    },
    entrypointOutputCount(inst, entrypoint) {
      return binding.poly_model_entrypoint_output_count(inst, entrypoint)
    },
    entrypoints(inst) {
      return binding.poly_model_entrypoints(inst)
    },
    entrypointOutputName(inst, entrypoint, i) {
      return binding.poly_model_entrypoint_output_name(inst, entrypoint, i)
    },
    trainStep(inst, names, arrays, entrypoint) {
      return binding.poly_model_train_step(inst, names, arrays, entrypoint)
    }
  }

  // Finish metadata before allocating the context whose ownership is returned.
  const deviceIds = makeDeviceIds(binding)
  const ctx = binding.poly_ctx_new()
  if (!ctx) throw new Error('polygrad: poly_ctx_new failed; check POLY_LOGICAL, DEFAULT_FLOAT/INT and allocations')
  try {
    binding.poly_ctx_set_preferred_device(ctx, deviceId)
  } catch (error) {
    try { binding.poly_ctx_destroy(ctx) } finally { throw error }
  }
  return {
    ffi: binding,
    dtypeIds,
    model,
    transformer,
    ctx,
    ops,
    deviceIds,
    caps: { simd: false, f64: true, core: 'native', device: nativeDevice.name },
    canRunOp(device, op, dtypeId, shape) {
      return binding.poly_can_run_op(ctx, device, op, dtypeId, Array.from(shape || []))
    },
    destroy() {
      binding.poly_ctx_destroy(ctx)
    }
  }
}

const NATIVE_DEVICE_NAMES = new Set(['cpu', 'interp', 'x86', 'cuda', 'hip'])

function normalizeDeviceName(device) {
  let name = null
  if (device && device !== 'auto') name = String(device)
  else name = 'cpu'
  name = name.toLowerCase()
  if (name.startsWith('cpu:')) name = name.slice(4)
  return name
}

function resolveNativeDevice(binding, device) {
  const name = normalizeDeviceName(device)
  if (!NATIVE_DEVICE_NAMES.has(name)) {
    throw new Error(`polygrad: unsupported native device '${name}'`)
  }
  const id = binding.poly_device_by_name(name)
  if (!id) throw new Error(`polygrad: unknown native device '${name}'`)
  return { id, name: binding.poly_device_name(id) || name }
}

function makeDeviceIds(binding) {
  const names = ['auto', 'cpu', 'interp', 'x86', 'cuda', 'hip']
  const ids = {}
  for (const name of names) ids[name] = binding.poly_device_by_name(name)
  return ids
}

module.exports = { createNativeCore, checkNativeBinding }
