#include "error.h"
#include "runtime_webgpu.h"
#include "runtime/checked.h"

#ifndef __EMSCRIPTEN__

bool poly_webgpu_supports_float16(void) {
  return false;
}

bool poly_webgpu_supports_timing(void) {
  return false;
}

#else

#include "codegen/codegen.h"
#include "utils.h"

#include <emscripten.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char *wgsl;
  char *entry;
  uint8_t *writes;
  uintptr_t pipeline_id;
  int n_bindings;
} PolyWebGpuRunnerHandle;

/* Embedded JavaScript is not C; keep its operators out of clang-format. */
// clang-format off
EM_JS(int, js_webgpu_prepare_arithmetic_checks, (), {
  const st = Module.__polygradWebGpuState;
  if (!st || !st.device) return -1;
  if (!st.checkArithmetic) st.checkArithmetic = async buffer => {
    let staging = null;
    try {
      staging = st.device.createBuffer({size: 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      const encoder = st.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, 4);
      st.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const failed = new Uint32Array(staging.getMappedRange())[0] !== 0;
      staging.unmap();
      return failed ? Object.assign(new Error('integer division or remainder by zero or signed minimum/-1'), {polygradCode:'ARITHMETIC_DOMAIN'}) : null;
    } catch (error) {
      return error;
    } finally {
      if (staging) staging.destroy();
    }
  };
  return 0;
});

EM_JS(void, poly_webgpu_batch_begin, (), {
  const st = Module.__polygradWebGpuState;
  if (!st || !st.device) return;
  if (!st.batch) st.batch = {
    depth: 0, encoder: null, pass: null, retired: [], failed: false, scoped: false, dispatches: 0,
    arithmetic: null, error: null,
    closePass() { if (this.pass) { this.pass.end(); this.pass = null; } },
    flush(commit = true) {
      try {
        this.closePass();
        if (this.encoder && commit && !this.failed)
          st.device.queue.submit([this.encoder.finish()]);
      } catch (error) {
        this.error = this.error || error;
        this.failed = true;
      } finally {
        this.encoder = null;
        this.dispatches = 0;
        for (const buffer of this.retired) buffer.destroy();
        this.retired = [];
      }
      return !this.failed;
    },
    ensureScope() {
      if (!this.scoped) {
        st.device.pushErrorScope('internal');
        st.device.pushErrorScope('out-of-memory');
        st.device.pushErrorScope('validation');
        this.scoped = true;
      }
    },
    end(success, diagnostic = 0) {
      if (!success) this.failed = true;
      if (--this.depth) return this.failed ? -1 : 0;
      this.flush(success);
      const failed = this.failed, failure = this.error;
      this.error = null;
      this.failed = false;
      // One zero-initialized status buffer belongs to the outer batch, including
      // every submitted chunk. Keep it alive through mapping and never reset it
      // between dispatches: a later valid kernel must not erase an earlier fault.
      const arithmetic = this.arithmetic;
      this.arithmetic = null;
      let arithmeticCheck = null;
      if (arithmetic) {
        if (failed) arithmetic.destroy();
        else arithmeticCheck = st.checkArithmetic(arithmetic).finally(() => arithmetic.destroy());
      }
      if (!this.scoped && !arithmeticCheck) {
        if (failure) diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', failure);
        return failed ? -1 : 0;
      }
      const checks = this.scoped ?
        [st.device.popErrorScope(), st.device.popErrorScope(), st.device.popErrorScope()] : [];
      this.scoped = false;
      if (arithmeticCheck) checks.push(arithmeticCheck);
      // A rejected scope must still join pending arithmetic mapping before C
      // releases the admitted call's owners or another call enters Asyncify.
      return Promise.all(checks.map(check => Promise.resolve(check).catch(error =>
        error || new Error('WebGPU validation promise rejected')))).then(errors => {
        const error = failure || errors.find(error => error);
        if (error) diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', error);
        return failed || error ? -1 : 0;
      }, error => {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', failure || error);
        return -1;
      });
    },
    computePass() {
      this.ensureScope();
      // Submit bounded chunks so GPU execution can overlap further encoding.
      // Keep the call's error scopes open: earlier chunks may have written
      // state when a later chunk fails, but no result is published unchecked.
      if (this.dispatches >= 64) this.flush();
      if (!this.encoder) this.encoder = st.device.createCommandEncoder();
      if (!this.pass) this.pass = this.encoder.beginComputePass();
      this.dispatches++;
      return this.pass;
    }
  };
  if (st.batch.depth++ === 0) {
    st.batch.failed = false;
    st.batch.error = null;
  }
});

EM_JS(int, js_webgpu_batch_end, (int success, PolyDiagnostic *diagnostic), {
  // Synchronous Wasm/INTERP modules have no Asyncify runtime or GPU batch.
  if (typeof Asyncify !== 'undefined' && Asyncify.state === Asyncify.State.Rewinding)
    return Asyncify.handleAsync(() => {});
  const st = Module.__polygradWebGpuState, batch = st && st.batch;
  if (!batch || !batch.depth) return success ? 0 : -1;
  const result = batch.end(success, diagnostic);
  // Wasm/INTERP and nested batches must remain synchronous.
  return typeof result === 'number' ? result : Asyncify.handleAsync(() => result);
});

EM_JS(int, js_webgpu_supports_float16, (), {
  const st = Module.__polygradWebGpuState;
  return st && st.hasShaderF16 ? 1 : 0;
})

EM_JS(int, js_webgpu_supports_timing, (), {
  const st = Module.__polygradWebGpuState;
  return st && st.device && st.device.features.has('timestamp-query') ? 1 : 0;
})
// clang-format on

bool poly_webgpu_supports_float16(void) {
  return js_webgpu_supports_float16() != 0;
}

bool poly_webgpu_supports_timing(void) {
  return js_webgpu_supports_timing() != 0;
}

static PolyUOp *webgpu_program_kernel_body(PolyUOp *program) {
  if (!program || program->op != POLY_OP_PROGRAM || program->n_src < 1) return NULL;
  return program->src[0];
}

static const char *webgpu_program_source_text(PolyUOp *program) {
  if (!program || program->op != POLY_OP_PROGRAM || program->n_src < 3) return NULL;
  PolyUOp *source = program->src[2];
  if (!source || source->op != POLY_OP_SOURCE || source->arg.kind != POLY_ARG_STRING) return NULL;
  return source->arg.str;
}

static char *webgpu_strdup(const char *s) {
  if (!s) return NULL;
  size_t n = strlen(s) + 1;
  char *out = malloc(n);
  if (out) memcpy(out, s, n);
  return out;
}

static int webgpu_launch_dim_upper_bound(PolyCtx *ctx, PolyUOp *expr) {
  if (!expr) return 1;
  int64_t lo = 0, hi = 1;
  poly_uop_minmax(ctx, expr, &lo, &hi);
  if (hi <= 0) return 1;
  if (hi > INT32_MAX) return INT32_MAX;
  return (int)hi;
}

static void webgpu_extract_dims(PolyCtx *ctx, PolyUOp **lin, int n_lin, int grid[3], int local[3]) {
  grid[0] = 1;
  grid[1] = 1;
  grid[2] = 1;
  local[0] = 1;
  local[1] = 1;
  local[2] = 1;

  for (int i = 0; i < n_lin; i++) {
    if (lin[i]->op != POLY_OP_SPECIAL || !lin[i]->arg.str || lin[i]->n_src < 1) continue;
    const char *name = lin[i]->arg.str;
    int slen = (int)strlen(name);
    int dim_idx = (slen > 0) ? name[slen - 1] - '0' : 0;
    if (dim_idx < 0 || dim_idx > 2) dim_idx = 0;
    int bound = webgpu_launch_dim_upper_bound(ctx, lin[i]->src[0]);
    if (name[0] == 'l')
      local[dim_idx] = bound;
    else
      grid[dim_idx] = bound;
  }
}

static bool webgpu_dtype_is_unsupported(PolyDType dt) {
  PolyDType s = dt;
  /* tinygrad's WEBGPU dtype support excludes float64. WGSL has no normal f64
   * arithmetic path, so treating double as f32 here silently corrupts values. */
  return s.priority == POLY_FLOAT64.priority && s.bitsize == POLY_FLOAT64.bitsize;
}

static bool webgpu_graph_has_unsupported_dtype(PolyCtx *ctx, PolyUOp *root) {
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n_topo);
  bool unsupported = false;
  for (int i = 0; i < n_topo; i++) {
    if (webgpu_dtype_is_unsupported(topo[i]->dtype)) {
      unsupported = true;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return unsupported;
}

// clang-format off
EM_JS(uintptr_t, js_webgpu_create_buffer, (size_t nbytes, PolyDiagnostic *diagnostic), {
  try {
  const st = Module.__polygradWebGpuState;
  if (!st || !st.device) return 0;
  const id = st.nextBufferId++;
  const size = Math.max(4, Math.ceil(nbytes / 4) * 4);
  const buf = st.device.createBuffer({
    size,
    usage : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST |
        GPUBufferUsage.UNIFORM
  });
  st.buffers.set(id, buf);
  st.bufferSizes.set(id, size);
  if (!st.bufferOffsets) st.bufferOffsets = new Map();
  if (!st.bufferViews) st.bufferViews = new Set();
  st.bufferOffsets.set(id, 0);
  return id;
  } catch (error) { diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'buffer.webgpu.allocate', error); return 0; }
})

EM_JS(void, js_webgpu_destroy_buffer, (uintptr_t handle), {
  const st = Module.__polygradWebGpuState;
  if (!st) return;
  const buf = st.buffers.get(handle);
  const isView = st.bufferViews && st.bufferViews.has(handle);
  if (buf && !isView) {
    // Encoded commands retain resources only after submission.
    if (st.batch && st.batch.encoder) st.batch.retired.push(buf);
    else buf.destroy();
  }
  st.buffers.delete(handle);
  st.bufferSizes.delete(handle);
  if (st.bufferOffsets) st.bufferOffsets.delete(handle);
  if (st.bufferViews) st.bufferViews.delete(handle);
})

EM_JS(
    uintptr_t,
    js_webgpu_create_buffer_view,
    (uintptr_t base_handle, int byte_offset, int nbytes),
    {
      const st = Module.__polygradWebGpuState;
      if (!st || !st.device) return 0;
      const base = st.buffers.get(base_handle);
      if (!base) return 0;
      const baseOffset = st.bufferOffsets ? (st.bufferOffsets.get(base_handle) || 0) : 0;
      const baseSize = st.bufferSizes.get(base_handle) || 0;
      const off = Math.max(0, byte_offset | 0);
      const logical = Math.max(0, nbytes | 0);
      const size = Math.max(4, Math.ceil(logical / 4) * 4);
      if (off % 256 !== 0) return 0;
      if (logical <= 0 || off > baseSize || size > baseSize - off) return 0;
      if (!st.bufferOffsets) st.bufferOffsets = new Map();
      if (!st.bufferViews) st.bufferViews = new Set();
      const id = st.nextBufferId++;
      st.buffers.set(id, base);
      st.bufferOffsets.set(id, baseOffset + off);
      st.bufferSizes.set(id, size);
      st.bufferViews.add(id);
      return id;
    }
)

EM_JS(int, js_webgpu_write_buffer_from_wasm, (uintptr_t handle, const uint8_t *src, int nbytes, PolyDiagnostic *diagnostic), {
  try {
  const st = Module.__polygradWebGpuState;
  const buf = st && st.buffers.get(handle);
  if (!buf) return -1;
  const logical = Math.max(0, nbytes | 0);
  if (logical === 0) return 0;
  const writeBytes = Math.max(4, Math.ceil(logical / 4) * 4);
  /* WebGPU requires queue.writeBuffer data length to be a multiple of 4.
   * The GPU allocation is rounded up, but typed-array inputs can be uint8. */
  const data = new Uint8Array(writeBytes);
  data.set(HEAPU8.subarray(src >>> 0, (src >>> 0) + logical));
  const dstOffset = st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
  if (st.batch && !st.batch.flush()) return -1;
  st.device.queue.writeBuffer(buf, dstOffset, data);
  return 0;
  } catch (error) { diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'buffer.webgpu.write', error); return -1; }
})

EM_JS(int, js_webgpu_write_buffer_from_hostkey, (uintptr_t handle, uintptr_t src_key, int nbytes, PolyDiagnostic *diagnostic), {
  try {
  const st = Module.__polygradWebGpuState;
  const buf = st && st.buffers.get(handle);
  const map = Module.__polygradHostBuffers;
  // Host keys are wasm32 addresses, not signed JavaScript integers.
  const src = map && map.get(String(src_key >>> 0));
  if (!buf || !src) return -1;
  const logical = Math.max(0, nbytes | 0);
  if (logical === 0) return 0;
  const writeBytes = Math.max(4, Math.ceil(logical / 4) * 4);
  /* Browser HOST buffers are JS-owned TypedArrays. Pad the upload bytes, not
   * the logical tensor size, so readback still returns exactly nbytes. */
  const copyBytes = Math.min(logical, src.byteLength);
  const data = new Uint8Array(writeBytes);
  data.set(new Uint8Array(src.buffer, src.byteOffset, copyBytes));
  const dstOffset = st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
  if (st.batch && !st.batch.flush()) return -1;
  st.device.queue.writeBuffer(buf, dstOffset, data);
  return 0;
  } catch (error) { diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'buffer.webgpu.write', error); return -1; }
})

EM_ASYNC_JS(int, js_webgpu_read_buffer, (uintptr_t dst, uintptr_t handle, int nbytes, int host_key, uintptr_t items, int count, uintptr_t execution_status, PolyDiagnostic *diagnostic), {
  let checks = null;
  try {
  const st = await Module.__polygradEnsureWebGPU();
  // Only the combined Model call closes its outer execution batch here. Pop
  // before readback commands: a mapping failure is not an execution failure.
  checks = execution_status ? Promise.resolve(st.batch && st.batch.depth ? st.batch.end(true, diagnostic) : 0) : null;
  const reads = [];
  let copyBytes = 0;
  // Snapshot descriptors before waiting. Destinations and source storage remain
  // owned by the admitted C call; only heap views must be refreshed after await.
  const entries = items ? count : 1;
  for (let i = 0; i < entries; i++) {
    let address = dst >>> 0, key = handle >>> 0, logical = nbytes, host = host_key;
    if (items) {
      const p = (items >>> 2) + i * 3;
      address = HEAPU32[p]; key = HEAPU32[p + 1]; logical = HEAPU32[p + 2]; host = 0;
    }
    if (!Number.isSafeInteger(logical) || logical < 0) return -1;
    if (!logical) continue;
    const src = st.buffers.get(key);
    const target = host && Module.__polygradHostBuffers && Module.__polygradHostBuffers.get(String(address));
    if (!src || (host && !target)) return -1;
    const offset = Math.ceil(copyBytes / 8) * 8, size = Math.ceil(logical / 4) * 4;
    const srcOffset = st.bufferOffsets ? (st.bufferOffsets.get(key) || 0) : 0;
    if (Number.isFinite(src.size) && srcOffset + size > src.size) return -1;
    if (!host && Number.isFinite(HEAPU8.byteLength) && address + logical > HEAPU8.byteLength) return -1;
    copyBytes = offset + size;
    reads.push({address, logical, src, srcOffset, offset, size, target});
  }
  if (!reads.length) return 0;
  if (!Number.isSafeInteger(copyBytes)) return -1;
  // An aggregate larger than one GPUBuffer is still a valid set of reads.
  // Return a capacity-only fallback signal before submitting or publishing.
  if (st.device.limits && copyBytes > st.device.limits.maxBufferSize) return items ? 1 : -1;
  if (st.batch && !st.batch.flush()) return -1;
  // Keep one idle allocation, not a pool. Large transfers remain temporary.
  // Detach while mapping: neither nested reads nor returned arrays may alias it.
  const reusable = st.submissionPolicy !== 'separate-fresh' && copyBytes <= 1024 * 1024;
  let staging = reusable ? st.readbackStaging : null;
  if (reusable) st.readbackStaging = null;
  let success = false;
  try {
    if (staging && staging.size < copyBytes) { staging.destroy(); staging = null; }
    if (!staging) staging = st.device.createBuffer(
        {size : copyBytes, usage : GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST}
    );
    const enc = st.device.createCommandEncoder();
    for (const r of reads) enc.copyBufferToBuffer(r.src, r.srcOffset, staging, r.offset, r.size);
    st.device.queue.submit([enc.finish()]);
    const mappedReady = staging.mapAsync(GPUMapMode.READ, 0, copyBytes);
    const [execution] = await Promise.all([checks, mappedReady]);
    if (execution) return -1;
    const mapped = staging.getMappedRange(0, copyBytes);
    for (const r of reads) {
      if (r.target) {
        const out = new Uint8Array(r.target.buffer, r.target.byteOffset, Math.min(r.logical, r.target.byteLength));
        out.set(new Uint8Array(mapped, r.offset, out.byteLength));
      } else {
        // Resolve the current heap after the await: Wasm memory may have grown.
        HEAPU8.set(new Uint8Array(mapped, r.offset, r.logical), r.address);
      }
    }
    staging.unmap();
    success = true;
    return 0;
  } finally {
    if (success && reusable && !st.readbackStaging) st.readbackStaging = staging;
    else if (staging) staging.destroy();
  }
  } catch (error) {
    // A rejected EM_ASYNC_JS promise leaves C suspended. Initialization and
    // descriptor errors must return the same numeric status as mapping errors.
    // Mapping can reject before the preceding execution scope resolves. Join
    // that scope first so a secondary read failure cannot hide a dispatch cause.
    if (checks) {
      try { await checks; } catch (executionError) {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', executionError);
      }
    }
    diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'buffer.webgpu.read', error);
    return -1;
  } finally {
    // Even descriptor/allocation/map failure must finish validation before C
    // releases storage or allows another call into the Asyncify runtime.
    if (execution_status) {
      let status = -1;
      try {
        // Initialization can fail with a Model execution batch already open.
        const st = Module.__polygradWebGpuState;
        status = await (checks || (st && st.batch && st.batch.depth ? st.batch.end(true, diagnostic) : 0));
      } catch (error) {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', error);
      }
      HEAP32[execution_status >>> 2] = status;
    }
  }
})

EM_JS(
    int,
    js_webgpu_copy_buffer_to_buffer,
    (uintptr_t dst_handle, uintptr_t src_handle, int nbytes, PolyDiagnostic *diagnostic),
    {
  try {
      const st = Module.__polygradWebGpuState;
      const dst = st && st.buffers.get(dst_handle);
      const src = st && st.buffers.get(src_handle);
      if (!dst || !src) return -1;
      if (st.batch && !st.batch.flush()) return -1;
      const logical = Math.max(0, nbytes | 0);
      if (logical === 0) return 0;
      const copyBytes = Math.max(4, Math.ceil(logical / 4) * 4);
      const dstSize = st.bufferSizes.get(dst_handle) || copyBytes;
      const srcSize = st.bufferSizes.get(src_handle) || copyBytes;
      const dstOffset = st.bufferOffsets ? (st.bufferOffsets.get(dst_handle) || 0) : 0;
      const srcOffset = st.bufferOffsets ? (st.bufferOffsets.get(src_handle) || 0) : 0;
      const enc = st.device.createCommandEncoder();
      enc.copyBufferToBuffer(src, srcOffset, dst, dstOffset, Math.min(copyBytes, dstSize, srcSize));
      st.device.queue.submit([enc.finish()]);
      return 0;
      } catch (error) { diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'buffer.webgpu.copy', error); return -1; }
}
)

EM_JS(int, js_webgpu_memset_zero_impl, (uintptr_t handle, int nbytes), {
  const st = Module.__polygradWebGpuState;
  const buf = st && st.buffers.get(handle);
  if (!buf) return -1;
  const logical = Math.max(0, nbytes | 0);
  if (logical === 0) return 0;
  const writeBytes = Math.max(4, Math.ceil(logical / 4) * 4);
  const dstOffset = st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
  /* Zero the rounded allocation. Later copy/read calls may use rounded WebGPU
   * transfer sizes even when the logical tensor byte count is smaller. */
  if (st.batch && !st.batch.flush()) return -1;
  st.device.queue.writeBuffer(buf, dstOffset, new Uint8Array(writeBytes));
  return 0;
})

EM_JS(
    uintptr_t,
    js_webgpu_get_or_create_pipeline,
    (const char *wgsl_ptr, const char *entry_ptr, int n_args, int n_params, int arithmetic_checks,
     int debug_level, int cache,
     int lx, int ly, int lz, PolyDiagnostic *diagnostic),
    {
      if (Asyncify.state === Asyncify.State.Rewinding)
        return Asyncify.handleAsync(() => {});
      const t0 = performance.now();
      const st = Module.__polygradWebGpuState;
      if (!st || !st.device) {
        if (debug_level >= 1)
          console.log('[polygrad:webgpu:pipeline] WebGPU device is not initialized');
        return 0;
      }
      const wgsl = UTF8ToString(wgsl_ptr);
      const entry = UTF8ToString(entry_ptr);
      const key = wgsl + '::' + entry + '::' + n_args + '::' + n_params;
      const cached = cache ? st.pipelineKeyToId.get(key) : 0;
      if (cached) {
        st.pipelines.get(cached).refs++;
        if (debug_level >= 7) {
          console.log(`[polygrad:webgpu:pipeline] hit entry=${entry} id=${cached} wgsl=${wgsl.length}`);
        }
        return cached;
      }
      const limits = st.device.limits;
      if (lx < 1 || ly < 1 || lz < 1 ||
          lx > limits.maxComputeWorkgroupSizeX || ly > limits.maxComputeWorkgroupSizeY ||
          lz > limits.maxComputeWorkgroupSizeZ || lx * ly * lz > limits.maxComputeInvocationsPerWorkgroup ||
          n_params + arithmetic_checks > limits.maxStorageBuffersPerShaderStage ||
          n_args - n_params + 1 > limits.maxUniformBuffersPerShaderStage) {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'compile.webgpu', new Error('kernel exceeds WebGPU workgroup or binding limits'));
        return 0;
      }
      if (debug_level >= 7) {
        console.log(
      `[polygrad:webgpu:pipeline] miss entry=${entry} wgsl=${wgsl.length} ` +
      `n_args=${n_args} n_params=${n_params}`);
      }

      let shaderModule;
      let bindGroupLayout;
      let pipeline;
      // Synchronous creation can return an invalid object without throwing.
      // Await its error scopes before registration or any dispatch, including
      // BEAM timing. Pop every scope before yielding so scopes cannot overlap.
      return Asyncify.handleAsync(async () => {
      let failure = null;
      st.device.pushErrorScope('internal');
      st.device.pushErrorScope('out-of-memory');
      st.device.pushErrorScope('validation');
      try {
        shaderModule = st.device.createShaderModule({code : wgsl});
        const entries =
            [ {binding : 0, visibility : GPUShaderStage.COMPUTE, buffer : {type : 'uniform'}} ];
        for (let i = 0; i < n_args; i++) {
          entries.push({
            binding : i + 1,
            visibility : GPUShaderStage.COMPUTE,
            buffer : {type : i < n_params ? 'storage' : 'uniform'}
          });
        }
        if (arithmetic_checks) entries.push({binding: n_args + 1,
          visibility: GPUShaderStage.COMPUTE, buffer: {type: 'storage'}});
        bindGroupLayout = st.device.createBindGroupLayout({entries});
        const pipelineLayout =
            st.device.createPipelineLayout({bindGroupLayouts : [bindGroupLayout]});
        pipeline = st.device.createComputePipeline(
            {layout : pipelineLayout, compute : {module : shaderModule, entryPoint : entry}}
        );
      } catch (err) {
        failure = err;
      }
      const errors = await Promise.all([
        st.device.popErrorScope(), st.device.popErrorScope(), st.device.popErrorScope()
      ]).catch(error => [error]);
      failure = failure || errors.find(error => error);
      if (failure) {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'compile.webgpu', failure);
        if (debug_level >= 4)
          console.log(
              '[polygrad:webgpu:shader] WGSL source for failed pipeline ' + entry + ':\n' + wgsl
          );
        return 0;
      }

      const id = st.nextPipelineId++;
      st.pipelines.set(id, {pipeline, bindGroupLayout, entry, wgsl, arithmeticChecks: !!arithmetic_checks,
                            refs: 1, key: cache ? key : null});
      if (cache) st.pipelineKeyToId.set(key, id);
      if (debug_level >= 7) {
        console.log(
      `[polygrad:webgpu:pipeline] ready entry=${entry} id=${id} ` +
      `ms=${(performance.now() - t0).toFixed(3)}`);
      }
      return id;
      });
    }
)

// A runner handle owns one reference. Borrowed C runners share the handle,
// while different handles can compile to the same WGSL and binding layout.
EM_JS(void, js_webgpu_release_pipeline, (uintptr_t id), {
  const st = Module.__polygradWebGpuState;
  const rec = st && st.pipelines.get(id);
  if (!rec || --rec.refs) return;
  if (rec.key !== null && st.pipelineKeyToId.get(rec.key) === id)
    st.pipelineKeyToId.delete(rec.key);
  st.pipelines.delete(id);
});

EM_JS(
    int,
    js_webgpu_dispatch,
    (uintptr_t pipeline_id,
     const uintptr_t *args,
     int n_args,
     int n_params,
     const uint8_t *writes,
     int gx,
     int gy,
     int gz,
     int debug_level,
     double *elapsed_us, int timing_repeats, PolyDiagnostic *diagnostic),
    {
      // Rewinding reenters this import to retrieve its completed result; do not
      // allocate uniforms or submit the timed/debug launch a second time.
      if (Asyncify.state === Asyncify.State.Rewinding)
        return Asyncify.handleAsync(() => {});
      const st = Module.__polygradWebGpuState;
      if (!st || !st.device) return -2;
      const rec = st.pipelines.get(pipeline_id);
      if (!rec) return -2;
      const maxGrid = st.device.limits.maxComputeWorkgroupsPerDimension;
      if (gx < 1 || gy < 1 || gz < 1 || gx > maxGrid || gy > maxGrid || gz > maxGrid) return -2;
      // Pinned WebGPU wait uses device timestamps, not queue wall time.
      if (elapsed_us && !st.device.features.has('timestamp-query')) return -2;
      // Bind-group and temporary-buffer validation belongs to this batch too,
      // including the first dispatch, before a compute pass exists.
      if (st.batch && st.batch.depth) st.batch.ensureScope();

      const bgEntries = [ {binding : 0, resource : {buffer : st.infinityBuf}} ];
      const tempUniforms = [];
      const tempCopies = [];
      let querySet = null, queryBuffer = null, queryReadback = null;
      let arithmeticBuffer = null, arithmeticOwned = false;
      const adaptiveTiming = elapsed_us && timing_repeats < 0;
      let repeats = adaptiveTiming ? 1 : Math.max(1, timing_repeats);
      let timingGroups = null;
      let deferredCleanup = false;
      // -2 is POLY_RUNNER_NOT_STARTED. Scratch copies do not modify model state.
      let submitted = false;
      const cleanup = () => {
        if (arithmeticOwned && arithmeticBuffer) arithmeticBuffer.destroy();
        if (queryReadback) queryReadback.destroy();
        if (queryBuffer) queryBuffer.destroy();
        if (querySet) querySet.destroy();
        // WebGPU defers reclamation until already-submitted uses complete
        // (spec section Buffer Destruction). No queue fence is needed here.
        for (const buf of [...tempUniforms, ...tempCopies]) {
          if (st.batch && st.batch.encoder) st.batch.retired.push(buf);
          else buf.destroy();
        }
      };
      try {
      // wasm32 addresses above 2 GiB must stay unsigned when indexing heap views.
      const paramHandles = [];
      const resources = [];
      for (let i = 0; i < n_params; i++) {
        const handle = HEAPU32[(args >>> 2) + i];
        paramHandles.push(handle);
        const buf = st.buffers.get(handle);
        if (!buf) return -2;
        const offset = st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
        const size = st.bufferSizes.get(handle) || 0;
        resources.push({buffer: buf, offset, size});
      }
      const overlaps = (a, b) => a.buffer === b.buffer &&
        a.offset < b.offset + b.size && b.offset < a.offset + a.size;
      for (let i = 0; i < n_params; i++) {
        let resource = resources[i];
        // Pinned WGSL declares all storage read_write. Snapshot only genuine
        // inputs that overlap another binding, using ProgramInfo rather than
        // assuming slot zero is the sole output. Keep every write on its original
        // storage. Different view handles can share the same GPUBuffer/range.
        const writable = HEAPU8[(writes >>> 0) + i];
        if (!writable && resources.some((other, j) => j !== i &&
            (j < i || HEAPU8[(writes >>> 0) + j]) && overlaps(resource, other))) {
          if (st.batch && !st.batch.flush()) return -2;
          const copyBuf = st.device.createBuffer({
            size: resource.size,
            usage : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
          });
          tempCopies.push(copyBuf);
          const copyEnc = st.device.createCommandEncoder();
          copyEnc.copyBufferToBuffer(resource.buffer, resource.offset, copyBuf, 0, resource.size);
          st.device.queue.submit([copyEnc.finish()]);
          resource = resources[i] = {buffer: copyBuf, offset: 0, size: resource.size};
        }
        bgEntries.push({binding : i + 1, resource});
      }

      for (let i = n_params; i < n_args; i++) {
        const valuePtr = HEAPU32[(args >>> 2) + i];
        const value = HEAP32[valuePtr >>> 2];
        const ubuf = st.device.createBuffer(
            {size : 4, usage : GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST}
        );
        st.device.queue.writeBuffer(ubuf, 0, new Int32Array([value]));
        tempUniforms.push(ubuf);
        bgEntries.push({binding : i + 1, resource : {buffer : ubuf}});
      }
      if (rec.arithmeticChecks) {
        const batched = !elapsed_us && debug_level < 8 && st.batch && st.batch.depth;
        arithmeticBuffer = batched ? st.batch.arithmetic : null;
        if (!arithmeticBuffer) {
          arithmeticBuffer = st.device.createBuffer({size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
          if (batched) st.batch.arithmetic = arithmeticBuffer;
          else arithmeticOwned = true;
        }
        bgEntries.push({binding: n_args + 1, resource: {buffer: arithmeticBuffer}});
      }

      if (debug_level >= 7) {
        const desc =
            paramHandles
                .map(
                    (handle, i) =>
                                  {
                                    const size = st.bufferSizes.get(handle) || 0;
                                    const offset =
                                        st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
                                    return `p${i} = h${handle} + ${offset}[${size}]`;
                                  }
                )
                .join(' ');
        console.log(
      `[polygrad:webgpu:dispatch] entry=${rec.entry} pipeline=${pipeline_id} ` +
      `grid=${gx},${gy},${gz} n_params=${n_params} n_args=${n_args} ${desc}`);
      }

      const dumpInputs = async () => {
        const dumpBuffer = async (handle, label) => {
          const src = st.buffers.get(handle);
          const nbytes = st.bufferSizes.get(handle) || 0;
          const offset = st.bufferOffsets ? (st.bufferOffsets.get(handle) || 0) : 0;
          const dumpBytes = Math.min(nbytes, 64);
          if (!src || dumpBytes <= 0) return;
          const staging = st.device.createBuffer({
            size : Math.max(4, (dumpBytes + 3) & ~3),
            usage : GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
          });
          const enc = st.device.createCommandEncoder();
          enc.copyBufferToBuffer(src, offset, staging, 0, dumpBytes);
          st.device.queue.submit([enc.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const mapped = staging.getMappedRange();
          const u8 = Array.from(new Uint8Array(mapped, 0, dumpBytes));
          const wordCount = Math.floor(dumpBytes / 4);
          const f32 = Array.from(new Float32Array(mapped, 0, wordCount));
          const i32 = Array.from(new Int32Array(mapped, 0, wordCount));
          console.log(
        `[polygrad:webgpu:buffer] ${label} handle=${handle} nbytes=${nbytes} ` +
        `i32=${JSON.stringify(i32)} f32=${JSON.stringify(f32)} u8=${JSON.stringify(u8)}`);
          staging.unmap();
          staging.destroy();
        };
        for (let i = 0; i < paramHandles.length; i++) {
          const handle = paramHandles[i];
          const size = st.bufferSizes.get(handle) || 0;
          if (size <= 64)
            await dumpBuffer(
                handle, `param${i}`
            );
        }
      };

      const submit = () => {
      const bindGroup =
          st.device.createBindGroup({layout : rec.bindGroupLayout, entries : bgEntries});

      if (!elapsed_us && debug_level < 8 && st.batch && st.batch.depth) {
        if (st.batch.failed) throw new Error('earlier WebGPU batch submission failed');
        const pass = st.batch.computePass();
        pass.setPipeline(rec.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(gx, gy, gz);
        submitted = true;
        // Only submission/staging policy changes. The enclosing call retains
        // its error scopes until every dispatch and any readback is checked.
        if (st.submissionPolicy === 'separate-fresh' && !st.batch.flush())
          throw new Error('WebGPU batch flush failed');
        return;
      }
      if (st.batch && !st.batch.flush()) throw new Error('WebGPU batch flush failed');

      const encoder = st.device.createCommandEncoder();
      if (adaptiveTiming && !timingGroups) {
        timingGroups = [bindGroup];
        const bytes = bgEntries.slice(1, n_params + 1).reduce((n, e) => n + e.resource.size, 0);
        // WebGPU exposes no L2 size. Rotate up to 32 MiB (at most 16 banks)
        // on disposable BEAM storage, not model weights. This limits cache-hot
        // bias for small matrices without allocating proportional to repeats.
        const banks = bytes > 0 ? Math.min(16, Math.ceil((32 * 1024 * 1024) / bytes)) : 1;
        for (let bank = 1; bank < banks; bank++) {
          const entries = bgEntries.map((entry, i) => {
            if (i === 0 || i > n_params) return entry;
            const src = entry.resource;
            const buffer = st.device.createBuffer({size: src.size,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
            tempCopies.push(buffer);
            encoder.copyBufferToBuffer(src.buffer, src.offset || 0, buffer, 0, src.size);
            return {binding: entry.binding, resource: {buffer, offset: 0, size: src.size}};
          });
          timingGroups.push(st.device.createBindGroup({layout: rec.bindGroupLayout, entries}));
        }
      }
      const passDescriptor = {};
      if (elapsed_us && !querySet) {
        querySet = st.device.createQuerySet({type: 'timestamp', count: 2});
        queryBuffer = st.device.createBuffer({size: 16,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
        queryReadback = st.device.createBuffer({size: 16,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      }
      if (elapsed_us) passDescriptor.timestampWrites = {querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1};
      const pass = encoder.beginComputePass(passDescriptor);
      pass.setPipeline(rec.pipeline);
      pass.setBindGroup(0, bindGroup);
      for (let i = 0; i < (elapsed_us ? repeats : 1); i++) {
        if (timingGroups) pass.setBindGroup(0, timingGroups[i % timingGroups.length]);
        pass.dispatchWorkgroups(gx, gy, gz);
      }
      pass.end();
      if (elapsed_us) {
        encoder.resolveQuerySet(querySet, 0, 2, queryBuffer, 0);
        encoder.copyBufferToBuffer(queryBuffer, 0, queryReadback, 0, 16);
      }
      const commands = encoder.finish();
      submitted = true;
      st.device.queue.submit([commands]);
      };

      // Ordinary launches only enqueue, like pinned WebGPUProgram(wait=False).
      // Keep Asyncify for actual host readback: diagnostics and BEAM timestamps.
      if (elapsed_us || debug_level >= 8 || arithmeticOwned) {
        deferredCleanup = true;
        return Asyncify.handleAsync(async () => {
          try {
            if (st.batch && !st.batch.flush()) throw new Error('WebGPU batch flush failed');
            if (debug_level >= 8) await dumpInputs();
            // Calibrate once, then refine at loaded clocks. Each timed sample
            // targets 4 ms, capped at 128 dispatches; slow kernels still run once.
            for (let round = 0; round < (adaptiveTiming ? 3 : 1); round++) {
            st.device.pushErrorScope('internal');
            st.device.pushErrorScope('out-of-memory');
            st.device.pushErrorScope('validation');
            let failure = null;
            try { submit(); } catch (error) { failure = error; }
            const arithmeticCheck = !failure && arithmeticOwned ? st.checkArithmetic(arithmeticBuffer) : null;
            const errors = await Promise.all([
              st.device.popErrorScope(), st.device.popErrorScope(), st.device.popErrorScope(), arithmeticCheck
            ].map(check => Promise.resolve(check).catch(error =>
              error || new Error('WebGPU validation promise rejected'))));
            failure = failure || errors.find(error => error);
            if (failure) throw failure;
            if (elapsed_us) {
              await queryReadback.mapAsync(GPUMapMode.READ);
              const times = new BigUint64Array(queryReadback.getMappedRange());
              const measured = Number(times[1] - times[0]) / (1000 * repeats);
              queryReadback.unmap();
              if (!(measured > 0) || !Number.isFinite(measured)) throw new Error('invalid WebGPU timing sample');
              if (!adaptiveTiming || round === 2) HEAPF64[elapsed_us >>> 3] = measured;
              if (adaptiveTiming) repeats = Math.max(1, Math.min(128, Math.ceil(4000 / measured)));
            }
            }
            return 0;
          } catch (error) {
            diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', error);
            return submitted ? -1 : -2;
          } finally { cleanup(); }
        });
      }
      submit();
      return 0;
      } catch (error) {
        diagnostic && Module.__polygradWriteWebGpuDiagnostic(diagnostic, 'execute.webgpu', error);
        return submitted ? -1 : -2;
      } finally {
      if (!deferredCleanup) cleanup();
      }
    }
)
// clang-format on

void *poly_webgpu_alloc_checked(size_t nbytes, PolyDiagnostic *diagnostic) {
  uintptr_t handle = js_webgpu_create_buffer(nbytes, diagnostic);
  return handle ? (void *)handle : NULL;
}
static void *webgpu_alloc(size_t nbytes, void *dev_ctx) {
  (void)dev_ctx;
  return poly_webgpu_alloc_checked(nbytes, NULL);
}

static void webgpu_free(const PolyBuffer *buffer, void *dev_ctx) {
  (void)dev_ctx;
  if (!buffer || !buffer->ptr) return;
  js_webgpu_destroy_buffer((uintptr_t)buffer->ptr);
}

static int webgpu_copy_in_checked(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    PolyDiagnostic *diagnostic
) {
  if (!dst || !dst->ptr || !src) return -1;
  if (src->device == POLY_DEVICE_HOST) {
    if (src->ptr)
      return js_webgpu_write_buffer_from_wasm(
          (uintptr_t)dst->ptr, (const uint8_t *)src->ptr, (int)nbytes, diagnostic
      );
    return js_webgpu_write_buffer_from_hostkey(
        (uintptr_t)dst->ptr, (uintptr_t)(src->src ? src->src : src), (int)nbytes, diagnostic
    );
  }
  return js_webgpu_write_buffer_from_wasm(
      (uintptr_t)dst->ptr, (const uint8_t *)src->ptr, (int)nbytes, diagnostic
  );
}
static int webgpu_copy_in(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    void *dev_ctx
) {
  (void)dev_ctx;
  return webgpu_copy_in_checked(dst, src, nbytes, NULL);
}

static int webgpu_copy_out_checked(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    PolyDiagnostic *diagnostic
) {
  if (!dst || !src || !src->ptr) return -1;
  if (dst->device == POLY_DEVICE_HOST) {
    if (dst->ptr)
      return js_webgpu_read_buffer(
          (uintptr_t)dst->ptr, (uintptr_t)src->ptr, (int)nbytes, 0, 0, 0, 0, diagnostic
      );
    return js_webgpu_read_buffer(
        (uintptr_t)(dst->src ? dst->src : dst), (uintptr_t)src->ptr, (int)nbytes, 1, 0, 0, 0,
        diagnostic
    );
  }
  return js_webgpu_read_buffer(
      (uintptr_t)dst->ptr, (uintptr_t)src->ptr, (int)nbytes, 0, 0, 0, 0, diagnostic
  );
}
static int webgpu_copy_out(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    void *dev_ctx
) {
  (void)dev_ctx;
  return webgpu_copy_out_checked(dst, src, nbytes, NULL);
}

int poly_webgpu_read_buffers_checked(
    const PolyBuffer **srcs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution_status,
    PolyDiagnostic *diagnostic
) {
  if (execution_status) *execution_status = -1;
  if (n < 0 || (n && (!srcs || !dsts || !sizes)) || (size_t)n > SIZE_MAX / (3 * sizeof(uint32_t)))
    return -1;
  if (!n) {
    if (execution_status) *execution_status = js_webgpu_batch_end(1, diagnostic);
    return execution_status ? *execution_status : 0;
  }
  uint32_t *items = calloc((size_t)n * 3, sizeof(*items));
  if (!items) {
    if (execution_status) *execution_status = js_webgpu_batch_end(1, diagnostic);
    return -1;
  }
  int rc = -1;
  for (int i = 0; i < n; i++) {
    if (!sizes[i]) continue;
    if (!srcs[i] || !srcs[i]->ptr || !dsts[i]) {
      if (execution_status) *execution_status = js_webgpu_batch_end(1, diagnostic);
      goto done;
    }
    items[3 * i] = (uintptr_t)dsts[i];
    items[3 * i + 1] = (uintptr_t)srcs[i]->ptr;
    items[3 * i + 2] = sizes[i];
  }
  rc = js_webgpu_read_buffer(
      0, 0, 0, 0, (uintptr_t)items, n, (uintptr_t)execution_status, diagnostic
  );
  if (rc == 1) {
    rc = execution_status ? *execution_status : 0;
    for (int i = 0; i < n && !rc; i++)
      if (sizes[i])
        rc = js_webgpu_read_buffer(
            items[3 * i], items[3 * i + 1], items[3 * i + 2], 0, 0, 0, 0, diagnostic
        );
  }
done:
  free(items);
  return rc;
}

static int webgpu_copy_between_checked(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    PolyDiagnostic *diagnostic
) {
  if (!dst || !src || !dst->ptr || !src->ptr) return -1;
  return js_webgpu_copy_buffer_to_buffer(
      (uintptr_t)dst->ptr, (uintptr_t)src->ptr, (int)nbytes, diagnostic
  );
}
static int webgpu_copy_between(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    void *dev_ctx
) {
  (void)dev_ctx;
  return webgpu_copy_between_checked(dst, src, nbytes, NULL);
}

static const PolyAllocator POLY_WEBGPU_ALLOCATOR = {
    .alloc = webgpu_alloc,
    .free = webgpu_free,
    .copy_in = webgpu_copy_in,
    .copy_out = webgpu_copy_out,
    .copy_between = webgpu_copy_between,
    .dev_ctx = NULL,
    .host_addressable = false,
};

int poly_webgpu_memset_zero(uintptr_t handle, size_t nbytes) {
  return js_webgpu_memset_zero_impl(handle, (int)nbytes);
}

uintptr_t poly_webgpu_create_buffer_view(uintptr_t base_handle, size_t byte_offset, size_t nbytes) {
  if (byte_offset > (size_t)INT32_MAX || nbytes > (size_t)INT32_MAX) return 0;
  return js_webgpu_create_buffer_view(base_handle, (int)byte_offset, (int)nbytes);
}

char *poly_webgpu_render_source(PolyCtx *ctx, PolyUOp *program, const char *fn_name) {
  PolyUOp *scheduled_root = webgpu_program_kernel_body(program);
  if (!scheduled_root) return NULL;
  if (webgpu_graph_has_unsupported_dtype(ctx, scheduled_root)) {
    fprintf(stderr, "polygrad: webgpu: float64 kernels are not supported\n");
    return NULL;
  }

  int n_lin = 0;
  bool lin_owned = false;
  PolyUOp *linear = poly_program_linear(program);
  PolyUOp **lin = NULL;
  if (linear) {
    n_lin = linear->n_src;
    lin = linear->src;
  } else {
    lin = poly_do_linearize(ctx, scheduled_root, &n_lin);
    lin_owned = true;
  }
  if (!lin) return NULL;

  char *wgsl = poly_render_wgsl(ctx, lin, n_lin, fn_name);
  if (lin_owned) free(lin);
  return wgsl;
}

int poly_webgpu_lower_item(PolyCtx *ctx, PolyUOp *program, const char *fn_name, PolyRunner *out) {
  PolyUOp *scheduled_root = webgpu_program_kernel_body(program);
  const PolyProgramInfo *info = poly_program_info(ctx, program);
  if (!scheduled_root || !info) return -1;
  bool timing = poly_debug_at_least(7);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:webgpu:lower] begin fn=%s root=%p\n", fn_name, (void *)scheduled_root
    );
    fflush(stderr);
  }
  if (webgpu_graph_has_unsupported_dtype(ctx, scheduled_root)) {
    fprintf(stderr, "polygrad: webgpu: float64 kernels are not supported\n");
    return -1;
  }
  double t_check = timing ? poly_now_ms() : 0.0;

  int n_lin = 0;
  bool lin_owned = false;
  PolyUOp *linear = poly_program_linear(program);
  PolyUOp **lin = NULL;
  if (linear) {
    n_lin = linear->n_src;
    lin = linear->src;
  } else {
    lin = poly_do_linearize(ctx, scheduled_root, &n_lin);
    lin_owned = true;
  }
  if (!lin) return -1;
  double t_lin = timing ? poly_now_ms() : 0.0;

  int grid[3], local[3];
  webgpu_extract_dims(ctx, lin, n_lin, grid, local);

  /* Imported programs may retain source from before checked arithmetic was
   * added. Re-render flagged bodies so the private binding matches this runner. */
  bool arithmetic_checks = poly_program_checks_arithmetic(ctx, program);
  const char *source = arithmetic_checks ? NULL : webgpu_program_source_text(program);
  char *wgsl = source ? webgpu_strdup(source) : poly_render_wgsl(ctx, lin, n_lin, fn_name);
  if (lin_owned) free(lin);
  if (!wgsl) return -1;
  double t_render = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr,
        "[polygrad:webgpu:lower] rendered fn=%s lin=%d wgsl=%zu grid=%d,%d,%d local=%d,%d,%d "
        "check=%.3fms lin=%.3fms render=%.3fms\n",
        fn_name, n_lin, strlen(wgsl), grid[0], grid[1], grid[2], local[0], local[1], local[2],
        t_check - t0, t_lin - t_check, t_render - t_lin
    );
    fflush(stderr);
  }
  if (poly_dump_kernels_enabled())
    fprintf(stderr, "=== WEBGPU KERNEL %s ===\n%s\n=== END ===\n", fn_name, wgsl);

  PolyWebGpuRunnerHandle *wh = calloc(1, sizeof(PolyWebGpuRunnerHandle));
  if (!wh) {
    free(wgsl);
    return -1;
  }
  wh->wgsl = wgsl;
  wh->writes = calloc((size_t)(info->n_globals ? info->n_globals : 1), 1);
  wh->entry = malloc(strlen(fn_name) + 1);
  if (wh->entry) strcpy(wh->entry, fn_name);
  if (!wh->entry || !wh->writes) {
    free(wh->writes);
    free(wh->entry);
    free(wh->wgsl);
    free(wh);
    return -1;
  }
  for (int i = 0; i < info->n_globals; i++)
    for (int j = 0; j < info->n_outs; j++)
      if (info->globals[i] == info->outs[j]) wh->writes[i] = 1;

  out->kind = POLY_RUNNER_COMPILED;
  out->arithmetic_checks = arithmetic_checks;
  out->handle = wh;
  out->handle_size = (int)(sizeof(*wh) + strlen(wgsl) + strlen(fn_name) + 1 + info->n_globals);
  out->grid[0] = grid[0];
  out->grid[1] = grid[1];
  out->grid[2] = grid[2];
  out->block[0] = local[0];
  out->block[1] = local[1];
  out->block[2] = local[2];
  return 0;
}

int poly_webgpu_execute_checked(
    PolyRunner *runner,
    void **args,
    int n_args,
    PolyDiagnostic *diagnostic
) {
  if (!runner || !runner->handle) return POLY_RUNNER_NOT_STARTED;
  /* WGSL uniforms remain 32-bit; widening host vals must not silently
   * truncate an unsupported value or submit a partially prepared call. */
  for (int i = runner->n_params; i < n_args; i++) {
    if (!args[i]) return POLY_RUNNER_NOT_STARTED;
    int64_t value = *(const int64_t *)args[i];
    if (value < INT32_MIN || value > UINT32_MAX) return POLY_RUNNER_NOT_STARTED;
  }
  PolyWebGpuRunnerHandle *wh = (PolyWebGpuRunnerHandle *)runner->handle;
  if (runner->arithmetic_checks && js_webgpu_prepare_arithmetic_checks() != 0)
    return POLY_RUNNER_NOT_STARTED;
  bool timing = poly_debug_at_least(7);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (!wh->pipeline_id || wh->n_bindings != n_args) {
    if (timing) {
      fprintf(
          stderr,
          "[polygrad:webgpu:execute] pipeline begin entry=%s n_args=%d n_params=%d wgsl=%zu\n",
          wh->entry, n_args, runner->n_params, strlen(wh->wgsl)
      );
      fflush(stderr);
    }
    uintptr_t pipeline_id = js_webgpu_get_or_create_pipeline(
        wh->wgsl, wh->entry, n_args, runner->n_params, runner->arithmetic_checks,
        poly_debug_level(), !runner->capture_binary, runner->block[0], runner->block[1],
        runner->block[2], diagnostic
    );
    if (!pipeline_id) return POLY_RUNNER_NOT_STARTED;
    if (wh->pipeline_id) js_webgpu_release_pipeline(wh->pipeline_id);
    wh->pipeline_id = pipeline_id;
    wh->n_bindings = n_args;
    if (timing) {
      double t_pipeline = poly_now_ms();
      fprintf(
          stderr, "[polygrad:webgpu:execute] pipeline done entry=%s id=%lu ms=%.3f\n", wh->entry,
          (unsigned long)wh->pipeline_id, t_pipeline - t0
      );
      fflush(stderr);
    }
  }
  if (timing) {
    fprintf(
        stderr, "[polygrad:webgpu:execute] dispatch begin entry=%s pipeline=%lu\n", wh->entry,
        (unsigned long)wh->pipeline_id
    );
    fflush(stderr);
  }
  int ret = js_webgpu_dispatch(
      wh->pipeline_id, (const uintptr_t *)args, n_args, runner->n_params, wh->writes,
      runner->grid[0], runner->grid[1], runner->grid[2], poly_debug_level(),
      runner->wait ? &runner->elapsed_us : NULL, runner->timing_repeats, diagnostic
  );
  if (timing) {
    double t_done = poly_now_ms();
    fprintf(
        stderr, "[polygrad:webgpu:execute] dispatch done entry=%s ret=%d total=%.3fms\n", wh->entry,
        ret, t_done - t0
    );
    fflush(stderr);
  }
  return ret;
}

int poly_webgpu_execute(PolyRunner *runner, void **args, int n_args) {
  return poly_webgpu_execute_checked(runner, args, n_args, NULL);
}
int poly_webgpu_batch_end(int success) {
  return js_webgpu_batch_end(success, NULL);
}
int poly_webgpu_batch_end_in_scope(PolyCtx *ctx, int success) {
  PolyDiagnostic diagnostic;
  diagnostic.severity = 0;
  int rc = js_webgpu_batch_end(success, &diagnostic);
  if (rc) poly_error_import(ctx, &diagnostic);
  return rc;
}
int poly_webgpu_read_buffers(
    const PolyBuffer **srcs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution_status
) {
  return poly_webgpu_read_buffers_checked(srcs, dsts, sizes, n, execution_status, NULL);
}
int poly_webgpu_allocator_copy_checked(
    int (*copy)(const PolyBuffer *, const PolyBuffer *, size_t, void *),
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    PolyDiagnostic *diagnostic
) {
  if (copy == webgpu_copy_in) return webgpu_copy_in_checked(dst, src, nbytes, diagnostic);
  if (copy == webgpu_copy_out) return webgpu_copy_out_checked(dst, src, nbytes, diagnostic);
  if (copy == webgpu_copy_between) return webgpu_copy_between_checked(dst, src, nbytes, diagnostic);
  return -1;
}

void poly_webgpu_free_runner(PolyRunner *runner) {
  if (!runner || !runner->handle) return;
  PolyWebGpuRunnerHandle *wh = (PolyWebGpuRunnerHandle *)runner->handle;
  if (wh->pipeline_id) js_webgpu_release_pipeline(wh->pipeline_id);
  free(wh->wgsl);
  free(wh->entry);
  free(wh->writes);
  free(wh);
  runner->handle = NULL;
}

const PolyAllocator *poly_webgpu_get_allocator(void) {
  return &POLY_WEBGPU_ALLOCATOR;
}

#endif
