.DEFAULT_GOAL := all

CC ?= gcc
AR ?= ar
CFLAGS_COMMON = -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic -Wno-unused-parameter -pipe -Isrc
CFLAGS_RELEASE = $(CFLAGS_COMMON) -O2
CFLAGS_DEBUG = $(CFLAGS_COMMON) -DPOLY_CHECK_ERROR_SCOPES -g -O0 -fsanitize=address,undefined -fno-omit-frame-pointer
LDFLAGS = -lm
LDFLAGS_DEBUG = -lm -ldl -fsanitize=address,undefined
TSAN_CC ?= clang
CLANG_FORMAT ?= clang-format-14
ANALYZER_CC ?= clang-14
ARCHBIRD ?= archbird
TSAN_OPTIONS ?= halt_on_error=1:second_deadlock_stack=1
TSAN_RUNNER ?= setarch $$(uname -m) -R
# Keep LeakSanitizer enabled by default for the native debug test binary.
# Driver/runtime targets can still opt out when investigating external runtime
# leaks:
#   make test-cuda ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0
ASAN_OPTIONS ?= detect_leaks=1:protect_shadow_gap=0
UBSAN_OPTIONS ?= print_stacktrace=1:halt_on_error=1
SAN_RUN = ASAN_OPTIONS=$(ASAN_OPTIONS) UBSAN_OPTIONS=$(UBSAN_OPTIONS)
EMCC ?= emcc
EMSDK_PYTHON ?= /usr/bin/python3
PYTHON ?= python
PYTHON_MIN ?= python3.9
NPM ?= npm
TWINE ?= twine
# Polygrad's scheduler/codegen path uses deeper C call chains than
# Emscripten's default stack reliably supports; keep WASM realization away
# from stack OOB traps on current SDKs.
EMCC_CFLAGS_COMMON = -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter -Isrc -s STACK_SIZE=8388608
FILC ?= $(HOME)/tools/filc-0.678-linux-x86_64/build/bin/clang
FILC_CFLAGS_DEBUG = -std=c11 -D_POSIX_C_SOURCE=200809L -Isrc -g -O0 -w

# Detect CUDA availability
HAS_CUDA := $(shell test -f /usr/include/cuda.h && echo 1 || echo 0)

SRC = src/ops.c src/dtype.c src/arena.c src/hashmap.c src/utils.c src/bigint.c src/selftest.c src/diagnostic.c src/ctx.c src/device.c src/placer.c src/engine/realize.c src/engine/capability.c src/engine/jit.c src/uop/ops.c src/uop/spec.c src/uop/weak.c src/uop/movement.c src/uop/symbolic.c src/mixin/elementwise.c src/mixin/movement.c src/uop/upat.c src/alu.c src/shape.c src/mixin/gradient.c src/codegen/codegen.c src/codegen/opt/tc.c src/codegen/decomp/dtype.c src/codegen/simplify.c src/codegen/gpudims.c src/codegen/late/coalesce.c src/codegen/late/gater.c src/codegen/late/linearizer.c src/renderer/cstyle.c src/kernels/select.c src/kernels/match.c src/kernels/gemm.c src/kernels/cpu.c src/renderer/wgsl.c src/runtime/support/memory.c src/runtime_cpu.c src/runtime_wasm.c src/runtime_webgpu.c src/wasm_builder.c src/renderer/wasm.c src/frontend.c src/tensor.c src/linalg.c src/selection.c src/nn/optim.c src/schedule/rangeify.c src/schedule/multi.c src/schedule/allreduce.c src/schedule/schedule.c src/schedule/memory.c src/schedule/indexing.c src/nn/nn.c src/engine/schedule.c src/interp.c
FILC_SRC = src/ops.c src/dtype.c src/arena.c src/hashmap.c src/utils.c src/bigint.c src/selftest.c src/diagnostic.c src/ctx.c src/device.c src/placer.c src/engine/realize.c src/engine/capability.c src/engine/jit.c src/uop/ops.c src/uop/spec.c src/uop/weak.c src/uop/movement.c src/uop/symbolic.c src/mixin/elementwise.c src/mixin/movement.c src/uop/upat.c src/alu.c src/shape.c src/mixin/gradient.c src/codegen/codegen.c src/codegen/opt/tc.c src/codegen/decomp/dtype.c src/codegen/simplify.c src/codegen/gpudims.c src/codegen/late/coalesce.c src/codegen/late/gater.c src/codegen/late/linearizer.c src/renderer/cstyle.c src/kernels/select.c src/kernels/match.c src/kernels/gemm.c src/kernels/cpu.c src/renderer/wgsl.c src/runtime/support/memory.c src/runtime_wasm.c src/runtime_webgpu.c src/wasm_builder.c src/renderer/wasm.c src/frontend.c src/tensor.c src/linalg.c src/selection.c src/nn/optim.c src/schedule/rangeify.c src/schedule/multi.c src/schedule/allreduce.c src/schedule/schedule.c src/schedule/memory.c src/schedule/indexing.c src/nn/nn.c src/engine/schedule.c src/interp.c
LOADER_SRC = src/loaders/decoded.c src/loaders/bind.c src/loaders/hf_decode.c src/loaders/hf_stream.c src/loaders/torch_decode.c src/loaders/gguf_decode.c src/loaders/gguf_loader.c src/loaders/onnx_loader.c
SRC += src/uop/key.c src/schedule/partition.c src/codegen/opt/tune.c
FILC_SRC += src/uop/key.c src/schedule/partition.c src/codegen/opt/tune.c
CODEC_SRC = vendor/cjson/cJSON.c src/safetensors.c src/wlrn.c src/ir.c src/bundle.c src/model.c src/tokenizer.c src/models/compose.c src/models/layers.c src/models/mlp.c src/models/tabm.c src/models/nam.c src/models/registry.c src/models/gpt2.c src/models/distilgpt2.c src/models/qwen3.c src/models/llama.c src/models/transformer.c src/models/hf_loader.c $(LOADER_SRC)
TEST_SRC = test/test_main.c test/test_spec.c test/test_uop.c test/test_utils.c test/test_dtype.c test/test_bigint.c test/test_pat.c test/test_sym.c test/test_shape.c test/test_schedule_engine.c test/test_autograd.c test/test_codegen.c test/test_wasm.c test/test_rangeify.c test/test_reduce_simplify.c test/test_nn.c test/test_tensor.c test/test_fusion_fuzzer.c test/test_future_passes.c test/test_safetensors.c test/test_wlrn.c test/test_ir.c test/test_model.c test/test_program.c test/test_mlp.c test/test_tabm.c test/test_nam.c test/test_hf.c test/test_qwen3.c test/test_f16.c test/test_schedule_runtime.c test/test_bundle.c test/test_placement.c test/test_realize.c test/test_threading.c
TEST_SRC += test/test_arithmetic_errors.c
TEST_SRC += test/test_llama.c
TEST_SRC += test/test_torch.c
CODEC_SRC += src/models/embeddinggemma2.c src/models/gemma.c src/models/gemma4_vision.c src/models/gemma4_audio.c
TEST_SRC += test/test_onnx.c
TEST_SRC += test/test_runtime_cpu.c

PROJECT_HEADERS := $(shell find src test bench vendor -type f -name '*.h' -print | sort)
ANALYZE_SRC = $(filter-out vendor/%,$(sort $(SRC) $(CODEC_SRC)))
CODEC_SRC += src/models/vision.c src/models/clip.c src/models/vit.c src/models/dinov2.c src/models/dinov3.c
CODEC_SRC += src/models/whisper.c src/models/qwen35.c
# Text paths also support diagnostics crossing inline helper/header boundaries.
ANALYZE_FLAGS ?= --analyzer-output text
FORMAT_SRC := $(shell find src test bench cli examples/c -type f \( -name '*.c' -o -name '*.h' \) -print | sort)

ifeq ($(HAS_CUDA), 1)
  SRC += src/renderer/cuda.c src/runtime_cuda.c
  TEST_SRC += test/test_cuda.c
  CFLAGS_COMMON += -DPOLY_HAS_CUDA=1
endif

# Detect HIP/ROCm availability (check ROCM_PATH, /opt/rocm, and versioned paths)
ROCM_PATH ?= $(shell ls -d /opt/rocm-* 2>/dev/null | sort -V | tail -1)
ifeq ($(ROCM_PATH),)
  ROCM_PATH := /opt/rocm
endif
HAS_HIP := $(shell test -f $(ROCM_PATH)/include/hip/hip_runtime.h && echo 1 || echo 0)
ifeq ($(HAS_HIP), 1)
  SRC += src/renderer/hip.c src/runtime_hip.c
  TEST_SRC += test/test_hip.c
  CFLAGS_COMMON += -DPOLY_HAS_HIP=1
endif

# Detect x86-64 for the tinygrad-style x86 ISA backend.
HAS_X86 := $(shell uname -m | grep -c x86_64)
ifeq ($(HAS_X86), 1)
  SRC += src/renderer/isa/x86.c
  TEST_SRC += test/test_x86.c
  CFLAGS_COMMON += -DPOLY_HAS_X86=1
endif
STATIC_OBJS = $(patsubst %.c,build/obj/static/%.o,$(SRC) $(CODEC_SRC))
STATIC_DEPS = $(STATIC_OBJS:.o=.d)
PARITY_RUNNER_SRC = test/test_tinygrad_runner.c
PARITY_SCRIPT = test/test_tinygrad_parity.py
PARITY_PY ?= $(if $(wildcard references/.venv-tinygrad-py311/bin/python),references/.venv-tinygrad-py311/bin/python,conda run -n tiny python)

# Emscripten uses the complete core/codec set minus native backend owners.
SRC += src/kernels/portable.c src/kernels/webgpu.c src/kernels/segment.c
FILC_SRC += src/kernels/portable.c src/kernels/webgpu.c src/kernels/segment.c
WASM_SRC = $(filter-out src/runtime_cpu.c src/renderer/cuda.c src/runtime_cuda.c src/renderer/hip.c src/runtime_hip.c src/renderer/isa/x86.c,$(SRC)) $(CODEC_SRC)
WASM_EXPORTS = $(shell $(PYTHON) scripts/wasm_exports.py js/src)
WASM_EXPORT_INPUTS := scripts/wasm_exports.py js/src/extension_api.json $(shell find js/src -name '*.js')

.PHONY: extension-bindings check-extension-bindings extension-fixture test-extension test-extension-python test-extension-native test-extension-wasm
NODE_INCLUDE ?= /usr/local/include/node
extension-bindings:
	$(PYTHON) scripts/extension_bindings.py --core
check-extension-bindings:
	$(PYTHON) scripts/extension_bindings.py --core --check
.PHONY: extension-sdk test-extension-sdk
extension-sdk: extension-bindings
	$(PYTHON) scripts/extension_bindings.py --sdk py/polygrad/_sdk
	$(PYTHON) scripts/extension_bindings.py --sdk js/sdk
test-extension-sdk: build-py-wheel
	$(PYTHON) test/test_package_install.py python-wheel --sdk
	NODE_INCLUDE=$(NODE_INCLUDE) $(PYTHON) test/test_package_install.py node --sdk --node $(NODE)
build/extension/extension.c: test/extension_fixture.c scripts/extension_bindings.py js/src/extension_api.json $(PROJECT_HEADERS)
	$(PYTHON) scripts/extension_bindings.py --source $< --entry extension_density --inputs 3 --outputs 2 --output build/extension
build/extension/author.so: build/extension/extension.c test/extension_fixture.c
	$(CC) -std=c11 -fPIC -shared -Isrc $^ -o $@ -lm
build/extension/native.node: build/extension/extension.c test/extension_fixture.c js/extension_native.h
	$(CC) -std=c11 -fPIC -shared -DPOLY_EXTENSION_NAPI -Isrc -Ijs -I$(NODE_INCLUDE) $(filter %.c,$^) -o $@ -lm
build/extension/author.wasm: build/extension/extension.c test/extension_fixture.c
	$(EMCC) -O2 -Isrc $^ -sSTANDALONE_WASM=1 -sALLOW_MEMORY_GROWTH=1 --no-entry -Wl,--allow-undefined \
	  -Wl,--export=poly_extension_build -Wl,--export=poly_extension_manifest -Wl,--export=poly_extension_abi \
	  -Wl,--export=malloc -Wl,--export=free -o $@
build/extension-methods/extension.c build/extension-methods/methods.c &: test/extension_methods_fixture.c test/extension_methods_fixture.json scripts/extension_bindings.py scripts/extension_methods.py js/src/extension_api.json $(PROJECT_HEADERS)
	$(PYTHON) scripts/extension_bindings.py --source $< --entry example_build --inputs 1 --outputs 1 --methods test/extension_methods_fixture.json --output build/extension-methods
build/extension-methods/author.so: build/extension-methods/extension.c build/extension-methods/methods.c
	$(CC) -std=c11 -fPIC -shared -Isrc $^ -o $@ -lm
build/extension-methods/native.node: build/extension-methods/extension.c build/extension-methods/methods.c js/extension_native.h js/extension_method_native.h
	$(CC) -std=c11 -fPIC -shared -DPOLY_EXTENSION_NAPI -Isrc -Ijs -I$(NODE_INCLUDE) $(filter %.c,$^) -o $@ -lm
build/extension-methods/author.wasm: build/extension-methods/extension.c build/extension-methods/methods.c
	$(EMCC) -O2 -Isrc $^ -sSTANDALONE_WASM=1 -sALLOW_MEMORY_GROWTH=1 --no-entry -Wl,--allow-undefined \
	  -Wl,--export=poly_extension_build -Wl,--export=poly_extension_manifest -Wl,--export=poly_extension_abi \
	  -Wl,--export=poly_extension_invoke -Wl,--export=poly_extension_release \
	  -Wl,--export=malloc -Wl,--export=free -o $@
extension-fixture: build/extension/author.so build/extension/native.node build/extension/author.wasm build/extension-methods/author.so build/extension-methods/native.node build/extension-methods/author.wasm
test-extension: test-extension-python test-extension-native test-extension-wasm
test-extension-python: check-extension-bindings build/extension/author.so build/extension-methods/author.so build/libpolygrad.so
	PYTHONPATH=py POLY_LIB=$(CURDIR)/build/libpolygrad.so $(PYTHON) -m pytest -q py/tests/test_extension.py py/tests/test_extension_bindings.py
test-extension-native: check-extension-bindings build/extension/native.node build/extension-methods/native.node js/build/Release/polygrad_napi.node
	$(NODE) js/test/test_extension.js
	$(NODE) js/test/test_extension_native_contract.js
test-extension-wasm: check-extension-bindings build/extension/author.wasm build/extension-methods/author.wasm wasm-pkg
	POLY_CORE=wasm $(NODE) js/test/test_extension.js

WASM_ASYNCIFY_IMPORTS = ['js_webgpu_batch_end','js_webgpu_dispatch','js_webgpu_get_or_create_pipeline','js_webgpu_read_buffer']
# Instrument suspension-bearing paths (including Model I/O and BEAM), preserving
# the synchronous compiler fast path. Do not rely on helper inlining for safety.
# Initial Model bindings may already own WebGPU AUX bytes; packing then reads
# them through alloc_owned_host, so both frames must survive suspension.
# A pending gradient can run kernels during capture or replay binding.
WASM_ASYNCIFY_ONLY = ['gpt2_into_checked','poly_buffer_read_in_scope','poly_buffer_write_in_scope','poly_buffer_ensure_allocated_in_scope','poly_jit_prepare_inputs_impl','poly_jit_realize_pending','poly_jit_end_capture_impl','jit_finish_grads','poly_jit_run_with_vars_impl','poly_jit_input_matches_spec','jit_stage_grad','jit_publish_grads','poly_webgpu_batch_end','poly_webgpu_batch_end_in_scope','poly_webgpu_execute_checked','poly_webgpu_read_buffers_checked','poly_webgpu_allocator_copy_checked','webgpu_copy_out_checked','backend_execute_checked','backend_execute_device_checked','poly_allocator_copy_in_scope','poly_buffer_copy_in_scope','model_gpt2_from_hf_decoded','model_llama_from_hf_decoded','model_embeddinggemma2_from_hf_decoded','model_embeddinggemma2_from_config','model_clip_from_hf_decoded','model_vit_from_hf_decoded','model_dinov2_from_hf_decoded','model_dinov3_from_hf_decoded','poly_hf_import_build','poly_hf_import_feed','poly_import_bind_tensor','poly_import_copy_named_tensor','poly_model_upload_buf','poly_model_upload_buf_impl','qwen35_build','model_qwen35_from_config','model_qwen35_from_hf_decoded','model_whisper_from_config','model_whisper_from_hf_decoded','beam_compare_default','default_schedule','tune_schedule','beam_measure_full','beam_prepare_candidate','beam_prepare_candidate_impl','model_end_webgpu_batch','run_linear_impl','onnx_scatter_constant','onnx_const_data_bounded','onnx_loop','loop_condition','onnx_subgraph','onnx_resize','onnx_floats','onnx_const_data','onnx_ints','onnx_operation','onnx_literal','poly_onnx_load','poly_onnx_load_into','onnx_graph','onnx_node','onnx_initializer','model_clip_from_config','model_vit_from_config','model_dinov2_from_config','model_dinov3_from_config','model_vision_finish','model_vision_import','dinov3_rotary','model_from_spec','poly_model_from_program','model_copy_binding','model_initialize_closed_computed_state','poly_model_import_weights','poly_model_import_weights_impl','model_import_weights','poly_model_copy_prefixed_weights','poly_model_copy_prefixed_weights_impl','poly_buffer_alloc_owned_host','poly_model_call_tensors','poly_model_call_tensors_impl','prepare_model_io','model_run_copies','llama_create','model_transformer_build','qwen3_build','poly_qwen3_into','model_qwen3_from_gguf_decoded','poly_model_rope_frequencies','poly_model_aux_from_host','apply','sequence','construct','compose_build','poly_model_from_config','model_sequential_from_config','model_graph_from_config','model_llama_from_config','model_mlp_from_config','model_tabm_from_config','model_nam_from_config','model_gpt2_from_config','model_gpt2_configure','model_distilgpt2_from_config','mlp_build','gpt2_build','model_init_param','poly_model_write_buf_named','poly_model_write_buf_named_impl','poly_model_from_binding_arrays','poly_model_from_bindings','poly_model_build','poly_model_build_impl','prepare_build_named_value_snapshots','snapshot_build_named_value','copy_initial_buffer_data','poly_realize_sink','poly_model_call','poly_model_call_impl','poly_model_reset_transient','poly_model_reset_transient_impl','poly_transformer_append','poly_transformer_prefill','poly_transformer_start','poly_transformer_reset','poly_transformer_next','transformer_tokens','poly_model_call_read','poly_model_call_read_impl','model_call_collect','poly_buffer_read_many_checked','poly_model_call_with_controls','poly_model_call_with_controls_impl','poly_model_call_tensors_with_controls','poly_model_call_tensors_with_controls_impl','poly_model_train_step','poly_model_train_step_impl','poly_model_set_device_map_arrays','poly_model_set_device_map_arrays_impl','poly_model_set_device','poly_model_set_device_impl','poly_model_set_device_name','poly_model_set_device_name_impl','model_set_device_uop','model_place_uniform_device','model_publish_placement','run_model_sink','run_model_sink_bound','poly_model_param_data_raw','poly_model_buf_data','poly_model_buf_data_raw','poly_model_export_weights_ex','poly_model_export_weights_ex_impl','poly_model_save_bundle_ex','poly_model_read_bufs','poly_model_read_bufs_impl','model_read_storage','poly_buffer_read_many','buffer_read_source_into','poly_webgpu_read_buffers','poly_model_read_buf','poly_model_read_buf_impl','poly_model_read_buf_named','poly_model_read_buf_named_impl','poly_model_write_buf','poly_model_write_buf_impl','model_host_data','poly_model_readback_param','poly_model_readback_param_impl','poly_model_readback_buf','poly_model_readback_buf_impl','poly_realize_uops','poly_realize_tensors','poly_realize_tensors_ex','poly_realize_tensors_in_scope','poly_realize_tensors_impl','poly_realize_linear','poly_jit_end_capture','poly_jit_run','poly_jit_run_bound','poly_jit_prepare_inputs','poly_jit_run_with_vars','poly_jit_run_captured_linear','poly_run_linear','poly_webgpu_execute','poly_buffer_copy','poly_buffer_ensure_device_current','poly_buffer_ensure_host_current','poly_buffer_read','poly_buffer_write','host_copy_in','webgpu_copy_out','poly_compile_linear','poly_prepare_program_for_backend','poly_rewrite_webgpu','poly_full_rewrite_to_sink_ex','rewrite_sink','poly_beam_search','beam_time_candidate','poly_time_call','poly_timing_buffers_init','poly_time_program','poly_optimize_local_size','optimize_local_size_candidates','local_size_time_candidate','poly_time_call_prepare']
WASM_ASYNCIFY_FLAGS = -s ASYNCIFY=1 \
	-s "ASYNCIFY_IMPORTS=$(WASM_ASYNCIFY_IMPORTS)" \
	-s "ASYNCIFY_ONLY=$(WASM_ASYNCIFY_ONLY)"

# These targets compile and link source files directly rather than through the
# dependency-emitting static-object rule. Keep them sensitive to every project
# header and filter non-C prerequisites out of their compiler argument lists.
DIRECT_C_BUILDS = build/libpolygrad.so build/polygrad_test build/polygrad_test_filc \
	build/polygrad_parity_runner build/bench_polygrad build/bench_smoke \
	build/bench_cuda build/polygrad_parity_runner_cuda \
	build/polygrad_parity_runner_hip build/bench_hip build/fuzz_sym \
	build/fuzz_sym_div build/test_p2p build/polygrad_test_cov \
	build/polygrad_test_msan build/polygrad_test_tsan build/polygrad.js \
	build/polygrad.wasm build/core.async.js build/core.sync.js
$(DIRECT_C_BUILDS): $(PROJECT_HEADERS) Makefile

# Run the same integer/constant-fold tests with wasm32 size_t and sanitizers.
# Native-only execution cannot detect host-width narrowing in the C core.
.PHONY: test-bigint-wasm
test-bigint-wasm: build/test_bigint.js
	$(SAN_RUN) $(NODE) build/test_bigint.js --require-no-skips bigint

build/test_bigint.js: $(WASM_SRC) test/test_main.c test/test_bigint.c test/test_harness.h $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	EMSDK_PYTHON=$(EMSDK_PYTHON) $(EMCC) $(EMCC_CFLAGS_COMMON) -O1 -g \
		-fsanitize=address,undefined -s ASSERTIONS=1 -s ALLOW_MEMORY_GROWTH=1 \
		-s WASM_ASYNC_COMPILATION=0 -s ENVIRONMENT=node -s EXIT_RUNTIME=1 \
		-o $@ $(filter %.c,$^)

# Exercise the shared runner ABI inside wasm32, not just emitted kernel bytes.
.PHONY: test-runtime-wasm
test-runtime-wasm: build/test_schedule_runtime.js
	$(SAN_RUN) $(NODE) $< --require-no-skips content_key
	$(SAN_RUN) $(NODE) $< --require-no-skips sha256
	$(SAN_RUN) $(NODE) $< --require-no-skips cache_does_not_own_source_graph
	$(SAN_RUN) $(NODE) $< --require-no-skips import_metadata_allocation
	$(SAN_RUN) $(NODE) $< --require-no-skips program_rejects
	$(SAN_RUN) $(NODE) $< --require-no-skips view_assign_callify
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_cache_clear
	@set -e; for case in allocation_alignment_and_growth overflow_preserves_allocation_state alloc_and_destroy large_alloc reset; do \
		$(SAN_RUN) $(NODE) $< --require-no-skips arena.$$case; \
	done
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.beam_time_call_reads_scalar_values
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.wide_scalar_integer_args
	$(SAN_RUN) $(NODE) $< --require-no-skips runtime_estimates_cached
	$(SAN_RUN) $(NODE) $< --require-no-skips partial_estimates
	$(SAN_RUN) $(NODE) $< --require-no-skips fixed_launch_preparation
	$(SAN_RUN) $(NODE) $< --require-no-skips local_size
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.runtime_allocates_only_program_globals
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.runtime_copy_accepts_empty_storage
	$(SAN_RUN) $(NODE) $< --require-no-skips binding_publication
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.interp_scalar_params_use_numeric_bindings
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.interp_scalar_params_round_only_at_consumers
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.jit_input_scalar_substitution_failure_is_not_capture
	$(SAN_RUN) $(NODE) $< --require-no-skips sym.owner_uint64_derived_bounds_use_full_source_domain
	$(SAN_RUN) $(NODE) $< --require-no-skips sym.owner_exact_interval_allocation_failure_cleans_up
	$(SAN_RUN) $(NODE) $< --require-no-skips reduce_simplify.owner_uint64_collapse_preserves_upper_clamp
	$(SAN_RUN) $(NODE) $< --require-no-skips reduce_simplify.owner_range_mod_admission_and_first_match
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.owner_call_arguments_exclude_only_bound_variables
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.closeout_resolve_preserves_invocation_graph_metadata
	$(SAN_RUN) $(NODE) $< --require-no-skips reduce_simplify.closeout_float_parameter_does_not_invent_finite_bounds
	$(SAN_RUN) $(NODE) $< --require-no-skips uop.typed_param_bounds_identity_and_ownership
	$(SAN_RUN) $(NODE) $< --require-no-skips uop.typed_param_bounds_symbolic_consumers
	$(SAN_RUN) $(NODE) $< --require-no-skips uop.typed_param_bounds_long_repr
	$(SAN_RUN) $(NODE) $< --require-no-skips uop.float_integer_constants_preserve_python_int_range
	$(SAN_RUN) $(NODE) $< --require-no-skips ir.typed_param_bounds_roundtrip
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.execution_owner_launch_admission
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.execution_owner_lane_binding_capacity
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.execution_owner_call_access_classification
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.execution_owner_preserves_opaque_call_bodies
	$(SAN_RUN) $(NODE) $< --require-no-skips schedule_runtime.execution_owner_wait_stats

.PHONY: test-autograd-wasm
test-autograd-wasm: build/test_schedule_runtime.js
	$(SAN_RUN) $(NODE) $< --require-no-skips substitute
	$(SAN_RUN) $(NODE) $< --require-no-skips graph_owner
	@set -e; for case in owner_target_identity_does_not_differentiate_target owner_target_walk_failure_is_not_zero_gradient owner_tuple_accumulation_preserves_noop_slots owner_reshape_gradient_preserves_symbolic_dimension owner_copy_returns_to_source_device; do \
		$(SAN_RUN) $(NODE) $< --require-no-skips uop.gradient_$$case; \
	done

.PHONY: test-indexing-wasm
.PHONY: test-nn-wasm
test-nn-wasm: build/test_schedule_runtime.js
	$(SAN_RUN) $(NODE) $< --require-no-skips nn

# SciPy is an explicit dependency of this independent numerical reference gate.
SPECIAL_PYTHON ?= $(PYTHON)
.PHONY: test-special-math
test-special-math: build/libpolygrad.so build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test --filter special_math
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(SPECIAL_PYTHON) test/external/check_special_math.py

test-indexing-wasm: build/test_schedule_runtime.js
	$(SAN_RUN) $(NODE) $< --require-no-skips indexing_owner

.PHONY: test-materialization-wasm
test-materialization-wasm: build/test_schedule_runtime.js
	$(SAN_RUN) $(NODE) $< --require-no-skips range_capacity
	$(SAN_RUN) $(NODE) $< --require-no-skips extraction_owner
	$(SAN_RUN) $(NODE) $< --require-no-skips decomposition_owner

build/test_schedule_runtime.js: $(WASM_SRC) test/test_main.c test/test_schedule_runtime.c test/test_uop.c test/test_utils.c test/test_sym.c test/test_reduce_simplify.c test/test_ir.c test/test_harness.h $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	EMSDK_PYTHON=$(EMSDK_PYTHON) $(EMCC) $(EMCC_CFLAGS_COMMON) -DPOLY_TESTING -O1 -g \
		-fsanitize=address,undefined -fno-sanitize-recover=all -s ASSERTIONS=1 -s ALLOW_MEMORY_GROWTH=1 \
		-s WASM_ASYNC_COMPILATION=0 -s ENVIRONMENT=node -s EXIT_RUNTIME=1 \
		-o $@ $(filter %.c,$^)

QWEN3_GGUF ?= $(if $(POLY_QWEN3_GGUF),$(POLY_QWEN3_GGUF),$(CURDIR)/temp/Qwen3-0.6B-Q8_0.gguf)
# Broader Playwright browser matrix. The default target stays Chromium-only;
# test-browser-matrix uses this optional smoke matrix and skips unavailable
# local executables so developer machines do not need every browser installed.
BROWSER_MATRIX ?= chromium,firefox,chrome-system=chromium@/usr/bin/google-chrome,chromium-snap=chromium@/snap/bin/chromium
BROWSER_MATRIX_DEVICES ?= auto

.PHONY: all test test-fast test-common test-common-cpu test-common-cuda test-common-hip test-common-interp test-common-x86 test-specific-cuda test-specific-hip test-specific-x86 test-cuda test-hip test-interp test-x86 test-harness-skip-accounting test-parity test-parity-opt test-parity-ir test-parity-ir-opt test-parity-graph parity-graph-report reference-migration-report test-parity-op-census parity-op-census-report test-compat-tinygrad-tier1 test-compat-tinygrad-convnext test-parity-cuda test-parity-hip test-symbolic-z3 test-qwen3 test-browser-qwen3 require-qwen3-gguf test-wasm test-wasm-new test-native test-browser test-browser-matrix test-js-browser-matrix test-model-interchange test-p2p test-p2p-browser bench bench-cuda bench-model-cuda bench-hlb-cuda-semantic bench-hlb-cuda-timing bench-hlb-cuda-manifest bench-hip bench-train-py bench-smoke bench-local-baseline bench-update-local-baseline bench-smoke-regression bench-ci-regression bench-ratios bench-ratio-local-baseline bench-update-local-ratio-baseline bench-parity bench-jax-js-wasm bench-jax-js-matmul-wasm bench-jax-js-model-wasm bench-jax-js-browser-wasm bench-jax-js-browser-matmul-wasm bench-jax-js-browser-model-wasm bench-compare bench-compare-global bench-regression bench-update-baseline fuzz fuzz-smoke fuzz-nightly fuzz-symbolic fuzz-symbolic-div wasm wasm-pkg build-py build-py-sdist build-py-wheel build-python test-py-sdist-install publish-py publish-python build-js publish-js clean analyze cppcheck format format-check test-msan test-tsan verify coverage test-full test-js-native-cpu test-js-native-x86 test-js-native-interp test-js-native-cuda test-js-native-hip test-js-package test-filc-interp-fast sync-source-mirrors verify-source-mirrors test-py-x86

include scripts/native-sdk.mk

.PHONY: cli test-cli test-cli-cuda install-cli uninstall-cli
CLI_SRC = cli/main.c cli/io.c
ANALYZE_SRC += $(CLI_SRC)
cli: build/polygrad
build/polygrad: $(CLI_SRC) cli/io.h build/libpolygrad.a $(PROJECT_HEADERS) Makefile scripts/native-sdk.mk py/pyproject.toml
	$(CC) $(CFLAGS_RELEASE) -DPOLY_CLI_VERSION='"$(NATIVE_VERSION)"' $(CLI_SRC) build/libpolygrad.a -lm -ldl -o $@
build/polygrad_cli_test: $(CLI_SRC) cli/io.h $(SRC) $(CODEC_SRC) $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS_DEBUG) -DPOLY_CLI_VERSION='"$(NATIVE_VERSION)"' -o $@ $(CLI_SRC) $(SRC) $(CODEC_SRC) $(LDFLAGS_DEBUG)
test-cli: build/polygrad_cli_test build/libpolygrad.so js/build/Release/polygrad_napi.node wasm-pkg build/examples/c/create_model
	$(SAN_RUN) POLY_CLI=$(abspath build/polygrad_cli_test) POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py NODE=$(NODE) $(PYTHON) -m pytest -q test/test_cli.py test/test_cli_build.py
test-cli-cuda: build/polygrad_cli_test build/libpolygrad.so
	$(SAN_RUN) POLY_CLI_DEVICE=CUDA POLY_CLI=$(abspath build/polygrad_cli_test) POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q test/test_cli.py test/test_cli_build.py -k 'typed or shapes or bounded or build_from_config'
install-cli: cli
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 build/polygrad "$(DESTDIR)$(PREFIX)/bin/polygrad"
uninstall-cli:
	rm -f "$(DESTDIR)$(PREFIX)/bin/polygrad"

all: build/libpolygrad.a build/libpolygrad.so

build/libpolygrad.a: $(STATIC_OBJS)
	@mkdir -p build
	@tmp="$@.$$$$"; \
		$(AR) rcs "$$tmp" $^ && mv "$$tmp" "$@"

build/obj/static/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_RELEASE) -MMD -MP -c -o $@ $<

-include $(STATIC_DEPS)

build/libpolygrad.so.$(NATIVE_ABI): $(SRC) $(CODEC_SRC) $(PROJECT_HEADERS) Makefile scripts/native-sdk.mk
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -fPIC -shared -Wl,-soname,libpolygrad.so.$(NATIVE_ABI) -o $@ $(filter %.c,$^) -lm -ldl

build/libpolygrad.so: build/libpolygrad.so.$(NATIVE_ABI)
	ln -sf libpolygrad.so.$(NATIVE_ABI) $@

.PHONY: test-qr
# QR graph, ownership and bounded Model replay contracts share the C implementation.
test-qr: build/polygrad_test build/libpolygrad.so
	$(SAN_RUN) ./build/polygrad_test --filter qr
	PYTHONPATH=py POLY_LIB=$(abspath build/libpolygrad.so) $(PYTHON) -m pytest -q py/tests/test_qr_dynamic.py py/tests/test_tensor.py -k qr

.PHONY: test-alloc-failures
ALLOC_FAILURE_TESTS := build/test_ir_alloc_failures build/test_model_config_alloc_failures build/test_model_alloc_failures build/test_diagnostic_alloc_failures build/test_buffer_alloc_failures build/test_hashmap_alloc_failures
ifeq ($(HAS_X86),1)
  ALLOC_FAILURE_TESTS += build/test_x86_alloc_failures
endif

# Each probe instruments allocations only in its included C owner. The static
# library supplies the rest of the core without interposing on the test process.
$(ALLOC_FAILURE_TESTS): build/test_%: test/test_%.c build/libpolygrad.a $(PROJECT_HEADERS) Makefile
	$(CC) $(CFLAGS_DEBUG) -UNDEBUG -o $@ $< build/libpolygrad.a $(LDFLAGS_DEBUG)
build/test_ir_alloc_failures: src/ir.c
build/test_model_config_alloc_failures: src/models/registry.c
build/test_model_alloc_failures: src/model.c
build/test_diagnostic_alloc_failures: src/ctx.c src/diagnostic.c src/arena.c src/hashmap.c
build/test_buffer_alloc_failures: src/device.c
build/test_hashmap_alloc_failures: src/hashmap.c
build/test_x86_alloc_failures: src/renderer/isa/x86.c

# The private proof crosses compiler owners; instrument the complete linked core
# with one fault counter, using the same build configuration in every unit.
build/test_gather_query: test/test_gather_query.c $(SRC) $(CODEC_SRC) $(PROJECT_HEADERS) Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_DEBUG) -UNDEBUG -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG) -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=strdup,--wrap=poly_uop_visit

.PHONY: test-gather-query
test-gather-query: build/test_gather_query
	$(SAN_RUN) ./build/test_gather_query
	$(SAN_RUN) ./build/test_gather_query --instrumentation

test-alloc-failures: $(ALLOC_FAILURE_TESTS) build/test_gather_query
	$(SAN_RUN) ./build/test_ir_alloc_failures
	$(SAN_RUN) ./build/test_model_config_alloc_failures
	$(SAN_RUN) ./build/test_model_alloc_failures
	$(SAN_RUN) ./build/test_diagnostic_alloc_failures
	$(SAN_RUN) ./build/test_buffer_alloc_failures
	$(SAN_RUN) ./build/test_hashmap_alloc_failures
	$(SAN_RUN) ./build/test_gather_query
	$(SAN_RUN) ./build/test_gather_query --instrumentation
ifeq ($(HAS_X86),1)
	$(SAN_RUN) ./build/test_x86_alloc_failures
endif

# Includes only the HIP owner for driver injection; uses the same diagnostic
# implementation as the static core. No AMD device is required for this gate.
build/test_hip_diagnostics: test/test_hip_diagnostics.c src/runtime_hip.c build/libpolygrad.a $(PROJECT_HEADERS) Makefile
	$(CC) $(CFLAGS_DEBUG) -UNDEBUG -o $@ $< build/libpolygrad.a $(LDFLAGS_DEBUG)

.PHONY: test-hip-diagnostics
test-hip-diagnostics: build/test_hip_diagnostics
	$(SAN_RUN) ./build/test_hip_diagnostics


build/test_settings: test/test_settings.c src/utils.c src/utils.h Makefile
	@mkdir -p build
	$(CC) $(CFLAGS_DEBUG) -UNDEBUG -o $@ $< $(LDFLAGS_DEBUG)

.PHONY: test-settings
test-settings: build/test_settings
	$(SAN_RUN) ./build/test_settings

build/test_model_diagnostics: test/test_model_diagnostics.c src/model.c build/libpolygrad.a $(PROJECT_HEADERS) Makefile
	$(CC) $(CFLAGS_DEBUG) -UNDEBUG -o $@ $< build/libpolygrad.a $(LDFLAGS_DEBUG)

.PHONY: test-model-diagnostics
test-model-diagnostics: build/test_model_diagnostics
	$(SAN_RUN) ./build/test_model_diagnostics

test: build/polygrad_test test-alloc-failures test-hip-diagnostics test-settings test-model-diagnostics
	$(SAN_RUN) ./build/polygrad_test

test-fast: build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test --fast

.PHONY: test-model-c
test-model-c: build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test model

.PHONY: test-tabular-c
test-tabular-c: build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test tabm

# Full C suite routed through the selected backend. Backend portability failures
# must remain visible; do not replace this with a small positive allowlist.
test-common: build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test --common

test-common-cpu: build/polygrad_test
	$(SAN_RUN) POLY_DEV=cpu ./build/polygrad_test --common

test-common-cuda: build/polygrad_test
	$(SAN_RUN) POLY_DEV=cuda ./build/polygrad_test --common

test-common-hip: build/polygrad_test
	$(SAN_RUN) POLY_DEV=hip ./build/polygrad_test --common

test-common-interp: build/polygrad_test
	$(SAN_RUN) POLY_DEV=interp ./build/polygrad_test --common

test-common-x86: build/polygrad_test
	$(SAN_RUN) POLY_DEV=x86 ./build/polygrad_test --common

test-cuda: test-common-cuda test-specific-cuda

test-hip: test-common-hip test-specific-hip

test-interp: test-common-interp

test-x86: test-common-x86 test-specific-x86

test-specific-x86: build/polygrad_test
	$(SAN_RUN) POLY_DEV=x86 ./build/polygrad_test --specific x86

require-qwen3-gguf:
	@if [ ! -f "$(QWEN3_GGUF)" ]; then \
		echo "Qwen3 GGUF fixture not found: $(QWEN3_GGUF)"; \
		echo "Set POLY_QWEN3_GGUF=/path/to/Qwen3-0.6B-Q8_0.gguf or place it under temp/."; \
		exit 2; \
	fi

test-qwen3: build/polygrad_test require-qwen3-gguf
	$(SAN_RUN) POLY_QWEN3_GGUF="$(QWEN3_GGUF)" ./build/polygrad_test --require-no-skips qwen3

.PHONY: test-vision
test-vision: build/polygrad_test build/libpolygrad.so
	$(SAN_RUN) ./build/polygrad_test --require-no-skips hf.vision_config_factories_require_weights
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) -m pytest -q py/tests/test_vision_models.py
	POLY_TEST_FILTER=Vision $(MAKE) test-js-native test-js-wasm

.PHONY: test-vision-interpolate
.PHONY: test-embeddinggemma2
test-embeddinggemma2: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(HF_PYTHON) -m pytest -q test/external/test_embeddinggemma2_hf.py

EMBEDDINGGEMMA2_CHECKPOINT ?= models/embeddinggemma-2
.PHONY: test-embeddinggemma2-pretrained
test-embeddinggemma2-pretrained: build/libpolygrad.so
	@test -s '$(EMBEDDINGGEMMA2_CHECKPOINT)/model.safetensors' || { echo 'Set EMBEDDINGGEMMA2_CHECKPOINT to the downloaded checkpoint directory'; exit 1; }
	$(HF_PYTHON) test/external/check_embeddinggemma2_pretrained.py reference --device CPU --checkpoint '$(EMBEDDINGGEMMA2_CHECKPOINT)'
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(HF_PYTHON) test/external/check_embeddinggemma2_pretrained.py polygrad --checkpoint '$(EMBEDDINGGEMMA2_CHECKPOINT)'
	@set -e; for photo in flower.jpg china.jpg; do \
	  $(HF_PYTHON) test/external/check_embeddinggemma2_pretrained.py reference --device CPU --image --photo $$photo --checkpoint '$(EMBEDDINGGEMMA2_CHECKPOINT)'; \
	  POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(HF_PYTHON) test/external/check_embeddinggemma2_pretrained.py polygrad --image --photo $$photo --checkpoint '$(EMBEDDINGGEMMA2_CHECKPOINT)'; \
	done

test-vision-interpolate: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(HF_PYTHON) -m pytest -q test/external/test_vision_interpolate.py

.PHONY: test-llama
test-llama: build/polygrad_test build/libpolygrad.so
	$(SAN_RUN) ./build/polygrad_test --require-no-skips llama
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) -m pytest -q py/tests/test_hf.py -k llama

.PHONY: test-qwen3-cuda test-hf-e2e test-release-gates test-js-package-install test-release-packages
test-qwen3-cuda: build/polygrad_test require-qwen3-gguf
	$(SAN_RUN) POLY_QWEN3_GGUF="$(QWEN3_GGUF)" ./build/polygrad_test --require-no-skips qwen3.forward_cuda

# Set HF_PYTHON to an environment containing the HF/Torch reference stack.
# Missing dependencies and offline fixture misses are failures, not passes.
HF_PYTHON ?= $(PARITY_PY)
LLAMA_CHECKPOINT ?= temp/llama-stories15m
LLAMA_TEST_DEVICES ?= cpu
.PHONY: fetch-llama-pretrained test-llama-pretrained
# Download only the pinned 61 MB checkpoint, not ONNX variants or pickle files.
fetch-llama-pretrained:
	$(HF_PYTHON) -c "from huggingface_hub import snapshot_download; snapshot_download('Xenova/llama2.c-stories15M', revision='17c2f1eabe1e163acc15ad35e225794e7b907682', allow_patterns=['config.json', 'model.safetensors'], local_dir='$(LLAMA_CHECKPOINT)')"

test-llama-pretrained: build/libpolygrad.so
	PYTEST_ADDOPTS= POLY_REQUIRE_LLAMA=1 POLY_LLAMA_CHECKPOINT=$(abspath $(LLAMA_CHECKPOINT)) \
		LLAMA_TEST_DEVICES='$(LLAMA_TEST_DEVICES)' POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py \
		$(HF_PYTHON) -m pytest py/tests/test_llama_pretrained.py -o addopts= -v -s

LLAMA32_CHECKPOINT ?= temp/llama32-1b
LLAMA32_ORACLE ?= temp/llama32-reference.npz
LLAMA32_TEST_DEVICES ?= cpu
.PHONY: test-llama32-pretrained
# Keep the 1B reference and each F32 Polygrad model in separate processes.
test-llama32-pretrained: build/libpolygrad.so
	@test -n "$(strip $(LLAMA32_TEST_DEVICES))" || { echo 'LLAMA32_TEST_DEVICES is empty'; exit 2; }
	$(HF_PYTHON) test/llama32_pretrained.py reference --checkpoint '$(LLAMA32_CHECKPOINT)' --oracle '$(LLAMA32_ORACLE)'
	@set -e; for llama_device in $(LLAMA32_TEST_DEVICES); do \
		POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) test/llama32_pretrained.py verify \
			--checkpoint '$(LLAMA32_CHECKPOINT)' --oracle '$(LLAMA32_ORACLE)' --device "$$llama_device"; \
	done

test-hf-e2e: build/libpolygrad.so
	PYTEST_ADDOPTS= POLY_REQUIRE_HF=1 POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py \
		$(HF_PYTHON) -m pytest py/tests/test_hf_e2e.py -o addopts= -v

test-release-gates: build/polygrad_test build/libpolygrad.so
	PYTEST_ADDOPTS= POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py \
		$(HF_PYTHON) -m pytest py/tests/test_release_gates.py -o addopts= -v

# Backend-specific tests only. --specific requires TEST_BACKEND and an exact
# suite match, so portable tests with backend names remain in test-common-*.
test-specific-cuda: build/polygrad_test
	# Each probe must initialize CUDA in a fresh process, before other CUDA tests.
	$(SAN_RUN) POLY_DEV=cuda ./build/polygrad_test --require-no-skips cuda.concurrent_initialization
	$(SAN_RUN) POLY_DEV=cuda ./build/polygrad_test --require-no-skips cuda.preserves_caller_context
	$(SAN_RUN) POLY_DEV=cuda ./build/polygrad_test --require-no-skips --specific cuda

test-specific-hip: build/polygrad_test
	$(SAN_RUN) POLY_DEV=hip ./build/polygrad_test --require-no-skips --specific hip

test-harness-skip-accounting: build/polygrad_test
	@mkdir -p build
	@set +e; \
	  POLY_TEST_FORCE_RUNTIME_SKIP=1 $(SAN_RUN) \
	    ./build/polygrad_test --require-no-skips --specific harness \
	    > build/test-harness-skip.log 2>&1; \
	  rc=$$?; set -e; cat build/test-harness-skip.log; \
	  test $$rc -eq 2

.PHONY: test-semantic-invariants test-gc-stress
INVARIANT_DEVICES ?= CPU INTERP
INVARIANT_SEED ?= 20261221
GC_STRESS = POLY_GC_STRESS=1 POLY_CHECK_RESIDENCY=1
test-gc-stress: build/polygrad_test
	@set -e; for case in residency poly_selftest gradient_result_placement \
	    model.later_build_failure_unwinds_named_value_snapshot_and_residency \
	    model.imported_store_bounds_preserve_cache_bytes \
	    model.tied_parameter_aliases_share_one_adam_state_family \
	    model.adam_optimizer_state_is_named_checkpoint_state; do \
	  $(SAN_RUN) $(GC_STRESS) ./build/polygrad_test --require-no-skips "$$case"; \
	done

test-semantic-invariants: test-gc-stress build/libpolygrad.so
	$(GC_STRESS) POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=$(abspath py) $(PARITY_PY) \
	  test/test_semantic_invariants.py --devices $(INVARIANT_DEVICES) --seed $(INVARIANT_SEED)

test-parity: build/polygrad_parity_runner
	$(SAN_RUN) CACHELEVEL=0 $(PARITY_PY) $(PARITY_SCRIPT) --runner build/polygrad_parity_runner --mode values

test-parity-opt: build/polygrad_parity_runner
	$(SAN_RUN) CACHELEVEL=0 $(PARITY_PY) $(PARITY_SCRIPT) --runner build/polygrad_parity_runner --mode values

.PHONY: test-parity-ir-controls
test-parity-ir-controls: build/polygrad_parity_runner
	$(SAN_RUN) CACHELEVEL=0 $(PARITY_PY) test/test_ir_backport.py

test-parity-ir: build/polygrad_parity_runner test-parity-ir-controls
	$(SAN_RUN) CACHELEVEL=0 $(PARITY_PY) $(PARITY_SCRIPT) --runner build/polygrad_parity_runner --mode full --no-opt

test-parity-ir-opt: build/polygrad_parity_runner test-parity-ir-controls
	$(SAN_RUN) CACHELEVEL=0 $(PARITY_PY) $(PARITY_SCRIPT) --runner build/polygrad_parity_runner --mode full

GRAPH_PARITY_DIR ?= temp/parity_graph
GRAPH_PARITY_CASE_ARGS ?=
DEBUG_PARITY_DIR ?= temp/debug_parity

.PHONY: test-debug-parity
build/debug_parity_bridge.so: test/debug_parity_bridge.c $(PROJECT_HEADERS) build/libpolygrad.so
	$(CC) $(CFLAGS_COMMON) -fPIC -shared -o $@ $< -Lbuild -lpolygrad -Wl,-rpath,'$$ORIGIN'

test-debug-parity: build/debug_parity_bridge.so
	$(PARITY_PY) test/test_debug_parity.py
	$(PARITY_PY) test/debug_parity.py --output $(DEBUG_PARITY_DIR)

# Keep the bounded release gate list unchanged while checking this contract
# whenever the maintained graph-parity gate runs.
test-parity-graph: test-debug-parity

OP_PARITY_DIR ?= temp/parity_ops
COMPAT_TIER1_DIR ?= temp/tinygrad_compat_tier1
COMPAT_CONVNEXT_DIR ?= temp/tinygrad_compat_convnext
UPSTREAM_COMPAT_DIR ?= temp/tinygrad_upstream
UPSTREAM_COMPAT_TESTS ?=
UPSTREAM_COMPAT_ARGS ?=
UPSTREAM_COMPAT_BASELINE ?= scripts/tinygrad_upstream.json

.PHONY: test-upstream-runner test-compat-tinygrad-upstream test-compat-tinygrad-upstream-ratchet test-compat-tinygrad-ops
test-upstream-runner:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. $(PYTHON) -m pytest -q py/tests/test_tinygrad_upstream.py

# Use a fresh directory for each run; no source edits, import stubs or auto-accept.
test-compat-tinygrad-upstream: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --output $(UPSTREAM_COMPAT_DIR) \
		$(foreach t,$(UPSTREAM_COMPAT_TESTS),--test $(t)) $(UPSTREAM_COMPAT_ARGS)

# Explicit adapted CPU lane: no numerical/gradient test bodies are changed.
test-compat-tinygrad-ops: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --output $(UPSTREAM_COMPAT_DIR) \
		--adapter cpu-ops --test test/runtime/test_ops.py --test test/null/test_ops.py $(UPSTREAM_COMPAT_ARGS)

.PHONY: test-compat-tinygrad-nn
.PHONY: test-compat-tinygrad-dtype
test-compat-tinygrad-dtype: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --output $(UPSTREAM_COMPAT_DIR) \
		--adapter cpu-dtype --test test/runtime/test_dtype.py $(UPSTREAM_COMPAT_ARGS)

test-compat-tinygrad-nn: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --output $(UPSTREAM_COMPAT_DIR) \
		--adapter cpu-nn --baseline $(UPSTREAM_COMPAT_BASELINE) \
		--test test/runtime/test_nn.py --test test/runtime/test_optim.py --test test/null/test_nn.py $(UPSTREAM_COMPAT_ARGS)

.PHONY: test-model-workloads test-generative-soak test-whisper
.PHONY: test-gated-delta
.PHONY: test-qwen35 qwen35-fixture qwen35-image-fixture
test-qwen35: build/libpolygrad.so build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test --filter typed_weight_binding
	$(SAN_RUN) ./build/polygrad_test --filter qwen35_config
	POLY_LIB="$(CURDIR)/build/libpolygrad.so" PYTHONPATH=py $(HF_PYTHON) -m pytest -q test/external/test_qwen35_hf.py

qwen35-fixture:
	$(HF_PYTHON) test/generate_qwen35_fixture.py

qwen35-image-fixture:
	$(HF_PYTHON) test/generate_qwen35_fixture.py --vision

test-gated-delta: build/libpolygrad.so build/polygrad_test
	$(SAN_RUN) ./build/polygrad_test --filter gated_delta
	POLY_LIB="$(CURDIR)/build/libpolygrad.so" PYTHONPATH=py $(HF_PYTHON) -m pytest -q py/tests/test_gated_delta.py test/external/test_gated_delta_hf.py

test-whisper: build/libpolygrad.so
	POLY_LIB="$(CURDIR)/build/libpolygrad.so" PYTHONPATH=py $(HF_PYTHON) -m pytest -q py/tests/test_whisper.py

test-model-workloads: build/libpolygrad.so
	MODEL_WORKLOAD_ENGINE=tinygrad DEV=CPU PYTHONPATH=references/tinygrad_latest \
		$(HF_PYTHON) -m pytest -q -s py/tests/test_model_workloads.py
	POLY_LIB="$(CURDIR)/build/libpolygrad.so" PYTHONPATH=py \
		$(HF_PYTHON) -m pytest -q -s py/tests/test_model_workloads.py

.PHONY: generate-tabular-fixtures
generate-tabular-fixtures:
	@test -n "$(TABM_REFERENCE_DIR)" -a -n "$(NUM_EMBEDDINGS_REFERENCE_DIR)" || { echo 'Set TABM_REFERENCE_DIR and NUM_EMBEDDINGS_REFERENCE_DIR to source-locked reference directories'; exit 1; }
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEV=CPU $(HF_PYTHON) test/generate_tabular_fixture.py \
		--tabm "$(TABM_REFERENCE_DIR)" --embeddings "$(NUM_EMBEDDINGS_REFERENCE_DIR)" > test/fixtures/tabm_training.json

SOAK_SECONDS ?= 180
SOAK_DEVICE ?= cpu
test-generative-soak: build/libpolygrad.so
	POLY_LIB="$(CURDIR)/build/libpolygrad.so" PYTHONPATH=py \
		POLY_SOAK_SECONDS=$(SOAK_SECONDS) POLY_SOAK_DEVICE=$(SOAK_DEVICE) \
		$(PARITY_PY) -m pytest -q -s py/tests/test_hf.py -k test_transformer_generation_soak

.PHONY: test-compat-tinygrad-suite
# Diagnostic refresh of all selected upstream files. Run every lane even when
# one reports known failures; this is not a passing-baseline/allowance gate.
test-compat-tinygrad-suite: build/libpolygrad.so
	@status=0; \
	$(MAKE) test-compat-tinygrad-upstream UPSTREAM_COMPAT_DIR="$(UPSTREAM_COMPAT_DIR)/tensor" UPSTREAM_COMPAT_ARGS="--adapter cpu-tensor $(UPSTREAM_COMPAT_ARGS)" \
	  UPSTREAM_COMPAT_TESTS="$$($(PARITY_PY) -c 'import json; print(" ".join(json.load(open("$(UPSTREAM_COMPAT_BASELINE)"))["cpu-tensor"]["contract"]["test_sha256"]))')" || status=1; \
	$(MAKE) test-compat-tinygrad-ops UPSTREAM_COMPAT_DIR="$(UPSTREAM_COMPAT_DIR)/ops" || status=1; \
	$(MAKE) test-compat-tinygrad-nn UPSTREAM_COMPAT_DIR="$(UPSTREAM_COMPAT_DIR)/nn" || status=1; \
	exit $$status

test-compat-tinygrad-upstream-ratchet: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --output $(UPSTREAM_COMPAT_DIR) \
		--adapter cpu-tensor --baseline $(UPSTREAM_COMPAT_BASELINE) $(UPSTREAM_COMPAT_ARGS)

# Ordinary upstream bodies, no Model or explicit Runtime. Keep each lane's
# overrides in its report; Tinygrad remains the same CPU control.
UPSTREAM_POLICY_TESTS ?= test/runtime/test_setitem.py test/runtime/test_tensor.py test/null/test_indexing.py
.PHONY: test-compat-tinygrad-policy
test-compat-tinygrad-policy: build/libpolygrad.so
	$(PARITY_PY) scripts/tinygrad_upstream.py --adapter cpu-tensor --policy-matrix --baseline $(UPSTREAM_COMPAT_BASELINE) \
	  $(foreach test,$(UPSTREAM_POLICY_TESTS),--test $(test)) \
	  --output "$(UPSTREAM_COMPAT_DIR)" $(UPSTREAM_COMPAT_ARGS)

test-parity-graph parity-graph-report: build/libpolygrad.so
	@mkdir -p $(GRAPH_PARITY_DIR) temp/cc_tmp
	ENGINE=tinygrad DEV=CPU PYTHONPATH=references/tinygrad_latest $(PARITY_PY) \
		test/tensor_graph_cases.py $(GRAPH_PARITY_CASE_ARGS) > $(GRAPH_PARITY_DIR)/tinygrad.json
	ENGINE=polygrad POLY_DEV=cpu POLY_TMPDIR=$(abspath temp/cc_tmp) TMPDIR=$(abspath temp/cc_tmp) \
		POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) \
		test/tensor_graph_cases.py $(GRAPH_PARITY_CASE_ARGS) > $(GRAPH_PARITY_DIR)/polygrad.json
	$(PARITY_PY) test/compare_tensor_graphs.py \
		$(GRAPH_PARITY_DIR)/tinygrad.json $(GRAPH_PARITY_DIR)/polygrad.json \
		$(if $(filter parity-graph-report,$@),--report-only,) \
		--output $(GRAPH_PARITY_DIR)/report.json

reference-migration-report: parity-graph-report
	@mkdir -p temp/xdg_cache
	@command -v "$(ARCHBIRD)" >/dev/null 2>&1 || { \
	  echo 'Archbird not found; install it on PATH or set ARCHBIRD=/path/to/archbird' >&2; exit 1; }; \
	  XDG_CACHE_HOME=$(abspath temp/xdg_cache) "$(ARCHBIRD)" map . \
	    --format json --output temp/archbird-polygrad.json --check
	$(PARITY_PY) scripts/reference_migration.py \
		--graph-report $(GRAPH_PARITY_DIR)/report.json \
		--archbird-map temp/archbird-polygrad.json

MIGRATION_EVIDENCE ?= temp/reference_migration/evidence.json
.PHONY: test-reference-migration reference-migration-check
test-reference-migration:
	PYTHONPATH=. $(PARITY_PY) -m pytest -q py/tests/test_reference_migration.py

# Validate frozen evidence without silently rebuilding or replacing its inputs.
reference-migration-check: test-reference-migration
	$(PARITY_PY) scripts/reference_migration.py --strict \
		--graph-report $(GRAPH_PARITY_DIR)/report.json \
		--archbird-map '' --evidence $(MIGRATION_EVIDENCE)

REFERENCE_RELEASE_DIR ?= temp/reference_release
.PHONY: test-reference-parity
test-reference-parity: test-reference-migration
	$(PARITY_PY) scripts/reference_migration.py --release \
		--graph-report $(GRAPH_PARITY_DIR)/report.json --archbird-map '' \
		--json-output $(REFERENCE_RELEASE_DIR)/ledger.json \
		--markdown-output $(REFERENCE_RELEASE_DIR)/ledger.md

test-parity-op-census parity-op-census-report: build/libpolygrad.so
	@mkdir -p $(OP_PARITY_DIR)
	POLY_LIB=$(abspath build/libpolygrad.so) \
		PYTHONPATH=py:references/tinygrad_latest $(PARITY_PY) \
		test/op_vocabulary_census.py \
		$(if $(filter parity-op-census-report,$@),--report-only,) \
		--output $(OP_PARITY_DIR)/report.json

.PHONY: test-release-op-census
test-release-op-census: build/libpolygrad.so
	@mkdir -p $(OP_PARITY_DIR)
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py:references/tinygrad_latest \
		$(PARITY_PY) test/op_vocabulary_census.py \
		--release-scope test/fixtures/release_scope.json --output $(OP_PARITY_DIR)/report.json

test-compat-tinygrad-tier1: build/libpolygrad.so
	@mkdir -p $(COMPAT_TIER1_DIR) temp/cc_tmp
	ENGINE=tinygrad DEV=CPU PYTHONPATH=test:references/tinygrad_latest $(PARITY_PY) \
		test/tinygrad_compat_cases.py > $(COMPAT_TIER1_DIR)/tinygrad.json
	ENGINE=polygrad DEV=CPU POLY_DEV= \
		POLY_TMPDIR=$(abspath temp/cc_tmp) TMPDIR=$(abspath temp/cc_tmp) \
		POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=test:py $(PARITY_PY) \
		test/tinygrad_compat_cases.py > $(COMPAT_TIER1_DIR)/polygrad.json
	$(PARITY_PY) test/compare_tinygrad_compat.py \
		$(COMPAT_TIER1_DIR)/tinygrad.json $(COMPAT_TIER1_DIR)/polygrad.json \
		--output $(COMPAT_TIER1_DIR)/report.json

test-compat-tinygrad-convnext: build/libpolygrad.so
	@mkdir -p $(COMPAT_CONVNEXT_DIR) temp/cc_tmp
	ENGINE=tinygrad COMPAT_CASES=convnext DEV=CPU PYTHONPATH=test:references/tinygrad_latest $(PARITY_PY) \
		test/tinygrad_compat_cases.py > $(COMPAT_CONVNEXT_DIR)/tinygrad.json
	ENGINE=polygrad COMPAT_CASES=convnext DEV=CPU POLY_DEV= \
		POLY_TMPDIR=$(abspath temp/cc_tmp) TMPDIR=$(abspath temp/cc_tmp) \
		POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=test:py $(PARITY_PY) \
		test/tinygrad_compat_cases.py > $(COMPAT_CONVNEXT_DIR)/polygrad.json
	$(PARITY_PY) test/compare_tinygrad_compat.py \
		$(COMPAT_CONVNEXT_DIR)/tinygrad.json $(COMPAT_CONVNEXT_DIR)/polygrad.json \
		--output $(COMPAT_CONVNEXT_DIR)/report.json

Z3_FUZZ_ITERS ?= 128
Z3_FUZZ_SEED ?= 0
.PHONY: test-symbolic-z3-supported test-symbolic-z3-fixed
test-symbolic-z3: test-symbolic-z3-supported test-symbolic-z3-fixed

# Fixed-width overflow proofs are stricter than pinned Tinygrad's symbolic
# interval rules. Keep that independent failing oracle out of parity acceptance.
test-symbolic-z3-supported: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) $(PARITY_PY) \
		test/external/fuzz_symbolic_z3.py --mode general --seed $(Z3_FUZZ_SEED) --iters $(Z3_FUZZ_ITERS)
	POLY_LIB=$(abspath build/libpolygrad.so) $(PARITY_PY) \
		test/external/fuzz_symbolic_z3.py --mode div --seed $(Z3_FUZZ_SEED) --iters $(Z3_FUZZ_ITERS)

test-symbolic-z3-fixed: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) $(PARITY_PY) \
		test/external/fuzz_symbolic_z3.py --mode fixed --seed $(Z3_FUZZ_SEED) --iters $(Z3_FUZZ_ITERS)

# C tests write diagnostic modules and compiler/cache fixtures under temp/.
temp:
	@mkdir -p $@

build/polygrad_test: $(SRC) $(CODEC_SRC) $(TEST_SRC) $(PROJECT_HEADERS) Makefile | temp
	@mkdir -p build
	$(CC) $(CFLAGS_DEBUG) -DPOLY_TESTING -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

build/polygrad_test_filc: $(FILC_SRC) $(CODEC_SRC) $(TEST_SRC) | temp
	@mkdir -p build
	$(FILC) $(FILC_CFLAGS_DEBUG) -o $@ $(filter %.c,$^) -lm -ldl

test-filc-interp-fast: build/polygrad_test_filc
	POLY_DEV=interp CC=$(FILC) ./build/polygrad_test_filc --fast

build/polygrad_parity_runner: $(SRC) $(CODEC_SRC) $(PARITY_RUNNER_SRC)
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) $(LDFLAGS)

bench: build/bench_polygrad
	./build/bench_polygrad

build/bench_polygrad: $(SRC) $(CODEC_SRC) bench/bench_polygrad.c
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl

BENCH_SMOKE_JSON ?= bench/results/smoke-latest.json
BENCH_LOCAL_BASELINE ?= bench/baselines/local/$(shell hostname -s)-cpu.json
BENCH_BASELINE ?= $(BENCH_LOCAL_BASELINE)
BENCH_CI_BASELINE ?=
BENCH_SMOKE_ARGS ?=
BENCH_COMPARE_ARGS ?=

build/bench_smoke: $(SRC) $(CODEC_SRC) bench/bench_smoke.c
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl

bench-smoke: build/bench_smoke
	$(PYTHON) bench/bench_smoke.py --runner $< --output $(BENCH_SMOKE_JSON) $(BENCH_SMOKE_ARGS)

bench-local-baseline: build/bench_smoke
	$(PYTHON) bench/bench_smoke.py --runner $< --output $(BENCH_LOCAL_BASELINE) $(BENCH_SMOKE_ARGS)
	@echo "Updated local benchmark baseline: $(BENCH_LOCAL_BASELINE)"

bench-update-local-baseline: bench-local-baseline

bench-smoke-regression: bench-smoke
	$(PYTHON) bench/bench_compare_abs.py $(BENCH_BASELINE) $(BENCH_SMOKE_JSON) $(BENCH_COMPARE_ARGS)

C_PERF_OUTPUT ?= temp/c-performance/report.json
.PHONY: test-release-c-performance
test-release-c-performance:
	$(PARITY_PY) bench/bench_c_paired.py --cc '$(RELEASE_CC)' --output '$(C_PERF_OUTPUT)'

bench-ci-regression: bench-smoke
	@if [ -z "$(BENCH_CI_BASELINE)" ]; then \
		echo "Set BENCH_CI_BASELINE=path/to/runner-specific-baseline.json"; \
		exit 2; \
	fi
	$(PYTHON) bench/bench_compare_abs.py $(BENCH_CI_BASELINE) $(BENCH_SMOKE_JSON) $(BENCH_COMPARE_ARGS)

ifeq ($(HAS_CUDA), 1)
bench-cuda: build/bench_cuda
	./build/bench_cuda

bench-model-cuda: build/libpolygrad.so js/build/Release/polygrad_napi.node
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=references/tinygrad_latest $(PARITY_PY) bench/bench_model_cuda_vs_tinygrad.py

# Bounded semantic gate for the exact pinned HLB source. The Python driver
# owns engine-specific caches, model bytes, provenance, and comparison output.
HLB_BENCH_DIR ?= build/bench-hlb
bench-hlb-cuda-semantic: build/libpolygrad.so
	@mkdir -p "$(HLB_BENCH_DIR)"
	@set -eu; \
		run_root=$$(mktemp -d -p "$(HLB_BENCH_DIR)" .semantic.XXXXXX); \
		rmdir "$$run_root"; \
		$(PARITY_PY) bench/bench_hlb_cifar.py \
			$(HLB_BENCH_ARGS) \
			--mode semantic \
			--python $(PARITY_PY) --polygrad-lib $(abspath build/libpolygrad.so) \
			--output-dir "$$run_root"; \
		test -s "$$run_root/comparison.json"

# No-live-Tensor bounded timing gate. The driver first requires a fresh
# one-step semantic canary on the same source/library/state, then records
# deterministic eager/capture/replay windows in both process orders.
bench-hlb-cuda-timing: build/libpolygrad.so
	@mkdir -p "$(HLB_BENCH_DIR)"
	@set -eu; \
		run_root=$$(mktemp -d -p "$(HLB_BENCH_DIR)" .timing.XXXXXX); \
		rmdir "$$run_root"; \
		$(PARITY_PY) bench/bench_hlb_cifar.py \
			$(HLB_BENCH_ARGS) \
			--mode timing \
			--python $(PARITY_PY) --polygrad-lib $(abspath build/libpolygrad.so) \
			--output-dir "$$run_root"; \
		test -s "$$run_root/comparison.json"

bench-hlb-cuda-manifest: build/libpolygrad.so
	$(PARITY_PY) bench/bench_hlb_cifar.py --manifest-only \
		--python $(PARITY_PY) --polygrad-lib $(abspath build/libpolygrad.so)

build/bench_cuda: $(SRC) $(CODEC_SRC) bench/bench_cuda.c
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl

test-parity-cuda: build/polygrad_parity_runner_cuda
	CACHELEVEL=0 $(PARITY_PY) $(PARITY_SCRIPT) \
		--runner build/polygrad_parity_runner_cuda --cuda --mode values --atol 1e-4

build/polygrad_parity_runner_cuda: $(SRC) $(CODEC_SRC) $(PARITY_RUNNER_SRC)
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl
else
bench-hlb-cuda-semantic bench-hlb-cuda-timing bench-hlb-cuda-manifest:
	@echo "This target requires HAS_CUDA=1" >&2
	@false
endif

ifeq ($(HAS_HIP), 1)
test-parity-hip: build/polygrad_parity_runner_hip
	CACHELEVEL=0 TINYGRAD_ROOT=tinygrad_latest \
		$(PARITY_PY) $(PARITY_SCRIPT) \
		--runner build/polygrad_parity_runner_hip --hip --mode values --atol 1e-4

build/polygrad_parity_runner_hip: $(SRC) $(CODEC_SRC) $(PARITY_RUNNER_SRC)
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl

bench-hip: build/bench_hip
	./build/bench_hip

build/bench_hip: bench/bench_hip.c $(SRC) $(CODEC_SRC)
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -o $@ $(filter %.c,$^) -lm -ldl
endif

BENCH_JSON = $(shell ls -t bench/results/2*.json 2>/dev/null | head -1)
BENCH_JAX_JS_ITERS ?= 40
BENCH_JAX_JS_WARMUP ?= 10
BENCH_JAX_JS_LARGE_ITERS ?= 3
BENCH_JAX_JS_MATMUL_SIZES ?= 64,128,256,512,1024,2048
BENCH_JAX_JS_MODEL_CASES ?= mlp_small,mlp_token,mlp_batch,qwen_ffn_token,qwen_ffn_batch
BENCH_JAX_JS_EXTRA ?=
BENCH_RATIO_LOCAL_BASELINE ?= bench/baselines/local/$(shell hostname -s)-ratios.json
BENCH_RATIO_BASELINE ?= $(BENCH_RATIO_LOCAL_BASELINE)

bench-ratios: build/libpolygrad.so wasm-pkg
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) bench/bench_ratios.py
	$(NODE) bench/bench_ratios.js --json-file $$(ls -t bench/results/2*.json | head -1)

bench-parity: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) $(PARITY_PY) bench/bench_tinygrad_parity.py

RENDERER_ARGS ?=
.PHONY: bench-renderers test-bench-renderers test-renderer-gradients
bench-renderers: build/libpolygrad.so wasm-pkg
	EMCC=$(EMCC) NODE=$(NODE) $(PYTHON) bench/bench_renderers.py $(RENDERER_ARGS)

test-bench-renderers: | temp
	$(PYTHON) bench/test_renderers.py

RENDERER_GRAD_BACKENDS ?= pg-clang pg-x86
test-renderer-gradients: build/libpolygrad.so $(if $(filter pg-wasm%,$(RENDERER_GRAD_BACKENDS)),wasm-pkg) | temp
	@set -e; for backend in $(RENDERER_GRAD_BACKENDS); do \
		NODE=$(NODE) $(PYTHON) bench/check_renderer_gradients.py --backend $$backend $(RENDERER_ARGS); \
	done

KV_BENCH_ARGS ?=
.PHONY: bench-kv
bench-kv: build/libpolygrad.so
	$(PARITY_PY) bench/bench_kv.py $(KV_BENCH_ARGS)

.PHONY: test-bench-wasm
test-bench-wasm:
	$(NODE) --test bench/test_wasm_checks.mjs bench/test_webgpu_profile.mjs

.PHONY: bench-cpu-tiles test-bench-cpu-tiles
test-bench-cpu-tiles:
	$(PARITY_PY) bench/test_cpu_tiles_bindings.py

bench-cpu-tiles:
	$(PARITY_PY) bench/bench_cpu_tiles.py $(CPU_TILE_BENCH_ARGS)

.PHONY: bench-kernel-targets
.PHONY: test-kernels test-examples
# Require a real selected provider on each supported target, not just a
# numerically correct generic fallback. Keep ordinary parity gates kernels-off.
test-kernels: build/libpolygrad.so js/build/Release/polygrad_napi.node wasm-pkg
	POLY_REQUIRE_KERNELS=1 POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) -m pytest -q py/tests/test_cpu_gemm.py py/tests/test_segment_sum.py
	POLY_REQUIRE_KERNELS=1 POLY_DEV=cpu POLY_TEST_FILTER='Model portable GEMM selection' $(NODE) js/test/test_native.js
	POLY_REQUIRE_KERNELS=1 POLY_TEST_FILTER='Model portable GEMM selection' $(NODE) js/test/test_wasm.js
	POLY_ONNX_ENCODER_DIR= POLY_TEST_FILTER='Model portable GEMM selection' POLY_BROWSER_DEVICES=auto,webgpu POLY_BROWSER_SKIP_UNAVAILABLE=0 $(MAKE) test-browser
	POLY_DEV=cpu POLY_TEST_FILTER='Model interval sum' $(NODE) js/test/test_native.js
	POLY_TEST_FILTER='Model interval sum' $(NODE) js/test/test_wasm.js
	POLY_ONNX_ENCODER_DIR= POLY_TEST_FILTER='Model interval sum' POLY_BROWSER_DEVICES=auto,webgpu POLY_BROWSER_SKIP_UNAVAILABLE=0 $(MAKE) test-browser

EXAMPLE_BINS = $(patsubst examples/%.c,build/examples/%,$(wildcard examples/*.c))
build/examples/c/%: examples/c/%.c build/libpolygrad.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_COMMON) -Werror $< build/libpolygrad.a -lm -ldl -o $@

build/examples/%: examples/%.c build/libpolygrad.so
	@mkdir -p build/examples
	$(CC) $(CFLAGS_COMMON) -Werror $< -Lbuild -lpolygrad -lm -ldl -Wl,-rpath,'$$ORIGIN/..' -o $@

.PHONY: test-training-examples
test-training-examples: build/libpolygrad.so js/build/Release/polygrad_napi.node wasm-pkg
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py NODE=$(NODE) $(PYTHON) -m pytest -q py/tests/test_examples.py

test-examples: $(EXAMPLE_BINS) test-training-examples
	@set -e; for example in $(EXAMPLE_BINS); do echo "RUN $$example"; "$$example"; done

KERNEL_TARGET_ARGS ?=
bench-kernel-targets: build-js
	$(NODE) bench/bench_kernel_targets.mjs $(KERNEL_TARGET_ARGS)

bench-jax-js-wasm: wasm-pkg
	$(NODE) bench/bench_jax_js_wasm.mjs --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) $(BENCH_JAX_JS_EXTRA)

bench-jax-js-matmul-wasm: wasm-pkg
	$(NODE) bench/bench_jax_js_matmul_wasm.mjs --sizes $(BENCH_JAX_JS_MATMUL_SIZES) --no-openblas --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) --large-iters $(BENCH_JAX_JS_LARGE_ITERS) $(BENCH_JAX_JS_EXTRA)

bench-jax-js-model-wasm: wasm-pkg
	$(NODE) bench/bench_jax_js_model_wasm.mjs --cases $(BENCH_JAX_JS_MODEL_CASES) --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) $(BENCH_JAX_JS_EXTRA)

bench-jax-js-browser-wasm: wasm-pkg
	cd js && bash scripts/build-browser.sh
	$(NODE) bench/bench_jax_js_browser_wasm.mjs

bench-jax-js-browser-matmul-wasm: wasm-pkg
	cd js && bash scripts/build-browser.sh
	$(NODE) bench/bench_jax_js_browser_matmul_wasm.mjs --sizes $(BENCH_JAX_JS_MATMUL_SIZES) --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) --large-iters $(BENCH_JAX_JS_LARGE_ITERS) $(BENCH_JAX_JS_EXTRA)

bench-jax-js-browser-model-wasm: wasm-pkg
	cd js && bash scripts/build-browser.sh
	$(NODE) bench/bench_jax_js_browser_model_wasm.mjs --cases $(BENCH_JAX_JS_MODEL_CASES) --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) $(BENCH_JAX_JS_EXTRA)

# Frozen bundle from a separately built checkout; never replace it automatically.
BENCH_WASM_BASELINE ?=
BENCH_WASM_MAX_SLOWDOWN ?= 0.10
BENCH_WASM_PAGE_PAIRS ?= 10
BENCH_WASM_QUALIFY_OUTPUT ?= temp/performance/qualification-$(shell date -u +%Y%m%dT%H%M%S).json
.PHONY: bench-wasm-regression bench-wasm-qualify
bench-wasm-regression:
	@test -n "$(BENCH_WASM_BASELINE)" || { echo 'Set BENCH_WASM_BASELINE to a separately built browser bundle'; exit 2; }
	$(MAKE) bench-wasm-qualify
	$(MAKE) bench-jax-js-browser-model-wasm BENCH_JAX_JS_ITERS=40 BENCH_JAX_JS_WARMUP=5 BENCH_JAX_JS_EXTRA='--polygrad-only --page-pairs $(BENCH_WASM_PAGE_PAIRS) --baseline $(BENCH_WASM_BASELINE) --max-slowdown $(BENCH_WASM_MAX_SLOWDOWN) $(BENCH_JAX_JS_EXTRA)'

# Qualification never promotes a baseline. Exit 2 means the measurement is not
# precise enough, including failed A/A equivalence or missed planted slowdowns.
bench-wasm-qualify:
	@test -n "$(BENCH_WASM_BASELINE)" || { echo 'Set BENCH_WASM_BASELINE to a frozen browser bundle'; exit 2; }
	$(MAKE) bench-jax-js-browser-model-wasm BENCH_JAX_JS_ITERS=40 BENCH_JAX_JS_WARMUP=5 BENCH_JAX_JS_EXTRA='--qualify --page-pairs $(BENCH_WASM_PAGE_PAIRS) --baseline $(BENCH_WASM_BASELINE) $(BENCH_JAX_JS_EXTRA) --output $(BENCH_WASM_QUALIFY_OUTPUT)'

# Binaryen's disassembler (bundled beside Emscripten); override for other layouts.
WASM_DIS ?= $(dir $(shell command -v $(EMCC)))../bin/wasm-dis
.PHONY: test-wasm-performance-structure update-wasm-performance-structure
test-wasm-performance-structure update-wasm-performance-structure: test-bench-wasm wasm-pkg
	cd js && bash scripts/build-browser.sh
	WASM_DIS=$(WASM_DIS) $(NODE) bench/bench_jax_js_browser_model_wasm.mjs --structure --pipeline whole --warmup 0 --iters 1 --snapshot test/fixtures/wasm_performance_default.json $(if $(filter update-%,$@),--update-snapshot)
	WASM_DIS=$(WASM_DIS) $(NODE) bench/bench_jax_js_browser_model_wasm.mjs --structure --pipeline whole --kernels --warmup 0 --iters 1 --snapshot test/fixtures/wasm_performance_kernels.json $(if $(filter update-%,$@),--update-snapshot)
	WASM_DIS=$(WASM_DIS) $(NODE) bench/bench_jax_js_browser_model_wasm.mjs --structure --pipeline whole --no-kernels --warmup 0 --iters 1 --snapshot test/fixtures/wasm_performance_generic.json $(if $(filter update-%,$@),--update-snapshot)

.PHONY: bench-jax-js-browser-model-webgpu
bench-jax-js-browser-model-webgpu: wasm-pkg
	cd js && bash scripts/build-browser.sh
	$(NODE) bench/bench_jax_js_browser_model_wasm.mjs --device webgpu --cases $(BENCH_JAX_JS_MODEL_CASES) --iters $(BENCH_JAX_JS_ITERS) --warmup $(BENCH_JAX_JS_WARMUP) $(BENCH_JAX_JS_EXTRA)

bench-compare:
	$(PYTHON) bench/bench_compare.py $(BENCH_RATIO_BASELINE) $$(ls -t bench/results/2*.json | head -1)

bench-compare-global:
	$(PYTHON) bench/bench_compare.py bench/results/baseline.json $$(ls -t bench/results/2*.json | head -1)

bench-regression: bench-ratios bench-compare

bench-ratio-local-baseline: bench-ratios
	@mkdir -p $$(dirname $(BENCH_RATIO_LOCAL_BASELINE))
	cp $$(ls -t bench/results/2*.json | head -1) $(BENCH_RATIO_LOCAL_BASELINE)
	@echo "Updated local ratio benchmark baseline: $(BENCH_RATIO_LOCAL_BASELINE)"

bench-update-local-ratio-baseline: bench-ratio-local-baseline

bench-update-baseline:
	cp $$(ls -t bench/results/2*.json | head -1) bench/results/baseline.json
	@echo "Updated global ratio benchmark baseline. Review before committing bench/results/baseline.json"

FUZZ_CC ?= clang
FUZZ_ARGS ?= -runs=256 -max_len=512 -timeout=5
FUZZ_SMOKE_ARGS ?= -runs=256 -max_len=512 -timeout=5
FUZZ_NIGHTLY_ARGS ?= -runs=8192 -max_len=2048 -timeout=10
FUZZ_WORK_DIR ?= temp/fuzz-corpus
FUZZ_SEED_DIR ?= test/corpus
FUZZ_ASAN_OPTIONS ?= symbolize=0:detect_leaks=1:protect_shadow_gap=0
FUZZ_RUN_ENV ?= ASAN_OPTIONS=$(FUZZ_ASAN_OPTIONS) UBSAN_OPTIONS=$(UBSAN_OPTIONS)
FUZZ_CFLAGS = -std=c11 -D_POSIX_C_SOURCE=200809L -g -O1 \
	-fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer \
	-fno-pie -no-pie \
	-Wall -Wextra -Wpedantic -Wno-unused-parameter -Isrc

fuzz: fuzz-symbolic fuzz-symbolic-div

fuzz-smoke:
	$(MAKE) fuzz FUZZ_ARGS="$(FUZZ_SMOKE_ARGS)"

# Coverage/sanitizer instrumentation can make bounded long-Loop seeds exceed 30s.
FUZZ_IMPORT_ARGS ?= -runs=512 -max_len=4096 -timeout=60 -rss_limit_mb=1024
.PHONY: fuzz-imports
fuzz-imports: build/fuzz_import
	$(PYTHON) test/import_corpus.py $(FUZZ_WORK_DIR)/imports
	@status=0; for format in ir bundle gguf safetensors onnx; do \
		mkdir -p "$(FUZZ_WORK_DIR)/artifacts/$$format" || exit 1; \
		POLY_FUZZ_FORMAT=$$format POLY_FUZZ_SEED_DIR=$(FUZZ_WORK_DIR)/imports/$$format \
		$(FUZZ_RUN_ENV) ./build/fuzz_import $(FUZZ_WORK_DIR)/imports/$$format $(FUZZ_IMPORT_ARGS) \
			-artifact_prefix="$(FUZZ_WORK_DIR)/artifacts/$$format/" || status=1; \
	done; exit $$status

build/fuzz_import: test/fuzz_import.c $(SRC) $(CODEC_SRC) $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

.PHONY: test-torch-checkpoint test-torch-checkpoint-reference fuzz-torch
test-torch-checkpoint: build/polygrad_test build/libpolygrad.so
	$(SAN_RUN) ./build/polygrad_test torch_checkpoint
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q py/tests/test_torch_checkpoint.py

test-torch-checkpoint-reference: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(HF_PYTHON) test/external/check_torch_checkpoint.py $(TORCH_CHECKPOINT_ARGS)

fuzz-torch: build/fuzz_torch
	$(PYTHON) test/torch_corpus.py $(FUZZ_WORK_DIR)/torch
	$(FUZZ_RUN_ENV) ./build/fuzz_torch $(FUZZ_WORK_DIR)/torch $(FUZZ_ARGS)

build/fuzz_torch: test/fuzz_torch.c src/loaders/torch_decode.c src/loaders/decoded.c src/dtype.c src/diagnostic.c src/loaders/torch_decode.h src/error.h src/diagnostic_layout.h Makefile
	@mkdir -p build
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

fuzz-nightly:
	$(MAKE) fuzz FUZZ_ARGS="$(FUZZ_NIGHTLY_ARGS)"

fuzz-symbolic: build/fuzz_sym
	@mkdir -p $(FUZZ_WORK_DIR)/symbolic
	$(FUZZ_RUN_ENV) ./build/fuzz_sym $(FUZZ_WORK_DIR)/symbolic $(FUZZ_SEED_DIR)/symbolic $(FUZZ_ARGS)

build/fuzz_sym: test/fuzz_sym.c $(SRC) $(CODEC_SRC)
	@mkdir -p build
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

fuzz-symbolic-div: build/fuzz_sym_div
	@mkdir -p $(FUZZ_WORK_DIR)/symbolic-div
	$(FUZZ_RUN_ENV) ./build/fuzz_sym_div $(FUZZ_WORK_DIR)/symbolic-div $(FUZZ_SEED_DIR)/symbolic-div $(FUZZ_ARGS)

build/fuzz_sym_div: test/fuzz_sym_div.c $(SRC) $(CODEC_SRC)
	@mkdir -p build
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

NODE ?= $(shell which node 2>/dev/null || echo node)
test-wasm: test-js-browser

.PHONY: package-c-sources
package-c-sources:
	@printf '%s\n' $(sort $(SRC) $(CODEC_SRC))

sync-source-mirrors:
	$(PYTHON) py/scripts/sync-csrc.py
	$(NODE) js/scripts/sync-csrc.js

verify-source-mirrors:
	$(PYTHON) scripts/verify-source-mirrors.py

.PHONY: test-headers
test-headers: build/libpolygrad-core-check.so
	$(PYTHON) scripts/check-headers.py

# Link every core object, without Model/interchange objects or unresolved symbols.
build/libpolygrad-core-check.so: $(SRC) $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS_RELEASE) -fPIC -shared -Wl,--no-undefined -o $@ $(filter %.c,$^) -lm -ldl

.PHONY: test-onnx generate-onnx-fixtures onnx-coverage
test-onnx: verify-source-mirrors build/libpolygrad.so
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q py/tests/test_onnx.py

generate-onnx-fixtures:
	DEV=CPU $(HF_PYTHON) test/generate_onnx_fixture.py --output test/fixtures/onnx.json

.PHONY: test-tokenizer test-tokenizer-parity test-tokenizer-hf
test-tokenizer: build/polygrad_test build/libpolygrad.so
	./build/polygrad_test tokenizer_json
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q py/tests/test_tokenizer.py

test-tokenizer-parity: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) -m pytest -q test/external/test_tokenizer_tinygrad.py

# Optional reference dependency: Python tokenizers and huggingface_hub.
test-tokenizer-hf: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q test/external/test_tokenizer_hf.py

onnx-coverage:
	$(PARITY_PY) scripts/onnx_coverage.py

# Diagnostic inventory: unsupported official cases remain failures, not a
# release ratchet. Pin exclusions are reported separately from passing cases.
ONNX_BACKEND_ARGS ?=
CPU_GEMM_ARGS ?=
.PHONY: bench-cpu-gemm
build/bench-cpu-gemm/generator: bench/kernels/cpu_gemm.c build/libpolygrad.so
	@mkdir -p build/bench-cpu-gemm
	$(CC) $(CFLAGS_RELEASE) -o $@ $< -Lbuild -lpolygrad -Wl,-rpath,'$$ORIGIN/..' -lm -ldl

build/bench-cpu-gemm/adapter.so: bench/kernels/cpu_gemm.c build/libpolygrad.so
	@mkdir -p build/bench-cpu-gemm
	$(CC) $(CFLAGS_RELEASE) -fPIC -shared -o $@ $< -Lbuild -lpolygrad -Wl,-rpath,'$$ORIGIN/..' -lm -ldl

bench-cpu-gemm: build/bench-cpu-gemm/generator build/bench-cpu-gemm/adapter.so
	DEV=CPU CC=clang NUM_CPU_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
		$(HF_PYTHON) bench/bench_cpu_gemm.py $(CPU_GEMM_ARGS)

ONNX_ENCODER_BENCH_ARGS ?=
.PHONY: test-onnx-backend fetch-onnx-encoders bench-onnx-encoders
test-onnx-backend: build/libpolygrad.so
	DEV=CPU POLY_LIB=$(abspath build/libpolygrad.so) NUM_CPU_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
		$(HF_PYTHON) test/external/onnx_backend.py $(ONNX_BACKEND_ARGS)

fetch-onnx-encoders:
	$(HF_PYTHON) bench/bench_onnx_encoders.py --fetch $(ONNX_ENCODER_BENCH_ARGS)

bench-onnx-encoders: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) $(HF_PYTHON) bench/bench_onnx_encoders.py $(ONNX_ENCODER_BENCH_ARGS)

ONNX_ENCODER_DIR ?= temp/onnx-encoder
.PHONY: fetch-onnx-encoder test-onnx-encoder-python test-onnx-encoder
fetch-onnx-encoder:
	$(HF_PYTHON) test/check_onnx_encoder.py --directory '$(ONNX_ENCODER_DIR)' --fetch

test-onnx-encoder-python: verify-source-mirrors build/libpolygrad.so
	DEV=CPU POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py \
		$(HF_PYTHON) test/check_onnx_encoder.py --directory '$(ONNX_ENCODER_DIR)'

test-onnx-encoder: test-onnx-encoder-python js/build/Release/polygrad_napi.node wasm-pkg
	$(NODE) js/test/test_onnx_encoder.js native '$(ONNX_ENCODER_DIR)'
	$(NODE) js/test/test_onnx_encoder.js wasm '$(ONNX_ENCODER_DIR)'
	POLY_ONNX_ENCODER_DIR='$(abspath $(ONNX_ENCODER_DIR))' POLY_BROWSER_DEVICES=auto,webgpu $(MAKE) test-js-browser

test-py: verify-source-mirrors check-extension-bindings build/libpolygrad.so build/extension/author.so build/extension-methods/author.so build/extension/native.node js/build/Release/polygrad_napi.node wasm-pkg
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=build/libpolygrad.so PYTHONPATH=py $(PYTHON) -m pytest py/tests/ -v

.PHONY: test-readme
test-readme: verify-source-mirrors build/libpolygrad.so build/extension/author.so build/extension/native.node js/build/Release/polygrad_napi.node wasm-pkg
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) -m pytest -q py/tests/test_api_parity.py py/tests/test_readme.py -k readme

# Supply an isolated interpreter with the published baseline installed. Run on
# an idle machine; this guard measures frontend overhead, not only C kernels.
PY_PERF_BASELINE ?=
PY_PERF_OUTPUT ?= temp/python-eager-performance.json
PY_PERF_BASELINE_SDIST ?=
.PHONY: bench-optimization
bench-optimization: build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) bench/bench_optimization.py $(OPT_BENCH_ARGS)

.PHONY: bench-py-eager test-release-py-performance
bench-py-eager: build/libpolygrad.so
	@test -n "$(PY_PERF_BASELINE)" || { echo 'Set PY_PERF_BASELINE to the baseline package interpreter'; exit 2; }
	$(PARITY_PY) bench/bench_python_eager.py --baseline-python "$(PY_PERF_BASELINE)" --output "$(PY_PERF_OUTPUT)"

OPTIMIZER_OUTPUT ?= temp/optimizer-scaling.json
OPTIMIZER_PARAMS ?= 16 96
.PHONY: bench-optimizer-scaling
bench-optimizer-scaling:
	$(PARITY_PY) bench/bench_optimizer_scaling.py --cc '$(RELEASE_CC)' --output "$(OPTIMIZER_OUTPUT)" \
		--params $(OPTIMIZER_PARAMS) $(if $(OPTIMIZER_BASELINE),--baseline "$(OPTIMIZER_BASELINE)")

test-release-py-performance: build/libpolygrad.so
	$(PARITY_PY) bench/bench_python_eager.py --prepare-baseline --output "$(PY_PERF_OUTPUT)" \
		$(if $(PY_PERF_BASELINE_SDIST),--baseline-sdist "$(PY_PERF_BASELINE_SDIST)")
	$(PARITY_PY) bench/bench_optimizer_scaling.py --cc '$(RELEASE_CC)' \
		--output "$(dir $(PY_PERF_OUTPUT))optimizer-scaling.json" --params 16 96 256

# Default-runtime assertions stay unchanged; explicit-owner lanes reuse the
# existing NN numerical and gradient bodies, not a second set of expectations.
RUNTIME_TEST_DEVICES ?= cpu interp
.PHONY: test-py-runtime
test-py-runtime: verify-source-mirrors build/libpolygrad.so
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=build/libpolygrad.so PYTHONPATH=py $(PARITY_PY) -m pytest -q py/tests/test_tensor.py py/tests/test_nn.py py/tests/test_model.py -k 'bound_runtime or runtime_temporaries_preserve_owner or foreign_runtime or typed_storage_view or zip_extract_runtime_storage'
	@for device in $(RUNTIME_TEST_DEVICES); do \
	  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 POLY_LIB=build/libpolygrad.so PYTHONPATH=py POLY_TEST_NN_RUNTIME=$$device $(PARITY_PY) -m pytest -q py/tests/test_nn.py -k 'TestLinear or TestLayerNorm or TestRMSNorm or TestGroupNorm or TestConv2d or TestBatchNorm or TestEmbedding or TestDropout or TestSGD or TestAdam or TestAssign' || exit $$?; \
	done

test-py-x86: verify-source-mirrors build/libpolygrad.so
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 DEV=X86 POLY_DEV=x86 POLY_LIB=build/libpolygrad.so PYTHONPATH=py $(PYTHON) -m pytest py/tests/test_tensor.py py/tests/test_nn.py py/tests/test_model.py py/tests/test_hf.py py/tests/test_hf_e2e.py -v

INTEGER_TEST_DEVICES ?= CPU INTERP X86
.PHONY: test-py-integer-safety
test-py-integer-safety: verify-source-mirrors build/libpolygrad.so
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 INTEGER_ERROR_TEST_DEVICES='$(INTEGER_TEST_DEVICES)' OVERFLOW_TEST_DEVICES='$(INTEGER_TEST_DEVICES)' \
		POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PARITY_PY) -m pytest -q py/tests/test_integer_errors.py py/tests/test_signed_overflow.py

test-js: test-js-wasm test-js-native test-js-package

.PHONY: test-js-lifecycle
test-js-lifecycle: verify-source-mirrors wasm-pkg js/build/Release/polygrad_napi.node
	$(NODE) js/test/test_lifecycle_node.js

test-js-wasm: verify-source-mirrors wasm-pkg
	$(NODE) js/test/test_initialization.js
	$(NODE) js/test/test_webgpu_policy.js
	$(NODE) js/test/test_wasm.js
	$(NODE) js/test/test_jit_boundaries.js
	$(NODE) js/test/test_wasm_env.js
	$(GC_STRESS) $(NODE) --expose-gc js/test/test_gc.js wasm
	$(NODE) js/test/test_workers.js wasm

test-js-native: verify-source-mirrors js/build/Release/polygrad_napi.node
	$(NODE) js/test/test_native.js
	$(NODE) --expose-gc js/test/test_gc.js native
	$(NODE) js/test/test_workers.js native

.PHONY: test-js-native-gc
test-js-native-gc: verify-source-mirrors js/build/Release/polygrad_napi.node
	$(GC_STRESS) $(NODE) --expose-gc js/test/test_gc.js native
	$(NODE) js/test/test_workers.js native

test-js-package: verify-source-mirrors wasm-pkg js/build/Release/polygrad_napi.node
	cd js && bash scripts/build-browser.sh && $(NODE) test/test_package_exports.js

.PHONY: test-js-init test-js-wasm-env test-browser-env
test-js-init: wasm-pkg
	$(NODE) js/test/test_initialization.js

test-js-wasm-env: wasm-pkg
	$(NODE) js/test/test_wasm_env.js

test-browser-env: wasm-pkg
	cd js && bash scripts/build-browser.sh
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/test_wasm_env.js --browser

MODEL_INTERCHANGE_ARGS ?=
test-model-interchange: verify-source-mirrors build/libpolygrad.so js/build/Release/polygrad_napi.node wasm-pkg
	PYTHONPATH=py POLY_LIB=$(abspath build/libpolygrad.so) \
		$(PYTHON) test/test_model_interchange.py --cores native,wasm $(MODEL_INTERCHANGE_ARGS)

js/build/Release/polygrad_napi.node: build/libpolygrad.a js/binding.gyp js/napi_api.c js/napi_generated.h js/napi_generated_exports.h js/napi_special_exports.h js/napi_diagnostic.h
	cd js && npm run build:native

test-js-native-cpu: verify-source-mirrors js/build/Release/polygrad_napi.node
	POLY_DEV=cpu $(NODE) js/test/test_native.js

test-js-native-x86: verify-source-mirrors js/build/Release/polygrad_napi.node
	POLY_DEV=x86 $(NODE) js/test/test_native.js

test-js-native-interp: verify-source-mirrors js/build/Release/polygrad_napi.node
	POLY_DEV=interp $(NODE) js/test/test_native.js

ifeq ($(HAS_CUDA), 1)
test-js-native-cuda: verify-source-mirrors js/build/Release/polygrad_napi.node
	POLY_DEV=cuda $(NODE) js/test/test_native.js
	$(NODE) js/test/test_workers.js native cuda
else
test-js-native-cuda:
	@echo 'CUDA backend not built; cannot run requested native tests' >&2; exit 1
endif

ifeq ($(HAS_HIP), 1)
test-js-native-hip: verify-source-mirrors js/build/Release/polygrad_napi.node
	POLY_DEV=hip $(NODE) js/test/test_native.js
else
test-js-native-hip:
	@echo 'HIP backend not built; cannot run requested native tests' >&2; exit 1
endif

# Browser/Playwright coverage should be invoked through Make so the wasm
# package and browser bundle are rebuilt in the right order.
test-browser: test-js-browser
	$(MAKE) test-wasm-performance-structure

.PHONY: test-browser-runner
test-browser-runner:
	$(NODE) js/test/test_browser_runner.js
	$(NODE) js/test/test_wasm_addresses.js

# Chromium profile/socket paths must stay short in deeply nested worktrees.
BROWSER_TMPDIR ?= /tmp
# Regenerate this small fixture for each check, including changes to nested
# Python modules or the selected interpreter/environment.
.PHONY: build/readme/linear.pgb
build/readme/linear.pgb: README.md test/export_readme_model.py build/libpolygrad.so
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py $(PYTHON) test/export_readme_model.py $(abspath build/readme)

.PHONY: test-readme-browser
test-readme-browser: build/readme/linear.pgb wasm-pkg
	cd js && bash scripts/build-browser.sh
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/browser/run.js --readme

test-js-browser: test-browser-runner verify-source-mirrors wasm-pkg build/readme/linear.pgb build/extension/author.wasm build/extension-methods/author.wasm
	cd js && bash scripts/build-browser.sh && TMPDIR=$(BROWSER_TMPDIR) $(NODE) test/browser/run.js
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/browser/run.js --readme
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/test_jit_boundaries.js --browser
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/test_webgpu_policy.js --browser

.PHONY: test-webgpu-policy
test-webgpu-policy: wasm-pkg
	$(NODE) js/test/test_wasm_addresses.js
	cd js && bash scripts/build-browser.sh
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/test_webgpu_policy.js --browser

test-browser-matrix: test-js-browser-matrix

test-js-browser-matrix: verify-source-mirrors wasm-pkg
	cd js && bash scripts/build-browser.sh && \
		POLY_BROWSER_BROWSERS="$(BROWSER_MATRIX)" \
		POLY_BROWSER_DEVICES="$(BROWSER_MATRIX_DEVICES)" \
		POLY_BROWSER_SKIP_UNAVAILABLE=1 \
		TMPDIR=$(BROWSER_TMPDIR) $(NODE) test/browser/run.js

test-browser-qwen3: verify-source-mirrors wasm-pkg require-qwen3-gguf
	cd js && bash scripts/build-browser.sh
	TMPDIR=$(BROWSER_TMPDIR) POLY_QWEN3_GGUF="$(abspath $(QWEN3_GGUF))" $(NODE) js/test/browser/qwen_webgpu.js

test-js-legacy: build/libpolygrad.so
	$(NODE) js_legacy/test/test_tensor.js

test-wasm-legacy: build/polygrad.js build/polygrad.wasm
	$(NODE) js_legacy/polygrad/test/test_smoke.js

test-native-legacy: build/libpolygrad.so
	$(NODE) js_legacy/polygrad-node/test/test_native_smoke.js

test-browser-legacy: wasm-pkg
	$(NODE) js_legacy/polygrad/test/browser/test_browser.js

# Full cross-backend test suite:
#   C:      cpu (default), x86, interp, cuda*, hip*
#   JS:     wasm core + wasm backend
#           native core + cpu/x86/interp/cuda*/hip* backends
#   Python: py/tests/
#   * only when hardware is available
TEST_ALL_DEPS = test test-x86 test-interp test-runtime-wasm test-js-wasm test-js-package test-js-native-cpu test-js-native-x86 test-js-native-interp test-py test-model-interchange test-extension
ifeq ($(HAS_CUDA), 1)
  TEST_ALL_DEPS += test-cuda test-js-native-cuda
endif
ifeq ($(HAS_HIP), 1)
  TEST_ALL_DEPS += test-hip test-js-native-hip
endif
test-all: $(TEST_ALL_DEPS)
	@echo ""
	@echo "=== test-all: all backends passed ==="

# Full candidate acceptance, not publication. The runner forces CUDA on/HIP
# off, serializes children even under make -j, and retains all failing gates.
# Explicit forwarding preserves tool/fixture choices without inheriting -i/-n
# or jobserver flags. Keep this a normal recipe so make -n never starts tests.
RELEASE_DIR ?=
# Indirection is intentional: a literal $(MAKE) in the recipe causes GNU Make
# to execute it under -n, even though this recipe invokes Python, not Make.
RELEASE_MAKE := $(MAKE)
# Do not export Make's built-in cc as a runtime compiler override. Explicit
# user choices remain authoritative and are checked before the matrix starts.
RELEASE_CC = $(if $(filter default,$(origin CC)),clang,$(CC))
RELEASE_PYTHON = $(if $(filter file default undefined,$(origin PYTHON)),$(PARITY_PY),$(PYTHON))
RELEASE_MAKE_VARS = AR EMCC EMSDK_PYTHON WASM_DIS NODE NPM PARITY_PY PYTHON_MIN HF_PYTHON SPECIAL_PYTHON CFLAGS_DEBUG LDFLAGS_DEBUG CLANG_FORMAT ANALYZER_CC \
                   QWEN3_GGUF LLAMA_CHECKPOINT ONNX_ENCODER_DIR BENCH_BASELINE MIGRATION_EVIDENCE PY_PERF_BASELINE_SDIST BROWSER_TMPDIR
.PHONY: test-release test-release-list test-release-runner test-release-preflight
test-release:
	@$(PARITY_PY) scripts/test_release.py --make '$(RELEASE_MAKE)' --output '$(RELEASE_DIR)' \
		--make-var 'CC=$(RELEASE_CC)' --make-var 'PYTHON=$(RELEASE_PYTHON)' \
		$(foreach var,$(RELEASE_MAKE_VARS),--make-var '$(var)=$($(var))')

test-release-preflight: verify-source-mirrors
	@$(PARITY_PY) scripts/test_release.py --preflight \
		--make-var 'CC=$(RELEASE_CC)' --make-var 'PYTHON=$(RELEASE_PYTHON)' --make-var 'PARITY_PY=$(PARITY_PY)' \
		--make-var 'PYTHON_MIN=$(PYTHON_MIN)' \
		--make-var 'HF_PYTHON=$(HF_PYTHON)' --make-var 'LLAMA_CHECKPOINT=$(LLAMA_CHECKPOINT)' \
		--make-var 'SPECIAL_PYTHON=$(SPECIAL_PYTHON)' --make-var 'EMCC=$(EMCC)' --make-var 'NODE=$(NODE)' \
		--make-var 'ONNX_ENCODER_DIR=$(ONNX_ENCODER_DIR)' \
		--make-var 'CLANG_FORMAT=$(CLANG_FORMAT)' --make-var 'ANALYZER_CC=$(ANALYZER_CC)'
	TMPDIR=$(BROWSER_TMPDIR) $(NODE) js/test/browser/run.js --preflight

test-release-list:
	@$(PARITY_PY) scripts/test_release.py --list

test-release-runner:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PARITY_PY) -m pytest -q py/tests/test_release_runner.py

wasm: build/polygrad.js build/polygrad.wasm

build/polygrad.js build/polygrad.wasm: $(WASM_SRC) Makefile $(WASM_EXPORT_INPUTS)
	@mkdir -p build
		EMSDK_PYTHON=$(EMSDK_PYTHON) $(EMCC) $(EMCC_CFLAGS_COMMON) \
		-s WASM=1 -s MODULARIZE=1 -s EXPORT_NAME=PolygradModule \
		$(WASM_ASYNCIFY_FLAGS) \
		-s EXPORTED_FUNCTIONS='[$(WASM_EXPORTS)]' \
		-s "EXPORTED_RUNTIME_METHODS=['ccall','cwrap','getValue','setValue','HEAPU8','HEAP32','HEAPF32','HEAPF64','UTF8ToString','addFunction']" \
		-s ALLOW_TABLE_GROWTH=1 \
		-s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB \
		-s WASM_BIGINT \
		-o build/polygrad.js $(WASM_SRC)

wasm-pkg: build/core.async.js build/core.sync.js
	@mkdir -p js/wasm
	cp build/core.async.js js/wasm/core.async.js
	cp build/core.sync.js js/wasm/core.sync.js

build/core.async.js: $(WASM_SRC) Makefile $(WASM_EXPORT_INPUTS) js/scripts/wasm-env-pre.js
	@mkdir -p build
		EMSDK_PYTHON=$(EMSDK_PYTHON) $(EMCC) $(EMCC_CFLAGS_COMMON) \
		-s WASM=1 -s MODULARIZE=1 -s EXPORT_NAME=createPolygrad \
		--pre-js js/scripts/wasm-env-pre.js \
		$(WASM_ASYNCIFY_FLAGS) \
		-s EXPORTED_FUNCTIONS='[$(WASM_EXPORTS)]' \
		-s "EXPORTED_RUNTIME_METHODS=['ccall','cwrap','getValue','setValue','HEAPU8','HEAP32','HEAPF32','HEAPF64','UTF8ToString','addFunction']" \
		-s ALLOW_TABLE_GROWTH=1 \
		-s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB \
		-s WASM_BIGINT \
		-s SINGLE_FILE=1 \
		-s SINGLE_FILE_BINARY_ENCODE=0 \
		-s ENVIRONMENT='web,node' \
		-o build/core.async.js $(WASM_SRC)

build/core.sync.js: $(WASM_SRC) Makefile $(WASM_EXPORT_INPUTS) js/scripts/wasm-sync-post.js js/scripts/wasm-env-pre.js
	@mkdir -p build
		EMSDK_PYTHON=$(EMSDK_PYTHON) $(EMCC) $(EMCC_CFLAGS_COMMON) \
		-s WASM=1 \
		-s WASM_ASYNC_COMPILATION=0 \
		--pre-js js/scripts/wasm-env-pre.js \
		$(WASM_ASYNCIFY_FLAGS) \
		-s EXPORTED_FUNCTIONS='[$(WASM_EXPORTS)]' \
		-s "EXPORTED_RUNTIME_METHODS=['ccall','cwrap','getValue','setValue','HEAPU8','HEAP32','HEAPF32','HEAPF64','UTF8ToString','addFunction']" \
		-s ALLOW_TABLE_GROWTH=1 \
		-s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB \
		-s WASM_BIGINT \
		-s SINGLE_FILE=1 \
		-s SINGLE_FILE_BINARY_ENCODE=0 \
		-s ENVIRONMENT='web,node' \
		--post-js js/scripts/wasm-sync-post.js \
		-o build/core.sync.js $(WASM_SRC)

VENDOR_SRC = vendor/dht/dht.c vendor/stun/STUNExternalIP.c
P2P_SRC = src/p2p.c

bench-train-py:
	POLY_LIB=$(abspath build/libpolygrad.so) PYTHONPATH=py python bench/train_mlp_python.py

# ── Package builds / publishing ─────────────────────────────────────

build-py: build-py-sdist

build-py-sdist: extension-bindings
	cd py && rm -rf csrc dist build *.egg-info && \
		$(PYTHON) scripts/sync-csrc.py && \
		$(PYTHON) -m build --sdist

build-py-wheel: extension-bindings
	cd py && rm -rf csrc dist build *.egg-info && \
		$(PYTHON) scripts/sync-csrc.py && \
		$(PYTHON) -m build --wheel

# Host-only portable wheels, built from the staged sdist rather than the checkout.
APPTAINER ?= apptainer
MANYLINUX_IMAGE ?= docker://quay.io/pypa/manylinux_2_28_x86_64@sha256:531d7aa844bbb0c131d4ab011d3db741c4abc8d498cd5ccc86121046f62303b4
MANYLINUX_WORK_DIR ?= $(abspath build/manylinux)
MANYLINUX_RELEASE_DIR ?=

.PHONY: build-py-manylinux build-js-prebuild
NODE_GYP ?= node-gyp
build-js-prebuild: extension-bindings
	$(MAKE) sync-source-mirrors
	APPTAINER="$(APPTAINER)" MANYLINUX_IMAGE="$(MANYLINUX_IMAGE)" \
	  MANYLINUX_WORK_DIR="$(MANYLINUX_WORK_DIR)" NODE="$(NODE)" NODE_INCLUDE="$(NODE_INCLUDE)" \
	  NODE_GYP="$(NODE_GYP)" bash scripts/build_js_prebuild.sh

build-py-manylinux:
	APPTAINER="$(APPTAINER)" MANYLINUX_IMAGE="$(MANYLINUX_IMAGE)" \
	  MANYLINUX_WORK_DIR="$(MANYLINUX_WORK_DIR)" \
	  bash scripts/build_manylinux.sh "$(MANYLINUX_RELEASE_DIR)"

build-python: build-py

test-py-sdist-install: build-py-sdist
	$(PYTHON) test/test_package_install.py python

.PHONY: test-py-wheel-install
test-py-wheel-install: build-py-wheel
	$(PYTHON) test/test_package_install.py python-wheel

.PHONY: test-py-min-install
# Build tooling stays on PYTHON; only the isolated consumer runs on the floor.
test-py-min-install: build-py-sdist
	$(PYTHON_MIN) test/test_package_install.py python --require-python 3.9

test-js-package-install: build/readme/linear.pgb
	BROWSER_TMPDIR=$(BROWSER_TMPDIR) $(PYTHON) test/test_package_install.py node --browser --npm $(NPM) --node $(NODE)

# Native JIT compilation uses shared temporary names. Keep these lanes serial
# even when the parent make was invoked with -j.
test-release-packages:
	$(MAKE) test-py-sdist-install
	$(MAKE) test-py-min-install
	$(MAKE) test-js-package-install

PUBLISH_VERSION = $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' py/pyproject.toml)
PUBLISH_DIR ?= build/release/$(PUBLISH_VERSION)

# Publish the tested artifacts; never rebuild them as a side effect of upload.
publish-py:
	cd "$(PUBLISH_DIR)" && sha256sum -c SHA256SUMS
	cd "$(PUBLISH_DIR)/wheels" && sha256sum -c SHA256SUMS
	$(TWINE) check "$(PUBLISH_DIR)/polygrad-$(PUBLISH_VERSION).tar.gz" "$(PUBLISH_DIR)"/wheels/*.whl
	$(TWINE) upload "$(PUBLISH_DIR)/polygrad-$(PUBLISH_VERSION).tar.gz" "$(PUBLISH_DIR)"/wheels/*.whl

publish-python: publish-py

build-js:
	cd js && $(NODE) scripts/prepack.js

publish-js: build-js
	cd js && $(NPM) publish

# ── P2P distributed training ───────────────────────────────────────

test-p2p: build/test_p2p
	./build/test_p2p

build/test_p2p: $(SRC) $(P2P_SRC) $(VENDOR_SRC) test/test_p2p.c
	@mkdir -p build
	$(CC) $(CFLAGS_DEBUG) -Ivendor/dht -Ivendor/stun -o $@ $(filter %.c,$^) $(LDFLAGS_DEBUG)

test-p2p-browser:
	$(NODE) browser/test/test_p2p.js

# ── Coverage ──────────────────────────────────────────────────────

GCOV ?= gcov
COVERAGE_FILTER ?= --fast
COVERAGE_OBJS = $(patsubst %.c,build/obj/coverage/%.o,$(SRC) $(CODEC_SRC) $(TEST_SRC))

coverage: build/polygrad_test_cov
	./build/polygrad_test_cov $(COVERAGE_FILTER)
	@set -e; for f in $(SRC) $(CODEC_SRC); do \
		$(GCOV) -n -b -c -o "build/obj/coverage/$${f%.c}.gcno" "$$f"; \
	done

# Preserve source directories: src/ops.c and src/uop/ops.c must not share
# profile counters. Use the same feature/include flags as the native tests.
build/obj/coverage/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_COMMON) -DPOLY_TESTING -g -O0 --coverage -MMD -MP -c $< -o $@

build/polygrad_test_cov: $(COVERAGE_OBJS) | temp
	@mkdir -p build
	$(CC) --coverage -o $@ $(filter %.o,$^) -lm -ldl

-include $(COVERAGE_OBJS:.o=.d)

clean:
	rm -rf build/ *.o

# ── Safety tooling ──────────────────────────────────────────────────

# Clang Static Analyzer (requires clang)
ANALYZER_REVIEW_DIR ?=
# Match the source set and flags used by check_analyzer.py without
# enabling GPU runtime tests on a CPU-only host.
.PHONY: test-analyze-reviewed analyze-reviewed-config test-analyzer-review
test-analyze-reviewed:
	@$(MAKE) --no-print-directory HAS_CUDA=1 HAS_HIP=0 analyze-reviewed-config

analyze-reviewed-config:
	@$(PARITY_PY) scripts/check_analyzer.py --make '$(RELEASE_MAKE)' \
		--clang '$(ANALYZER_CC)' \
		--output '$(ANALYZER_REVIEW_DIR)' --sources '$(ANALYZE_SRC)' \
		--flags '$(filter-out -pipe,$(CFLAGS_COMMON)) $(ANALYZE_FLAGS)'

test-analyzer-review:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PARITY_PY) -m pytest -q py/tests/test_analyzer_review.py

analyze:
	@mkdir -p build
	@rm -f build/analyze.log; status=0; \
	  for src in $(ANALYZE_SRC); do \
	    echo "==> $$src" >> build/analyze.log; \
	    $(ANALYZER_CC) --analyze $(filter-out -pipe,$(CFLAGS_COMMON)) $(ANALYZE_FLAGS) "$$src" \
	      >> build/analyze.log 2>&1; rc=$$?; \
	    echo "analyzer-exit: $$src $$rc" >> build/analyze.log; \
	    test $$rc -eq 0 || status=1; \
	  done; \
	  cat build/analyze.log; \
	  if grep -Eq '(^|: )(warning|error):' build/analyze.log; then status=1; fi; \
	  rm -f *.plist; \
	  exit $$status
	@echo "Analysis complete. See build/analyze.log"

# Cppcheck (install: apt install cppcheck)
cppcheck:
	cppcheck --enable=warning,performance,portability --std=c11 \
		--suppress=missingIncludeSystem --error-exitcode=1 $(SRC)

# clang-format (install: apt install clang-format)
format:
	$(CLANG_FORMAT) -i $(FORMAT_SRC)

format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(FORMAT_SRC)

# MemorySanitizer (requires clang, incompatible with ASan)
test-msan: build/polygrad_test_msan
	./build/polygrad_test_msan

build/polygrad_test_msan: $(SRC) $(CODEC_SRC) $(TEST_SRC) | temp
	@mkdir -p build
	clang -std=c11 -g -O1 -fsanitize=memory -fno-omit-frame-pointer \
		-o $@ $(filter %.c,$^) -lm -ldl -fsanitize=memory

# ThreadSanitizer focused smoke. The current threading contract permits
# independent contexts on separate threads; one PolyCtx remains thread-confined.
test-tsan: build/polygrad_test_tsan
	TSAN_OPTIONS=$(TSAN_OPTIONS) $(TSAN_RUNNER) ./build/polygrad_test_tsan threading

build/polygrad_test_tsan: $(SRC) $(CODEC_SRC) $(TEST_SRC) | temp
	@mkdir -p build
	$(TSAN_CC) $(CFLAGS_COMMON) -DPOLY_TESTING -g -O1 -fsanitize=thread -fno-omit-frame-pointer \
		-o $@ $(filter %.c,$^) -lm -ldl -pthread -fsanitize=thread

# ── Full verification ──────────────────────────────────────────────────

verify: test test-harness-skip-accounting test-parity format-check test-analyze-reviewed fuzz-smoke test-extension
	@echo "All verification checks passed."

# COMGR error paths run without a driver installation or device.
.PHONY: test-hip-runtime
test-hip-runtime: build/test_hip_runtime
	$(SAN_RUN) ./build/test_hip_runtime

build/test_hip_runtime: test/test_hip_runtime.c src/runtime_hip.c src/diagnostic.c $(PROJECT_HEADERS) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS_DEBUG) -DPOLY_HAS_HIP=1 -o $@ test/test_hip_runtime.c src/diagnostic.c $(LDFLAGS_DEBUG)
