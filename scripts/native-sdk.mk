# Linux native SDK. Version metadata is read as text, without a Python runtime.
PREFIX ?= /usr/local
DESTDIR ?=
includedir ?= $(PREFIX)/include
libdir ?= $(PREFIX)/lib
NATIVE_ABI := $(shell sed -n 's/^\#define POLYGRAD_ABI_VERSION //p' src/core.h)
NATIVE_VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' py/pyproject.toml)
NATIVE_HEADERS = bundle.h core.h device.h engine/jit.h engine/realize.h engine/schedule.h \
  frontend.h ir.h loaders/decoded.h loaders/gguf_decode.h loaders/gguf_loader.h \
  loaders/hf_decode.h loaders/import_error.h loaders/onnx_loader.h mixin/composite.h \
  mixin/creation.h mixin/elementwise.h mixin/gradient.h mixin/movement.h model.h \
  models/gpt2.h models/hf_loader.h models/layers.h models/mlp.h models/models.h \
  models/qwen3.h models/transformer.h nn/nn.h nn/optim.h placer.h polygrad.h \
  safetensors.h schedule/schedule.h tensor.h tokenizer.h uop/ops.h

.PHONY: install uninstall native-pkgconfig test-native-install
# Regenerate for this invocation's prefix/libdir, even after a previous install.
native-pkgconfig:
	@mkdir -p build
	sed -e 's|@PREFIX@|$(PREFIX)|g' -e 's|@LIBDIR@|$(libdir)|g' \
	  -e 's|@INCLUDEDIR@|$(includedir)|g' -e 's|@VERSION@|$(NATIVE_VERSION)|g' \
	  scripts/polygrad.pc.in > build/polygrad.pc

install: all native-pkgconfig
	install -d "$(DESTDIR)$(libdir)/pkgconfig" "$(DESTDIR)$(includedir)/polygrad"
	install -m 644 build/libpolygrad.a build/libpolygrad.so.$(NATIVE_ABI) "$(DESTDIR)$(libdir)/"
	ln -sf libpolygrad.so.$(NATIVE_ABI) "$(DESTDIR)$(libdir)/libpolygrad.so"
	install -m 644 build/polygrad.pc "$(DESTDIR)$(libdir)/pkgconfig/"
	@set -e; for header in $(NATIVE_HEADERS); do \
	  install -D -m 644 "src/$$header" "$(DESTDIR)$(includedir)/polygrad/$$header"; \
	done

uninstall:
	rm -f "$(DESTDIR)$(libdir)/libpolygrad.a" "$(DESTDIR)$(libdir)/libpolygrad.so" \
	  "$(DESTDIR)$(libdir)/libpolygrad.so.$(NATIVE_ABI)" "$(DESTDIR)$(libdir)/pkgconfig/polygrad.pc"
	@set -e; for header in $(NATIVE_HEADERS); do \
	  rm -f "$(DESTDIR)$(includedir)/polygrad/$$header"; \
	done

test-native-install:
	CC="$(CC)" CXX="$(CXX)" AR="$(AR)" sh test/test_native_install.sh
