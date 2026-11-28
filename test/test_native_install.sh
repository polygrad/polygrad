#!/bin/sh
# Exercise the installed C SDK from a clean source copy without language runtimes.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/polygrad-native.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' HUP INT TERM
cc=${CC:-cc}
cxx=${CXX:-c++}
cc=$(command -v "$cc")
cxx=$(command -v "$cxx")
make=$(command -v make)
ar=$(command -v "${AR:-ar}")
mkdir -p "$work/source/scripts" "$work/source/py" "$work/source/js/src" \
  "$work/source/test" "$work/source/bench" "$work/source/cli" "$work/source/examples/c" "$work/tools" "$work/client"
cp -R "$root/src" "$root/vendor" "$work/source/"
cp "$root/cli/"* "$work/source/cli/"
cp "$root/examples/c/"* "$work/source/examples/c/"
cp "$root/Makefile" "$work/source/"
cp "$root/py/pyproject.toml" "$work/source/py/"
for file in native-sdk.mk polygrad.pc.in; do
  if test -f "$root/scripts/$file"; then cp "$root/scripts/$file" "$work/source/scripts/"; fi
done
# Keep ordinary native build tools, but no Python, Node or Emscripten on PATH.
for tool in ar as basename cat cc clang dirname find gcc grep install ln ls mkdir mv \
  pwd rm sed sh sort tail uname; do
  path=$(command -v "$tool" || :)
  if test -n "$path"; then ln -s "$path" "$work/tools/$tool"; fi
done
for tool in ld ld.bfd ld.gold; do
  path=$(command -v "$tool" || :)
  if test -n "$path"; then ln -s "$path" "$work/tools/$tool"; fi
done
(
  cd "$work/source"
  PATH="$work/tools" "$make" -j2 CC="$cc" AR="$ar"
  test -s build/libpolygrad.a
  test -s build/libpolygrad.so
  PATH="$work/tools" "$make" install CC="$cc" AR="$ar" PREFIX=/opt/polygrad \
    DESTDIR="$work/stage" libdir=/opt/polygrad/lib64
  PATH="$work/tools" "$make" install-cli CC="$cc" AR="$ar" PREFIX=/opt/polygrad DESTDIR="$work/stage"
)
prefix="$work/stage/opt/polygrad"
export PKG_CONFIG_LIBDIR="$prefix/lib64/pkgconfig"
export PKG_CONFIG_SYSROOT_DIR="$work/stage"
export PKG_CONFIG_PATH=
test "$(pkg-config --modversion polygrad)" = "$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/py/pyproject.toml")"
cflags=$(pkg-config --cflags polygrad)
libs=$(pkg-config --libs polygrad)
static_libs=$(pkg-config --libs --static polygrad | sed 's/-lpolygrad/-Wl,-Bstatic -lpolygrad -Wl,-Bdynamic/')
cp "$root/examples/c/create_model.c" "$work/client/"
cp "$root/examples/c/run_model.c" "$work/client/"
cd "$work/client"
headers=0
for header in $(find "$prefix/include/polygrad" -name '*.h'); do
  name=${header#"$prefix/include/polygrad/"}
  printf '#include <%s>\n' "$name" > header.c
  # pkg-config output intentionally supplies separate compiler arguments.
  "$cc" -std=c11 -Werror -fsyntax-only $cflags header.c
  "$cxx" -std=c++17 -Werror -fsyntax-only -x c++ $cflags header.c
  headers=$((headers + 1))
done
echo "$headers installed headers passed C11 and C++17 checks"
"$cc" -std=c11 -Wall -Wextra -Werror $cflags create_model.c $libs -o fixture
# Select only Polygrad statically, retaining dynamic system-library dependencies.
"$cc" -std=c11 -Wall -Wextra -Werror $cflags run_model.c $static_libs -o run-static
"$cc" -std=c11 -Wall -Wextra -Werror $cflags run_model.c $libs -o run-shared
cat > client.cpp <<'CPP'
#include <core.h>
int main() {
  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return 1;
  poly_ctx_destroy(ctx);
  return poly_abi_version() != POLYGRAD_ABI_VERSION;
}
CPP
"$cxx" -std=c++17 -Werror $cflags client.cpp $libs -o cpp-client
LD_LIBRARY_PATH="$prefix/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./cpp-client
abi=$(sed -n 's/^#define POLYGRAD_ABI_VERSION //p' "$root/src/core.h")
readelf -d run-shared | grep -F "Shared library: [libpolygrad.so.$abi]"
if readelf -d run-static | grep -q 'Shared library: \[libpolygrad'; then
  echo 'static client unexpectedly depends on libpolygrad.so' >&2
  exit 1
fi
LD_LIBRARY_PATH="$prefix/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./fixture model.pgb inputs.safetensors
mkdir empty-path
PATH="$PWD/empty-path" "$prefix/bin/polygrad" inspect model.pgb --json > inspect.json
grep -q '"result"' inspect.json
PATH="$PWD/empty-path" "$prefix/bin/polygrad" --version
PATH="$PWD/empty-path" "$prefix/bin/polygrad" run model.pgb --device INTERP \
  --inputs inputs.safetensors --outputs outputs.safetensors
test -s outputs.safetensors
cat > config.json <<'JSON'
{"format":"poly.modeldef@1","type":"sequential","input":{"name":"x","shape":[2],"dtype":"float32"},"layers":[{"name":"copy","type":"identity"}],"output":"result"}
JSON
PATH="$PWD/empty-path" "$prefix/bin/polygrad" build config.json --device INTERP --output built.pgb
PATH="$PWD/empty-path" "$prefix/bin/polygrad" run built.pgb --device INTERP \
  --inputs inputs.safetensors --outputs built.safetensors
test -s built.safetensors
for device in INTERP $(test "$(uname -m)" != x86_64 || printf 'X86'); do
  PATH="$PWD/empty-path" ./run-static model.pgb "$device" > static.out
  PATH="$PWD/empty-path" LD_LIBRARY_PATH="$prefix/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./run-shared model.pgb "$device" > shared.out
  grep -qx 'result: 2 4' static.out
  cmp static.out shared.out
done
if ./run-static absent.pgb INTERP || ./run-static model.pgb bad-device; then
  echo 'invalid model or device accepted' >&2
  exit 1
fi
printf 'broken' > broken.pgb
if ./run-static broken.pgb INTERP; then exit 1; fi
# Uninstall must preserve files belonging to other applications.
touch "$prefix/include/polygrad/foreign.h" "$prefix/lib64/foreign.a"
cd "$work/source"
PATH="$work/tools" "$make" uninstall PREFIX=/opt/polygrad DESTDIR="$work/stage" libdir=/opt/polygrad/lib64
PATH="$work/tools" "$make" uninstall-cli PREFIX=/opt/polygrad DESTDIR="$work/stage"
test ! -e "$prefix/bin/polygrad"
test -f "$prefix/include/polygrad/foreign.h"
test -f "$prefix/lib64/foreign.a"
test ! -e "$prefix/include/polygrad/model.h"
test ! -e "$prefix/lib64/libpolygrad.so"
test ! -e "$prefix/lib64/libpolygrad.so.$abi"
test ! -e "$prefix/lib64/libpolygrad.a"
test ! -e "$prefix/lib64/pkgconfig/polygrad.pc"
echo 'Native-only build, installed C/C++ headers, static/shared execution and uninstall passed'
