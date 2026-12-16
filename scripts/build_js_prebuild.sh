#!/usr/bin/env bash
# Build the same binding.gyp target as a source install, on the glibc floor.
set -euo pipefail
export LC_ALL=C
addon=polygrad_napi.node

if [[ ${1:-} == --inside ]]; then
  cd /work/package
  export PATH=/work/bin:/opt/python/cp312-cp312/bin:/opt/rh/gcc-toolset-14/root/usr/bin:$PATH
  # node-gyp defaults to g++ for the final link even for an all-C addon.
  export CC=gcc LINK=gcc CFLAGS='-march=x86-64 -mtune=generic'
  [[ $(getconf GNU_LIBC_VERSION) == 'glibc 2.28' && $(uname -m) == x86_64 ]]
  node /work/node-gyp/bin/node-gyp.js rebuild --nodedir=/work --jobs=4
  strip --strip-unneeded -o "/work/$addon" "build/Release/$addon"
  readelf -d "/work/$addon" > /work/dynamic.log
  grep NEEDED /work/dynamic.log
  grep -q NODELETE /work/dynamic.log
  if grep NEEDED /work/dynamic.log | grep -Eq 'lib(cuda|nvrtc|amdhip|amd_comgr|stdc\+\+)'; then
    echo 'Unexpected runtime dependency in Node addon' >&2
    exit 1
  fi
  node -e "require('./src/core/native').checkNativeBinding(require('/work/$addon'))"
  exit 0
fi

# The release checkout can differ from the build host. Check the complete
# native input set again after npm prepack has regenerated the bindings.
inputs() {
  (find csrc -type f; printf '%s\n' binding.gyp napi*.c napi*.h) | sort | xargs sha256sum
}

if [[ ${1:-} == --stage ]]; then
  dir=$(realpath -e "$POLYGRAD_PREBUILD_DIR")
  (cd "$dir" && sha256sum -c SHA256SUMS)
  inputs | diff -u "$dir/inputs.sha256" -
  mkdir -p "$(dirname "$2")"
  cp "$dir/$addon" "$2"
  exit 0
fi

mkdir -p "$MANYLINUX_WORK_DIR"
base=$(realpath "$MANYLINUX_WORK_DIR")
run=$(mktemp -d "$base/node.XXXXXXXX")
echo "Node build evidence: $run"
image=$MANYLINUX_IMAGE
if [[ -f $base/manylinux.sif && -f $base/manylinux.sif.ref && $(<"$base/manylinux.sif.ref") == "$image" ]]; then
  image=$base/manylinux.sif
fi
mkdir "$run"/{bin,include,session,package}
cp "$(command -v "$NODE")" "$run/bin/node"
cp -rL "$NODE_INCLUDE" "$run/include/node"
gyp=$(realpath "$(command -v "$NODE_GYP")")
[[ $gyp == */bin/node-gyp.js ]] || { echo "Expected a standalone node-gyp installation, got $gyp" >&2; exit 1; }
cp -r "${gyp%/bin/node-gyp.js}" "$run/node-gyp"
cp scripts/build_js_prebuild.sh "$run/build.sh"
cp -r js/{binding.gyp,napi*.c,napi*.h,csrc,src} "$run/package/"
(cd "$run/package" && inputs) > "$run/inputs.sha256"
"$APPTAINER" exec --cleanenv --containall --workdir "$run/session" \
  --bind "$run:/work" --pwd /work "$image" bash /work/build.sh --inside 2>&1 | tee "$run/build.log"
(cd "$run" && sha256sum "$addon" inputs.sha256 > SHA256SUMS)
echo "POLYGRAD_PREBUILD_DIR=$run"
