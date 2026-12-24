#!/usr/bin/env bash
# Build Mesa 85fda3b36405 compiler-only static archives + NativeMetal air-to-nir
# (patched for Adreno 640 / 0x06040001) for BOTH macOS host and arm64-apple-ios16.0.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${ROOT}/out/mesa-build"
export PATH="${WORK}/venv/bin:/opt/homebrew/opt/bison/bin:${PATH}"
MESA_SRC="${WORK}/mesa-src"
NM_AIR="${WORK}/nativemetal/cpp/air-to-nir"
MESON="${WORK}/venv/bin/meson"
OUT_IOS="${ROOT}/out/cepheus/metal/compiler-ios"
TARGET_MODE="${1:-all}" # host | ios | all

test -d "$MESA_SRC/src/freedreno/ir3" || { echo "Missing $MESA_SRC" >&2; exit 1; }
test -d "$NM_AIR/src" || { echo "Missing $NM_AIR" >&2; exit 1; }
test -x "$MESON" || { echo "Missing $MESON" >&2; exit 1; }

MESA_TARGETS=(
  src/freedreno/ir3/libfreedreno_ir3.a
  src/freedreno/isa/libir3encode.a
  src/freedreno/isa/libir3decode.a
  src/freedreno/common/libfreedreno_common.a
  src/compiler/nir/libnir.a
  src/compiler/isaspec/libisaspec.a
  src/compiler/libcompiler.a
  src/util/libmesa_util.a
  src/c11/impl/libmesa_util_c11.a
  src/util/libmesa_util_simd.a
  src/util/blake3/libblake3.a
)

MESA_OPTS=(
  -Dbuildtype=release
  -Dplatforms=
  -Dgallium-drivers=softpipe
  -Dvulkan-drivers=
  -Dfreedreno-kmds=
  -Dglx=disabled
  -Degl=disabled
  -Dgles1=disabled
  -Dgles2=disabled
  -Dopengl=true
  -Dllvm=disabled
  -Dzstd=disabled
  -Dlibunwind=disabled
  -Dxmlconfig=disabled
  -Dshader-cache=disabled
  -Dtools=freedreno
)

AIR_SRCS=(
  mtlb_parser.cpp
  bitcode_reader.cpp
  air_metadata.cpp
  air_to_nir.cpp
  ir3_pipeline.cpp
  air_to_nir_cabi.cpp
  air_cache.cpp
)

build_host() {
  echo "=== [HOST] Configuring & building Mesa compiler archives ==="
  local BLD="${WORK}/build-host"
  if [[ ! -f "${BLD}/build.ninja" ]]; then
    "$MESON" setup "$BLD" "$MESA_SRC" "${MESA_OPTS[@]}"
  fi
  ninja -C "$BLD" "${MESA_TARGETS[@]}"

  echo "=== [HOST] Compiling libair_to_nir_host.a ==="
  local OBJ="${WORK}/obj-host"
  rm -rf "$OBJ" && mkdir -p "$OBJ"
  local SDK
  SDK="$(xcrun --sdk macosx --show-sdk-path)"
  local FLAGS=(
    -isysroot "$SDK" -O2 -std=c++20 -Wall -Wextra
    -DNM_AIR_HAS_MESA=1 -DNDEBUG -DHAVE_FUNC_ATTRIBUTE_PACKED=1
    -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0
    -DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1
    -I "${NM_AIR}/include" -I "${NM_AIR}/src"
    -isystem "${MESA_SRC}/include" -isystem "${MESA_SRC}/src"
    -isystem "${MESA_SRC}/src/compiler" -isystem "${MESA_SRC}/src/compiler/nir"
    -isystem "${MESA_SRC}/src/freedreno" -isystem "${MESA_SRC}/src/freedreno/common"
    -isystem "${MESA_SRC}/src/freedreno/ir3"
    -isystem "${BLD}/src" -isystem "${BLD}/src/compiler"
    -isystem "${BLD}/src/compiler/nir" -isystem "${BLD}/src/freedreno/ir3"
    -isystem "${BLD}/src/freedreno/isa"
  )
  local OBJS=()
  for f in "${AIR_SRCS[@]}"; do
    echo "  [host] $f"
    xcrun --sdk macosx clang++ "${FLAGS[@]}" -c "${NM_AIR}/src/$f" -o "${OBJ}/${f%.cpp}.o"
    OBJS+=("${OBJ}/${f%.cpp}.o")
  done
  libtool -static -o "${WORK}/libair_to_nir_host.a" "${OBJS[@]}"

  echo "=== [HOST] Linking air-a640-smoke ==="
  local ARCHS=()
  for a in "${MESA_TARGETS[@]}"; do ARCHS+=("${BLD}/$a"); done
  xcrun --sdk macosx clang++ -isysroot "$SDK" -O2 -std=c++20 \
    -I "${NM_AIR}/include" \
    "${ROOT}/metal/air-compiler/air_a640_smoke.cpp" \
    "${WORK}/libair_to_nir_host.a" \
    "${ARCHS[@]}" \
    -Wl,-dead_strip -lz \
    -o "${WORK}/air-a640-smoke"
  echo "HOST_BUILD_OK: ${WORK}/air-a640-smoke"
}

build_ios() {
  echo "=== [iOS] Writing cross-file ==="
  local SDK
  SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
  local CC CXX AR STRIP CROSS
  CC="$(xcrun --sdk iphoneos --find clang)"
  CXX="$(xcrun --sdk iphoneos --find clang++)"
  AR="$(xcrun --sdk iphoneos --find ar)"
  STRIP="$(xcrun --sdk iphoneos --find strip)"
  CROSS="${WORK}/ios-arm64.cross"
  cat > "$CROSS" <<EOF
[binaries]
c = '${CC}'
cpp = '${CXX}'
objc = '${CC}'
objcpp = '${CXX}'
ar = '${AR}'
strip = '${STRIP}'
pkg-config = 'false'

[built-in options]
c_args = ['-arch', 'arm64', '-mios-version-min=16.0', '-isysroot', '${SDK}', '-O2', '-DNDEBUG', '-DHAVE_FUNC_ATTRIBUTE_PACKED=1']
cpp_args = ['-arch', 'arm64', '-mios-version-min=16.0', '-isysroot', '${SDK}', '-O2', '-DNDEBUG', '-DHAVE_FUNC_ATTRIBUTE_PACKED=1']
c_link_args = ['-arch', 'arm64', '-mios-version-min=16.0', '-isysroot', '${SDK}']
cpp_link_args = ['-arch', 'arm64', '-mios-version-min=16.0', '-isysroot', '${SDK}']

[host_machine]
system = 'darwin'
cpu_family = 'aarch64'
cpu = 'arm64'
endian = 'little'
EOF

  echo "=== [iOS] Configuring & building Mesa compiler archives ==="
  local BLD="${WORK}/build-ios"
  if [[ ! -f "${BLD}/build.ninja" ]]; then
    "$MESON" setup "$BLD" "$MESA_SRC" --cross-file "$CROSS" "${MESA_OPTS[@]}"
  fi
  ninja -C "$BLD" "${MESA_TARGETS[@]}"

  echo "=== [iOS] Compiling libair_to_nir_ios.a ==="
  local OBJ="${WORK}/obj-ios"
  rm -rf "$OBJ" "$OUT_IOS" && mkdir -p "$OBJ" "$OUT_IOS"
  local FLAGS=(
    -arch arm64 -mios-version-min=16.0 -isysroot "$SDK" -O2 -std=c++20 -Wall -Wextra
    -DNM_AIR_HAS_MESA=1 -DNDEBUG -DHAVE_FUNC_ATTRIBUTE_PACKED=1
    -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0
    -DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1
    -I "${NM_AIR}/include" -I "${NM_AIR}/src"
    -isystem "${MESA_SRC}/include" -isystem "${MESA_SRC}/src"
    -isystem "${MESA_SRC}/src/compiler" -isystem "${MESA_SRC}/src/compiler/nir"
    -isystem "${MESA_SRC}/src/freedreno" -isystem "${MESA_SRC}/src/freedreno/common"
    -isystem "${MESA_SRC}/src/freedreno/ir3"
    -isystem "${BLD}/src" -isystem "${BLD}/src/compiler"
    -isystem "${BLD}/src/compiler/nir" -isystem "${BLD}/src/freedreno/ir3"
    -isystem "${BLD}/src/freedreno/isa"
  )
  local OBJS=()
  for f in "${AIR_SRCS[@]}"; do
    echo "  [ios] $f"
    "$CXX" "${FLAGS[@]}" -c "${NM_AIR}/src/$f" -o "${OBJ}/${f%.cpp}.o"
    OBJS+=("${OBJ}/${f%.cpp}.o")
  done
  libtool -static -o "${OUT_IOS}/libair_to_nir_ios.a" "${OBJS[@]}"
  for a in "${MESA_TARGETS[@]}"; do
    cp -f "${BLD}/$a" "${OUT_IOS}/$(basename "$a")"
  done
  cp -f "${NM_AIR}/include/air_to_nir/air_to_nir_cabi.h" "${OUT_IOS}/"
  cp -f "${NM_AIR}/include/air_to_nir/air_cache_cabi.h" "${OUT_IOS}/"
  lipo -info "${OUT_IOS}/libair_to_nir_ios.a" "${OUT_IOS}/libfreedreno_ir3.a"
  ls -lh "$OUT_IOS"
  echo "IOS_BUILD_OK: ${OUT_IOS}"
}

case "$TARGET_MODE" in
  host) build_host ;;
  ios)  build_ios ;;
  all)  build_host; build_ios ;;
  *)    echo "Usage: $0 [host|ios|all]" >&2; exit 1 ;;
esac
