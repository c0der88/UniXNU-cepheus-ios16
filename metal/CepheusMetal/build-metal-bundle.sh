#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${ROOT}/metal/CepheusMetal"
COMP="${ROOT}/out/cepheus/metal/compiler-ios"
OUT="${ROOT}/out/cepheus/metal/CepheusMetal.bundle"

rm -rf "$OUT"
mkdir -p "$OUT"

xcrun --sdk iphoneos clang++ \
  -arch arm64 \
  -mios-version-min=16.0 \
  -std=c++20 \
  -bundle \
  -fobjc-arc \
  -O2 -Wall -Wextra \
  -Wl,-dead_strip \
  -I"${ROOT}/xnu" \
  -I"${SRC}" \
  -I"${COMP}" \
  -framework Foundation \
  -framework Metal \
  -framework IOSurface \
  -o "${OUT}/CepheusMetal" \
  "${SRC}/CepheusMetalDevice.mm" \
  "${COMP}/libair_to_nir_ios.a" \
  "${COMP}/libnir.a" \
  "${COMP}/libfreedreno_ir3.a" \
  "${COMP}/libfreedreno_common.a" \
  "${COMP}/libir3decode.a" \
  "${COMP}/libir3encode.a" \
  "${COMP}/libisaspec.a" \
  "${COMP}/libcompiler.a" \
  "${COMP}/libmesa_util.a" \
  "${COMP}/libmesa_util_c11.a" \
  "${COMP}/libmesa_util_simd.a" \
  "${COMP}/libblake3.a" \
  -lz

strip -x "${OUT}/CepheusMetal"
cp "${SRC}/Info.plist" "${OUT}/Info.plist"
codesign -f -s - --timestamp=none "$OUT"
codesign -dv --verbose=2 "$OUT" 2>&1 | head -n 12
otool -L "${OUT}/CepheusMetal"
file "${OUT}/CepheusMetal"
ls -lh "$OUT"
