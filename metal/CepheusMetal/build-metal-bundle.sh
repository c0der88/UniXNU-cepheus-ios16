#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${ROOT}/metal/CepheusMetal"
OUT="${ROOT}/out/cepheus/metal/CepheusMetal.bundle"

rm -rf "$OUT"
mkdir -p "$OUT"

xcrun --sdk iphoneos clang++ \
  -arch arm64 \
  -mios-version-min=16.0 \
  -bundle \
  -fobjc-arc \
  -O2 -Wall -Wextra \
  -I"${ROOT}/xnu" \
  -I"${SRC}" \
  -framework Foundation \
  -framework Metal \
  -framework IOSurface \
  -o "${OUT}/CepheusMetal" \
  "${SRC}/CepheusMetalDevice.mm"

cp "${SRC}/Info.plist" "${OUT}/Info.plist"
codesign -f -s - --timestamp=none "$OUT"
codesign -dv --verbose=2 "$OUT" 2>&1 | head -n 12
file "${OUT}/CepheusMetal"
ls -lh "$OUT"
