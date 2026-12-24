#!/usr/bin/env bash
# Local macOS Xcode build pipeline for the cepheus (SM8150) XNU 8796 kernel.
# Mirrors .github/workflows/touch-kernel.yml plus Xcode 16.3+/27.x `iig`
# compatibility patch (xnu/0086-xcode27-iig-kernelcontent.patch).
#
# Usage:
#   bash scripts/build-xnu-local.sh              # full setup + build
#   bash scripts/build-xnu-local.sh --incremental # re-sync cepheus_*.{c,h} & rebuild
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${ROOT}/out/xnu-build"
IOS_SWEET_SHA="45263bee51df4a0f55cdf9c649af886399488ddb"
DXB_SHA="663906528d1cd5ea8fde7de6f16de73db9511549"
DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
MODE="full"
if [[ "${1:-}" == "--incremental" ]]; then
  MODE="incremental"
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--incremental]" >&2
  exit 1
fi

mkdir -p "$WORK/localbin" "$WORK/fake-kdk" "${ROOT}/out/cepheus"

if [[ ! -x "$WORK/localbin/gum" ]]; then
  cat > "$WORK/localbin/gum" <<'EOF'
#!/bin/sh
if [ "$1" = "choose" ]; then echo "${MACOS_VERSION:-13.5}"; fi
exit 0
EOF
  chmod +x "$WORK/localbin/gum"
fi
if [[ ! -x "$WORK/localbin/xcodes" ]]; then
  cat > "$WORK/localbin/xcodes" <<'EOF'
#!/bin/sh
exit 0
EOF
  chmod +x "$WORK/localbin/xcodes"
fi

echo "=== [1/4] Checking toolchain ==="
for tool in jq bash cmake ninja; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: missing required tool '$tool' (install via brew)" >&2
    exit 1
  fi
done
test -d "$DEVELOPER_DIR" || { echo "ERROR: missing DEVELOPER_DIR=$DEVELOPER_DIR" >&2; exit 1; }
env DEVELOPER_DIR="$DEVELOPER_DIR" xcodebuild -version
env DEVELOPER_DIR="$DEVELOPER_DIR" xcrun --find iig

echo "=== [2/4] Running C unit tests ==="
TMP_TEST="$(mktemp -d /tmp/cepheus-xnu-tests.XXXXXX)"
trap 'rm -rf "$TMP_TEST"' EXIT
for t in test_fts_events test_i2c_bitbang test_soc test_cpu_policy test_a640_pm4 test_gmu_firmware; do
  cc -std=c11 -Wall -Wextra -Werror -fsanitize=undefined "${ROOT}/xnu/${t}.c" -o "${TMP_TEST}/${t}"
  "${TMP_TEST}/${t}"
done
echo "All 6 unit tests passed."

if [[ "$MODE" == "full" ]]; then
  echo "=== [3/4] Staging pinned ios-sweet, dxb, and cepheus patches ==="
  if [[ ! -d "$WORK/ios-sweet/.git" ]]; then
    git init -q "$WORK/ios-sweet"
    git -C "$WORK/ios-sweet" fetch -q --depth 1 https://github.com/dipa-studio/ios-sweet.git "$IOS_SWEET_SHA"
    git -C "$WORK/ios-sweet" checkout -q FETCH_HEAD
  fi
  if [[ ! -d "$WORK/dxb/.git" ]]; then
    git init -q "$WORK/dxb"
    git -C "$WORK/dxb" fetch -q --depth 1 https://github.com/blacktop/darwin-xnu-build.git "$DXB_SHA"
    git -C "$WORK/dxb" checkout -q FETCH_HEAD
  fi

  bash "${ROOT}/scripts/build-kernel-patches.sh" "$WORK/ios-sweet"
  cp "$WORK/ios-sweet/xnu/patches/"*.patch "$WORK/ios-sweet/xnu/patches/"*.sh "$WORK/dxb/patches/"
  cp "${ROOT}/xnu/cepheus_touch.c" "${ROOT}/xnu/cepheus_fts_events.h" \
     "${ROOT}/xnu/cepheus_clock_status.h" "${ROOT}/xnu/cepheus_gpi_layout.h" \
     "${ROOT}/xnu/cepheus_i2c_bitbang.h" "${ROOT}/xnu/cepheus_soc.c" \
     "${ROOT}/xnu/cepheus_soc.h" "${ROOT}/xnu/cepheus_cpu_policy.h" \
     "${ROOT}/xnu/0086-xcode27-iig-kernelcontent.patch" \
     "${ROOT}/xnu/0087-stage-cepheus-gpu.sh" "${ROOT}/xnu/0087-cepheus-gpu.patch" \
     "${ROOT}/xnu/0088-sweet-usb-reset-recovery.patch" \
     "${ROOT}/xnu/cepheus_gpu.c" "${ROOT}/xnu/cepheus_gpu_vm.c" \
     "${ROOT}/xnu/cepheus_gpu_vm.h" "${ROOT}/xnu/cepheus_gpu_abi.h" \
     "${ROOT}/xnu/SweetMetal.cpp" \
     "$WORK/dxb/patches/"

  python3 "${ROOT}/scripts/prepare-performance-patch.py" "$WORK/ios-sweet/xnu/patches" "$WORK/dxb/patches/0083-cepheus-performance.patch"
  python3 "${ROOT}/scripts/test-performance.py"
  python3 "${ROOT}/scripts/prepare-touch-power-patch.py" "$WORK/ios-sweet/xnu/patches" "$WORK/dxb/patches/0084-cepheus-touch-power.patch"
  python3 "${ROOT}/scripts/test-touch-power.py" "$WORK/ios-sweet/xnu/patches"

  # The SWEET kernel is plain arm64, not arm64e.
  python3 - "$WORK/dxb/build.sh" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
old = 'ARCHS="x86_64 arm64e" VALID_ARCHS="x86_64 arm64e"'
new = 'ARCHS="x86_64 arm64e arm64" VALID_ARCHS="x86_64 arm64e arm64"'
if new not in s:
    assert s.count(old) == 1, f"expected exactly 1 occurrence of {old!r}"
    s = s.replace(old, new)
old_p = "    patches\n"
new_p = '    if [ "${SKIP_PATCHES:-0}" != "1" ]; then patches; fi\n'
if new_p not in s:
    assert s.count(old_p) == 1, "expected 1 patches call"
    s = s.replace(old_p, new_p, 1)
p.write_text(s)
PY
else
  echo "=== [3/4] Incremental re-sync of cepheus sources ==="
  test -d "$WORK/dxb/xnu/bsd/dev" || { echo "ERROR: run without --incremental first" >&2; exit 1; }
  python3 - "$WORK/dxb/build.sh" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
old_p = "    patches\n"
new_p = '    if [ "${SKIP_PATCHES:-0}" != "1" ]; then patches; fi\n'
if new_p not in s:
    assert s.count(old_p) == 1, "expected 1 patches call"
    s = s.replace(old_p, new_p, 1)
    p.write_text(s)
PY
  for f in cepheus_touch.c cepheus_fts_events.h cepheus_clock_status.h cepheus_gpi_layout.h \
           cepheus_i2c_bitbang.h cepheus_soc.c cepheus_soc.h cepheus_cpu_policy.h \
           cepheus_gpu.c cepheus_gpu_vm.c cepheus_gpu_vm.h cepheus_gpu_abi.h; do
    if [[ -f "${ROOT}/xnu/$f" ]]; then
      cp "${ROOT}/xnu/$f" "$WORK/dxb/xnu/bsd/dev/$f"
    fi
  done
  cp "${ROOT}/xnu/cepheus_gpu_vm.h" "$WORK/dxb/xnu/iokit/Kernel/arm/cepheus_gpu_vm.h"
  cp "${ROOT}/xnu/cepheus_gpu_abi.h" "$WORK/dxb/xnu/iokit/Kernel/arm/cepheus_gpu_abi.h"
  cp "${ROOT}/xnu/SweetMetal.cpp" "$WORK/dxb/xnu/iokit/Kernel/arm/SweetMetal.cpp"
  rm -f "$WORK/dxb/build/xnu.obj/kernel.development.sweet" \
        "$WORK/dxb/fakeroot/System/Library/Kernels/kernel.development.sweet"
fi

echo "=== [4/4] Building XNU kernel ==="
START_TS=$(date +%s)
SKIP_PATCHES=0
[[ "$MODE" == "incremental" ]] && SKIP_PATCHES=1
(
  cd "$WORK/dxb"
  env PATH="$WORK/localbin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    MACOS_VERSION=13.5 MACHINE_CONFIG=SWEET KERNEL_CONFIG=DEVELOPMENT \
    SKIP_PATCHES="$SKIP_PATCHES" \
    KDKROOT="$WORK/fake-kdk" DEVELOPER_DIR="$DEVELOPER_DIR" \
    LC_ALL=C bash build.sh 2>&1 | tee "$WORK/build.log"
)
END_TS=$(date +%s)
echo "Build elapsed: $((END_TS - START_TS))s"

if [[ "$MODE" == "full" ]]; then
  echo "=== Verifying applied patches ==="
  grep -F 'Applying patch:' "$WORK/build.log" | grep -F '0082-cepheus-touch.patch'
  grep -F 'Applying patch:' "$WORK/build.log" | grep -F '0084-cepheus-touch-power.patch'
  grep -F 'Applying patch:' "$WORK/build.log" | grep -F '0085-cepheus-soc.patch'
  grep -F 'Applying patch:' "$WORK/build.log" | grep -F '0086-xcode27-iig-kernelcontent.patch'
  grep -F 'Applying patch:' "$WORK/build.log" | grep -F '0087-cepheus-gpu.patch'
  if grep 'Skipping patch' "$WORK/build.log" | grep -E '(0003-|0018-|0028-|0038-|0046-|0058-|0064-|0065-|0067-|0075-|0077-|0078-|0082-|0083-|0084-|0085-|0086-|0087-)'; then
    echo "ERROR: critical patch skipped!" >&2
    exit 1
  fi
fi

K="$WORK/dxb/fakeroot/System/Library/Kernels/kernel.development.sweet"
test -s "$K" || { echo "ERROR: missing built kernel: $K" >&2; exit 1; }
python3 "${ROOT}/scripts/verify-touch-kernel.py" "$K"
python3 - "$K" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1]).read_bytes()
for marker in (b"SWEET BLANK:", b"one-shot Home complete", b"SWEET GPI: SMMU",
               b"CEPHEUS POWER: ldoc1", b"CEPHEUS CPU POLICY:"):
    assert marker in d, f"missing marker: {marker!r}"
print("All required kernel markers verified.")
PY

cp "$K" "${ROOT}/out/cepheus/kernel-local.macho"
shasum -a 256 "${ROOT}/out/cepheus/kernel-local.macho"
ls -lh "${ROOT}/out/cepheus/kernel-local.macho"
echo "DONE!"
