#!/usr/bin/env bash
# Build the 16 GiB case-sensitive journaled HFS+ iOS 16.7.16 root image
# natively on macOS (equivalent to dipa-studio/ios-sweet tools/mkiosroot.sh
# + .github/workflows/ios-root-hfs.yml + scripts/mksimg.py).
#
# Usage:
#   sudo bash scripts/build-root-macos.sh
#
# Inputs (extracted from iPhone10,3,iPhone10,6_16.7.16_20H392_Restore.ipsw):
#   out/cepheus/root/dmg/087-86698-044.dmg   (OS)
#   out/cepheus/root/dmg/087-86593-047.dmg   (Cryptex1,SystemOS)
#   out/cepheus/root/dmg/087-86715-047.dmg   (Cryptex1,AppOS)
#
# Outputs:
#   out/cepheus/root/ios16-root.img          (16 GiB raw HFS+ image)
#   out/cepheus/root/ios16-root.simg         (Android sparse image for fastboot)
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: must run as root to preserve iOS UID/GID ownership." >&2
  echo "Run: sudo bash $0" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DMG_DIR="${ROOT}/out/cepheus/root/dmg"
OS_DMG="${DMG_DIR}/087-86698-044.dmg"
SYSOS_DMG="${DMG_DIR}/087-86593-047.dmg"
APPOS_DMG="${DMG_DIR}/087-86715-047.dmg"
OUT_IMG="${ROOT}/out/cepheus/root/ios16-root.img"
OUT_SIMG="${ROOT}/out/cepheus/root/ios16-root.simg"
SIZE_BYTES=$((16 * 1024 * 1024 * 1024))

for f in "$OS_DMG" "$SYSOS_DMG" "$APPOS_DMG"; do
  if [[ ! -s "$f" ]]; then
    echo "ERROR: missing or empty DMG: $f" >&2
    exit 1
  fi
done

if [[ -e "$OUT_IMG" || -e "$OUT_SIMG" ]]; then
  if [[ "${FORCE:-0}" == "1" ]]; then
    rm -f "$OUT_IMG" "$OUT_SIMG"
  else
    echo "ERROR: refusing to overwrite existing $OUT_IMG or $OUT_SIMG (set FORCE=1 to overwrite)." >&2
    exit 1
  fi
fi

WORK="$(mktemp -d /tmp/cepheus-iosroot.XXXXXX)"
OS_MNT="$WORK/os"
SYSOS_MNT="$WORK/sysos"
APPOS_MNT="$WORK/appos"
DST_MNT="$WORK/root"
ROOT_DEV=""
DEVS=()

cleanup() {
  set +e
  if mount | grep -q -E " on (/private)?${DST_MNT} "; then
    umount "$DST_MNT" || diskutil unmount force "$DST_MNT" || true
  fi
  if [[ -n "$ROOT_DEV" ]]; then
    hdiutil detach "$ROOT_DEV" -force >/dev/null 2>&1 || true
  fi
  for m in "$APPOS_MNT" "$SYSOS_MNT" "$OS_MNT"; do
    if mount | grep -q -E " on (/private)?${m} "; then
      hdiutil detach "$m" -force >/dev/null 2>&1 || true
    fi
  done
  for d in "${DEVS[@]:-}"; do
    [[ -n "$d" ]] && hdiutil detach "$d" -force >/dev/null 2>&1 || true
  done
  # Never rm -rf a mountpoint: only rmdir empty dirs.
  rmdir "$DST_MNT" "$APPOS_MNT" "$SYSOS_MNT" "$OS_MNT" "$WORK" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "$OS_MNT" "$SYSOS_MNT" "$APPOS_MNT" "$DST_MNT"

attach_dmg() {
  local dmg="$1" mnt="$2" out dev
  if out="$(hdiutil attach -readonly -nobrowse -noverify -owners on -mountpoint "$mnt" "$dmg" 2>/dev/null)"; then
    :
  else
    out="$(hdiutil attach -readonly -nobrowse -noverify -owners on -imagekey diskimage-class=CRawDiskImage -mountpoint "$mnt" "$dmg")"
  fi
  dev="$(echo "$out" | awk '/^\/dev\/disk[0-9]+/ {print $1; exit}')"
  DEVS+=("$dev")
  echo "mounted $dmg -> $mnt ($dev)"
}

echo "=== [1/7] Mounting IPSW DMGs (read-only) ==="
attach_dmg "$OS_DMG" "$OS_MNT"
attach_dmg "$SYSOS_DMG" "$SYSOS_MNT"
attach_dmg "$APPOS_DMG" "$APPOS_MNT"

# macOS hdiutil mounts the APFS volume root directly; handle a nested /root if ever present.
src_root() {
  local m="$1"
  if [[ -d "$m/root" && ! -d "$m/System" && ! -d "$m/usr" ]]; then
    echo "$m/root"
  else
    echo "$m"
  fi
}
OS_SRC="$(src_root "$OS_MNT")"
SYSOS_SRC="$(src_root "$SYSOS_MNT")"
APPOS_SRC="$(src_root "$APPOS_MNT")"

echo "=== [2/7] Creating 16 GiB raw HFS+ image ==="
python3 -c 'import sys; f=open(sys.argv[1],"wb"); f.truncate(int(sys.argv[2])); f.close()' "$OUT_IMG" "$SIZE_BYTES"
ROOT_DEV="$(hdiutil attach -imagekey diskimage-class=CRawDiskImage -nomount "$OUT_IMG" | awk 'NR==1{print $1}')"
if [[ -z "$ROOT_DEV" ]]; then
  echo "ERROR: failed to attach raw disk image $OUT_IMG" >&2
  exit 1
fi
ROOT_RDEV="/dev/r${ROOT_DEV#/dev/}"
echo "attached $OUT_IMG as $ROOT_DEV (raw $ROOT_RDEV)"
newfs_hfs -s -J -v iOSRoot "$ROOT_RDEV"
mount -t hfs -o nobrowse,owners "$ROOT_DEV" "$DST_MNT"

echo "=== [3/7] Copying OS, SystemOS cryptex, and AppOS cryptex ==="
echo "  copying OS..."
rsync -aH --numeric-ids --exclude='/.Spotlight-V100' --exclude='/.fseventsd' "$OS_SRC/" "$DST_MNT/"
echo "  copying SystemOS cryptex..."
mkdir -p "$DST_MNT/private/preboot/Cryptexes/OS"
rsync -aH --numeric-ids --exclude='/.Spotlight-V100' --exclude='/.fseventsd' "$SYSOS_SRC/" "$DST_MNT/private/preboot/Cryptexes/OS/"
echo "  copying AppOS cryptex..."
mkdir -p "$DST_MNT/private/preboot/Cryptexes/App"
rsync -aH --numeric-ids --exclude='/.Spotlight-V100' --exclude='/.fseventsd' "$APPOS_SRC/" "$DST_MNT/private/preboot/Cryptexes/App/"

echo "=== [4/7] Copying dyld shared cache and cryptex files (no HFS+ hard links) ==="
DSC="private/preboot/Cryptexes/OS/System/Library/Caches/com.apple.dyld"
mkdir -p "$DST_MNT/System/Library/Caches/com.apple.dyld"
for f in "$DST_MNT/$DSC"/*; do
  [[ -e "$f" ]] || continue
  cp -a "$f" "$DST_MNT/System/Library/Caches/com.apple.dyld/${f##*/}"
done

for c in OS App; do
  (cd "$DST_MNT/private/preboot/Cryptexes/$c" && find . ! -type d ! -path './System/Library/Caches/com.apple.dyld/*') |
  while IFS= read -r f; do
    f="${f#./}"
    if [[ ! -e "$DST_MNT/$f" && ! -L "$DST_MNT/$f" ]]; then
      mkdir -p "$DST_MNT/$(dirname "$f")"
      src="$DST_MNT/private/preboot/Cryptexes/$c/$f"
      cp -a "$src" "$DST_MNT/$f"
    fi
  done
done

echo "=== [5/7] Creating logd stores, system keybag, and applying bring-up tweaks ==="
DB="$DST_MNT/private/var/db"
install -d -o 272 -g 272 -m 0751 "$DB/diagnostics"
install -d -o 272 -g 272 -m 0755 "$DB/uuidtext" "$DB/diagnostics/timesync"
for d in diagnostics uuidtext diagnostics/timesync; do
  install -o 272 -g 272 -m 0644 /dev/null "$DB/$d/.migrated"
done

install -d -m 0700 -o 0 -g 0 "$DST_MNT/private/var/keybags"
printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>' \
  '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
  '<plist version="1.0"><dict><key>KeyBagKeys</key><data>U1dFRVQ=</data></dict></plist>' \
  > "$DST_MNT/private/var/keybags/systembag.kb"
chown 0:0 "$DST_MNT/private/var/keybags/systembag.kb"
chmod 0600 "$DST_MNT/private/var/keybags/systembag.kb"

for d in private/var/mobile private/var/mobile/Library \
         private/var/mobile/Library/Preferences; do
  mkdir -p "$DST_MNT/$d"
  chown 501:501 "$DST_MNT/$d"
  chmod 0755 "$DST_MNT/$d"
done
mkdir -p "$DST_MNT/private/var/root"
chown 0:0 "$DST_MNT/private/var/root"
chmod 0755 "$DST_MNT/private/var/root"

python3 "$ROOT/scripts/sweet-root-tweaks.py" "$DST_MNT"

echo "=== [6/7] Sanity checking key paths ==="
for p in sbin/launchd System/Library/CoreServices/SystemVersion.plist \
         System/Library/Caches/com.apple.dyld \
         private/preboot/Cryptexes/OS private/preboot/Cryptexes/App \
         private/var/keybags/systembag.kb \
         private/var/mobile/Library/Preferences/com.apple.purplebuddy.plist; do
  if [[ -e "$DST_MNT/$p" ]]; then
    echo "  OK   $p"
  else
    echo "  MISS $p" >&2
    exit 1
  fi
done
ls -lh "$DST_MNT/System/Library/Caches/com.apple.dyld" | head -n 6
df -h "$DST_MNT"

echo "=== Unmounting & running fsck_hfs -fn ==="
sync
umount "$DST_MNT"
fsck_hfs -fn "$ROOT_RDEV"
hdiutil detach "$ROOT_DEV"
ROOT_DEV=""

echo "=== [7/7] Converting to Android sparse image ==="
python3 "$ROOT/scripts/mksimg.py" "$OUT_IMG" -o "$OUT_SIMG"
if [[ -n "${SUDO_USER:-}" ]]; then
  chown "${SUDO_USER}" "$OUT_IMG" "$OUT_SIMG" || true
fi
shasum -a 256 "$OUT_SIMG" | tee "${OUT_SIMG}.sha256"
ls -lh "$OUT_IMG" "$OUT_SIMG"
echo "DONE! Ready to run: fastboot -s e42cbdfc flash userdata $OUT_SIMG"
