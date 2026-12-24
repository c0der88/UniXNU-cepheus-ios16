# Xiaomi Mi 9 (12GB+256GB, `cepheus`) — macOS Native Bring-Up of iOS 16.7.16

## Tested Hardware

- **Device**: Xiaomi Mi 9 (`cepheus`, SM8150, `hwversion 1.9.2`, `CN`, `MP`)
- **Memory / Storage**: 12 GiB LPDDR4X (`MemTotal=11708180 kB`), 256 GiB UFS (`userdata` ~235,847 MiB, first 4K block `0x7c000`)
- **Panel**: `dsi_samsung_fhd_ea8076_f1p2_cmd_display` (`1080x2340`, presented to iOS as `1125x2436`)
- **Bootloader**: Unlocked (`verifiedbootstate=orange`), all boot images tested via RAM-only `fastboot boot` (stock `boot`, `recovery`, `persist`, `modemst1/2`, `fsg`, `fsc` left untouched)

## macOS Native Build Pipeline

1. **EDK II BaseTools & Aloha UEFI (`SM8150_EFI.fd`)**
   - Built natively on macOS arm64 with Homebrew `nasm`, `acpica` (`iasl`), `llvm`/`lld` 23.
   - Output `SM8150_EFI.fd` must remain `RELEASE` and **exact `0x300000` (3 MiB)** to avoid overwriting SEC Heap/MMU tables at `0x9FF00000`.
   - LLVM 23 COFF workaround: in `uefi/MU_BASECORE/MdePkg/Include/{,AArch64/}AsmMacroLib.h`, guard `.text. ## Name` with `#ifdef __ELF__` so COFF builds emit `.text` without 111×4096-byte section padding bloat.
2. **iOS 16.7.16 (`20H392`, iPhone X D22AP) Root Image**
   - Built natively on macOS with `scripts/build-root-macos.sh` using Apple CDN DMGs (`087-86698-044.dmg`, `087-86593-047.dmg`, `087-86715-047.dmg`).
   - Uses `hdiutil`, `newfs_hfs -s -J -v iOSRoot`, `mount -t hfs -o nobrowse,owners`, `rsync -aH --numeric-ids`, independent `cp -a` copies for all 44 `dyld_shared_cache` files and cryptex-only files (avoiding HFS+ hard-link issues), `scripts/sweet-root-tweaks.py`, `fsck_hfs -fn`, and `scripts/mksimg.py`.

## Critical Root-Cause Fix: `scripts/mksimg.py` Zero-Fill Sparse Chunks

- **Symptom**: First post-flash boots hit `CODE SIGNING: cs_invalid_page` on `p=1[launchd]` followed by `pid 1 exited -- exit reason namespace 2 subcode 0xb` (`SIGSEGV`) immediately after `libignition: 1: ignition blob not available`.
- **Root Cause**: `scripts/mksimg.py` encoded all-zero 4 KiB blocks as Android sparse `CHUNK_DONT_CARE` (`0xCAC3`). On `fastboot flash userdata`, `DONT_CARE` skips writing those blocks to UFS, leaving encrypted Android FBE ciphertext inside all-zero pages — including 11 zero pages of `/sbin/launchd` and `/usr/lib/dyld` page `0x8d000` (which holds `libignition`'s uninitialized global pointer at `0x8dcb0`).
- **Fix**: Emit `CHUNK_FILL` (`0xCAC2`, fill value `0x00000000`, capped at `max_chunk_blocks`) so all 554,111 all-zero blocks are genuinely zero-filled on UFS (`chunk_types={'0xcac1': 14091, '0xcac2': 14042}`, SHA256 `896bc3e9b56b9cb99877d586858f63709beb682ab352e801d5a57ed53b14cd81`).

## macOS Live Logging

- `scripts/watch-usb-macos.sh`: polls `ifconfig -a` for `ether 0?2:0?0:5e:77:ee:0?1` (case-insensitive), assigns `192.168.7.1/24`, and sends a priming ping to `192.168.7.2` so the kernel's `ue0` learns the host MAC and streams UDP `5140`.
- `scripts/udplog.py`: receives live console datagrams on `udp/5140` with zero screen photos required.
- `scripts/pull-log.sh`: updated `stat -c %s` → `wc -c` for macOS compatibility.

## Verified Real-Hardware Milestone (`boot-cepheus-ios16.img`)

- **Boot Image**: `out/cepheus/boot/boot-cepheus-ios16.img` (SHA256 `f02228f359c8166fcbc7ec98354c52c4ddf59f0b38621a2a7e42e59f9abd0935`), RAM-booted via `fastboot boot`.
- **Kernel**: `master` `35561c0` (`71ab608727aeb82a572c82881bc3cb777601494a776500455f9e3255d014a6f1`).
- **Observed Live Log Milestones**:
  - `SWEET CPU: 8/8 CPUs initialized, SGI1 verified`
  - `SWEET UFS: "userdata" on LUN 0: first block 0x7c000, 235847 MiB, read-write, DMA at 0x184268000`
  - `hfs: mounted iOSRoot on device b(1, 0)` (zero `cs_invalid_page`, zero `subcode 0xb`, zero panics)
  - `libignition: 1: goodbye: ignition sequence complete`
  - `MKB_INIT: System Keybag loaded` → `****** DONE MKB_INIT ****`
  - `exec SpringBoard`, `exec backboardd`, `SWEET WDT: watchdogd sel 0 -> ok`
  - First-boot LaunchServices (`lsd`) indexing completed at ~15 minutes, then `exec PosterBoard` and UIKit layer swaps (`SWEET PERF: ms=10000 submitted=30 presented=22 overwritten=9 copy_us=54467 max_us=4893 missed=0 off=0`)
  - `SWEET KEYS: arb=0x50000000 apids=512 pon-apid=249` (physical power button)
  - `CEPHEUS POWER: ldoc1 XOB enable only ... result=0` → `SWEET TOUCH (cepheus): probe 0x49 err=0 chip-id=36:39 irq=0` → `active scan err=0`
- **User-Verified on Device**: Reached iOS 16.7.16 SpringBoard Home Screen; physical ST-FTS touch works normally.

## Next Milestone

- Current rendering uses CPU software rasterization (`CA::OGL::SW`); **Adreno 640 GPU driver bring-up** is next.
