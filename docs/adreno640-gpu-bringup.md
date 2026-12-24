# Adreno 640 GPU & Native Metal Plugin Bring-Up (Xiaomi Mi 9 / cepheus)

Verified end-to-end on real Xiaomi Mi 9 (`cepheus`, SM8150, 12 GiB RAM + 256 GiB UFS) running iOS 16.7.16 (`20H392`) via RAM-only `fastboot boot` (never flashing `boot`, `recovery`, or `userdata`).

## Architecture Overview

```text
iOS 16.7.16 userspace (backboardd / SpringBoard / chronod)
  └── Metal.framework -> IOAcceleratorES (MetalPluginName="../../../Developer/CepheusMetal")
        └── /Developer/CepheusMetal.bundle (arm64, ad-hoc signed, CS_PLATFORM_BINARY)
              ├── CepheusMetalDevice / CommandQueue / CommandBuffer / BlitCommandEncoder
              ├── CepheusMetalBuffer / CepheusMetalTexture (zero-copy IOSurface import)
              └── CepheusA640PM4.h (A640 PM4 A2D blit + linear buffer emitters)
                    └── IOConnect (CepheusGPUUserClient ABI v1, selectors 0..7)
                          └── xnu/SweetMetal.cpp -> xnu/cepheus_gpu_vm.c (per-process SMMU VA)
                                └── xnu/cepheus_gpu.c (CX/GX/GMU/HFI/PAS13 ZAP/CP/GIC SPI 300)
                                      └── Adreno 640 hardware (0x06040001, 1 MiB GMEM)
```

## Milestones Completed & Hardware-Verified

### Stage 1 — Adreno 640 Core Bring-Up (`9300a2f`)
- **Power / Clocks / Firmware**: GCC/GPUCC `g survey`, CX domain & GMU 200 MHz (`=== G1 superada ===`), RSC/PDC, GMU boot (`0xbabeface`) + HFI tables, GX domain, dual SMMU stream binding (GMU stream `0x84000005` group 5 bank 1; GPU stream `0x84010000` group 4 bank 0), `CP_PROTECT` 33/33, `a630_sqe.fw`, TrustZone PAS13 `a640_zap.elf` (`init_image` / `mem_setup` / `auth_and_reset` all `a0=0 a1=0`), `CP_MEM_WRITE` **`0xcafe0640`** (`=== D1 SUPERADA: la GPU esta lista ===`).
- **Interrupts (D2)**: `g run 100 irq` -> **100/100 PASS**, avg **37.8 µs**, worst **45.4 µs**, **100/100** GIC SPI 300 interrupts.
- **Fault Handling & Recovery (D3)**: `g bad mem`, `op`, `reg`, `hang` -> **4/4 caught**, auto-reset + `=== GPU RECUPERADA ===`, post-recovery `g run 10 irq` -> **10/10 PASS** (avg 41.7 µs).
- **Per-Process GPU VM (D4)**: `g vm 16` -> **22/22 rounds PASS**, **0 leaked pages** (`=== D4 SUPERADA ===`), cross-space write/read faults `0x402`, unmap fault `0x402`, read-only fault `0x408`.
- **Hands-Free Fastboot Reboot**: Added `g fastboot [warm]` over UDP `5141` (writes PM8150 GEN2 `PON_SOFT_RB_SPARE` `0x8f` bits 7:1 = `0x2` bootloader reason + IMEM `0x146bf65c = 0x77665500` + PSCI `SYSTEM_RESET` `0x84000009`). Verified: `pon apid=249 owner=0 spare 0->0x4 (rb=0x4 ok=1) imem=0x77665500` -> `e42cbdfc fastboot`.

### Stage 2 — `IOAcceleratorES` UserClient ABI & `/Developer` HFS+ RAMDisk (`30396ed`)
- Shared fixed-width ABI header: [cepheus_gpu_abi.h](../xnu/cepheus_gpu_abi.h) (`CEPHEUS_GPU_ABI_VERSION = 1`).
  - `0` `GetInfo`: lazy D1 power-up + GPU ID/GMEM/ASID/VA range.
  - `1` `AllocBO` / `2` `FreeBO`: 16 KiB CPU / 4 KiB GPU mapped BOs with D4 unmap-confirmation safety.
  - `3` `ImportIOSurface`: zero-copy `SweetSurface` physical page import into caller GPU VA.
  - `4` `SubmitIB` / `5` `SubmitInlinePM4`: IRQ-driven (`GIC SPI 300`) submission with explicit `flush_dcache64` coherency.
  - `6` `SyncBO` / `7` `Log`.
- Dual firmware loader in `xnu/cepheus_gpu.c`: supports both raw `gpu-fw.img` RAMDisk offsets and VFS `/Developer/fw/{a640_gmu.bin, a630_sqe.fw, a640_zap.elf}` with SHA-256 verification.
- `/dev/md0` mounted read-only on `/Developer` in `bsd/kern/bsd_init.c` (`cepheusmetal >= 2`) and trusted as `CS_PLATFORM_BINARY` in `bsd/kern/sweet_amfi.c`.
- Verified `CEPHEUS METAL: /Developer mount error 0` and real hardware 64×64 BGRA8 `IOSurface` solid fill (**4096/4096 pixels**).

### Stage 3 — Native `CepheusMetal.bundle` Object Stack & 5/5 Hardware Acceptance
- Fixed `backboardd` crash on `return nil` by calling `self = [super init];` in `-[CepheusMetalDevice initWithAcceleratorPort:]`.
- Fixed Adreno 640 A2D blit register programming in [CepheusA640PM4.h](../metal/CepheusMetal/CepheusA640PM4.h):
  - Added `SP_A2D_OUTPUT_INFO` (`0xacc0` = `(fmt << 3) | (0xfu << 12)`) and `TPL1_A2D_SRC_TEXTURE_FLAG_BASE..PITCH` (`0xb4ca..0xb4cc` = `0`).
  - Ensured `PC_CCU_FLUSH_COLOR_TS` (`0x1d`) always uses 4 words pointing to the IB BO's reserved timestamp slot (`0x3fc0`).
- Real hardware acceptance inside **three separate iOS system processes** (`backboardd`, `SpringBoard`, `chronod`), **zero crashes**, **zero SMMU faults**, **ASID 1 cleanly reused across all processes**:

| Test | Operation | `backboardd` (pid 56) | `SpringBoard` (pid 26) | `chronod` (pid 125) |
| --- | --- | --- | --- | --- |
| **A** | Userspace BO + `CP_INDIRECT_BUFFER` (`CP_MEM_WRITE` + `CP_MEM_TO_MEM`) | PASS (`139 µs`) | PASS (`143 µs`) | PASS (`127 µs`) |
| **B** | Zero-copy `IOSurface` 64×64 BGRA8 2D hardware solid fill | PASS `4096/4096` (`174 µs`) | PASS `4096/4096` (`172 µs`) | PASS `4096/4096` (`146 µs`) |
| **C** | `MTLTexture`/`IOSurface` 128×128 BGRA8 2D hardware copy | PASS `16384/16384` (`223 µs`) | PASS `16384/16384` (`216 µs`) | PASS `16384/16384` (`189 µs`) |
| **D** | Full-screen Mi 9 `1080×2340` BGRA8 `IOSurface` 2D hardware blit | PASS `2527200/2527200` (`4191 µs`, **2,300 MiB/s**) | PASS `2527200/2527200` (`4630 µs`, **2,082 MiB/s**) | PASS `2527200/2527200` (`4113 µs`, **2,343 MiB/s**) |
| **E** | `MTLBuffer` 256 KiB hardware `fillBuffer` + `copyFromBuffer` | PASS `262144/262144` (`1336 µs`) | PASS `262144/262144` (`1349 µs`) | PASS `262144/262144` (`1172 µs`) |

- Live iOS 16.7.16 desktop stayed up cleanly: `SWEET FB: swap 22`, `SWEET PERF: submitted=21 presented=20 missed=0`.

## Build & Test Commands

```bash
# 1. Incremental XNU kernel build (~15s on Apple Silicon Mac)
bash scripts/build-xnu-local.sh --incremental
cp -f out/cepheus/kernel-local.macho out/cepheus/kernel-gpu.macho

# 2. Build & ad-hoc sign CepheusMetal.bundle
bash metal/CepheusMetal/build-metal-bundle.sh

# 3. Pack 8 MiB HFS+ /Developer RAMDisk + Aloha v0 boot image (mode 2 = self-test + CPU UI)
python3 scripts/make-gpu-boot.py \
  out/cepheus/boot/boot-cepheus-ios16.img \
  out/cepheus/kernel-gpu.macho \
  inputs/cepheus/fw \
  out/cepheus/gpu-dev-ramdisk.img \
  out/cepheus/boot/boot-cepheus-gpu.img \
  --metal-bundle out/cepheus/metal/CepheusMetal.bundle \
  --gpu-mode 0 --metal-mode 2

# 4. RAM-boot (never flash) & reboot back to fastboot hands-free
fastboot -s e42cbdfc boot out/cepheus/boot/boot-cepheus-gpu.img
python3 -c 'import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.sendto(b"g fastboot\n", ("192.168.7.2", 5141))'
```

## Notes & Security
- Qualcomm proprietary firmware (`inputs/cepheus/fw/*`: `a640_gmu.bin`, `a630_sqe.fw`, `a640_zap.elf`) is verified by SHA-256 at pack and boot time and is strictly excluded from git.
- `cepheusmetal=2` leaves CoreAnimation on CPU after running the 5/5 acceptance suite so the desktop remains 100% stable and usable.

## Next Milestone (Stage 4 — Full CoreAnimation GPU Rendering, `cepheusmetal=3`)
- Implement `MTLRenderPipelineState` / `MTLRenderCommandEncoder` / `MTLLibrary` backed by an **AIR → NIR → IR3** shader compiler (referencing `UniXNU/NativeMetal` and Mesa Freedreno `ir3`).
- Emit A640 3D draw state (`SP_VS`/`SP_FS`, `VPC`, `GRAS`, `RB_MRT`, `TPL1` samplers/descriptors, sysmem/GMEM binning) to drive `backboardd` / `SpringBoard` UI compositing directly on the Adreno 640.
