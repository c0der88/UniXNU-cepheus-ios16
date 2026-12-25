#!/usr/bin/env python3
"""Build a firmware-RAMDisk-enabled Adreno 640 test boot image.

Takes a proven Aloha v0 boot image (e.g. out/cepheus/boot/boot-cepheus-ios16.img),
replaces the XNU kernel with the GPU-enabled kernel, embeds the locally staged
Adreno 640 firmware blobs (a640_gmu.bin, a630_sqe.fw, a640_zap.elf) into
Payloads/gpu-fw.img (exact 0x40000 bytes), adds a 16-byte zero RAMDisk slot to
ADT /chosen/memory-map (required by DarwinBoot), adds initrd + cepheusgpu=0
cepheusmetal=1 to unixnu.toml, updates the Aloha 8-byte SHA-1 boot ID, and
verifies every file inside the FAT32 GUACESP payload.

Usage:
    python3 scripts/make-gpu-boot.py SOURCE.img KERNEL.macho FW_DIR OUT_FW.img OUT_BOOT.img
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adt  # noqa: E402

FW_TOTAL = 0x40000
FW_SPECS = (
    ("a640_gmu.bin", 0x10000, 37680,
     "3ff0c02708bbe78641db887fa62f3a7f9337934d0c2ce0b961ef7c43172591d2"),
    ("a630_sqe.fw", 0x20000, 32304,
     "a0e1b583f620fabe32729ce367959d1960638663244d7d0cfc21b9a5215a018b"),
    ("a640_zap.elf", 0x30000, 14256,
     "74a948e84f0aac830b314ed05d26006b3571c9a3f90600c708ca76c25612660d"),
)


def mcopy(fat: Path, src: str, dst: str, overwrite: bool = False) -> None:
    cmd = ["mcopy"]
    if overwrite:
        cmd.append("-o")
    cmd += ["-i", str(fat), str(src), str(dst)]
    subprocess.run(cmd, check=True)


def build_fw_ramdisk(fw_dir: Path, out_fw: Path) -> bytes:
    buf = bytearray(FW_TOTAL)
    for name, off, size, expected_sha in FW_SPECS:
        data = (fw_dir / name).read_bytes()
        if len(data) != size:
            raise SystemExit(f"{name}: size {len(data)} != expected {size}")
        got_sha = hashlib.sha256(data).hexdigest()
        if got_sha != expected_sha:
            raise SystemExit(f"{name}: sha256 {got_sha} != expected {expected_sha}")
        buf[off:off + size] = data
    out_fw.parent.mkdir(parents=True, exist_ok=True)
    out_fw.write_bytes(buf)
    print(f"Built {out_fw} ({len(buf)} B, SHA256={hashlib.sha256(buf).hexdigest()})")
    return bytes(buf)


def build_hfs_dev_ramdisk(fw_dir: Path, bundle_dir: Path, out_fw: Path) -> bytes:
    if not bundle_dir.is_dir():
        raise SystemExit(f"missing metal bundle dir: {bundle_dir}")
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "stage"
        fw_stage = stage / "fw"
        fw_stage.mkdir(parents=True)
        for name, _, size, expected_sha in FW_SPECS:
            data = (fw_dir / name).read_bytes()
            if len(data) != size:
                raise SystemExit(f"{name}: size {len(data)} != expected {size}")
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != expected_sha:
                raise SystemExit(f"{name}: sha256 {got_sha} != expected {expected_sha}")
            (fw_stage / name).write_bytes(data)
        shutil.copytree(bundle_dir, stage / bundle_dir.name, symlinks=True)
        test_mtlb = bundle_dir.parent / "test-shaders.metallib"
        if test_mtlb.is_file():
            shutil.copy2(test_mtlb, stage / "test-shaders.metallib")
            print(f"Staged {test_mtlb.name} ({test_mtlb.stat().st_size} B) into /Developer")
        total_bytes = sum(f.stat().st_size for f in stage.rglob("*") if f.is_file())
        size_mb = max(8, ((total_bytes + 4 * 1024 * 1024 - 1) // (1024 * 1024) + 3) & ~3)
        dmg = Path(td) / "dev.dmg"
        subprocess.run([
            "hdiutil", "create",
            "-srcfolder", str(stage),
            "-fs", "HFS+",
            "-format", "UDRW",
            "-layout", "NONE",
            "-volname", "CepheusDev",
            "-size", f"{size_mb}m",
            "-ov",
            str(dmg),
        ], check=True)
        raw = dmg.read_bytes()
    out_fw.parent.mkdir(parents=True, exist_ok=True)
    out_fw.write_bytes(raw)
    print(f"Built HFS+ /Developer RAMDisk {out_fw} ({len(raw)} B, SHA256={hashlib.sha256(raw).hexdigest()})")
    return raw


def ensure_ramdisk_prop(raw_adt: bytes) -> bytes:
    root, end = adt.parse(raw_adt)
    if end != len(raw_adt):
        raise SystemExit(f"ADT trailing bytes: parsed {end} of {len(raw_adt)}")
    chosen = next((c for c in root.children if c.name == "chosen"), None)
    if chosen is None:
        raise SystemExit("ADT missing /chosen node")
    mmap = next((c for c in chosen.children if c.name == "memory-map"), None)
    if mmap is None:
        raise SystemExit("ADT missing /chosen/memory-map node")
    existing = mmap.prop("RAMDisk")
    if existing is None:
        mmap.props.append(("RAMDisk", 0, struct.pack("<QQ", 0, 0)))
    elif existing != struct.pack("<QQ", 0, 0):
        raise SystemExit(f"ADT /chosen/memory-map/RAMDisk already non-zero: {existing.hex()}")
    out = adt.serialize(root)
    # Round-trip verify
    root2, end2 = adt.parse(out)
    assert end2 == len(out), (end2, len(out))
    c2 = next(c for c in root2.children if c.name == "chosen")
    m2 = next(c for c in c2.children if c.name == "memory-map")
    assert m2.prop("RAMDisk") == struct.pack("<QQ", 0, 0)
    return out


def update_config(text: str, gpu_mode: int, metal_mode: int) -> str:
    # Ensure initrd = "Payloads/gpu-fw.img" under [[entry]]
    if 'initrd = "Payloads/gpu-fw.img"' not in text:
        new_text, n = re.subn(
            r'^(path = "Payloads/kernel\.macho")$',
            r'\1\ninitrd = "Payloads/gpu-fw.img"',
            text,
            flags=re.M,
        )
        if n != 1:
            raise SystemExit(f"expected 1 kernel path line in unixnu.toml, got {n}")
        text = new_text

    # Update args line
    m = re.search(r'^args = "([^"\n]*)"$', text, flags=re.M)
    if not m:
        raise SystemExit("expected 1 args line in unixnu.toml")
    tokens = [
        t for t in m.group(1).split()
        if not t.startswith("cepheusgpu=")
        and not t.startswith("cepheusmetal=")
        and not t.startswith("sweetfb_hz=")
    ]
    tokens += [f"cepheusgpu={gpu_mode}", f"cepheusmetal={metal_mode}", "sweetfb_hz=60"]
    new_line = " ".join(tokens)
    if len(new_line) > 1000:
        raise SystemExit(f"args too long ({len(new_line)} > 1000)")
    text, n = re.subn(r'^args = "[^"\n]*"$', f'args = "{new_line}"', text, flags=re.M)
    if n != 1:
        raise SystemExit(f"expected 1 args replacement, got {n}")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("kernel", type=Path)
    p.add_argument("fw_dir", type=Path)
    p.add_argument("out_fw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu-mode", type=int, default=0, choices=(0, 1))
    p.add_argument("--metal-mode", type=int, default=1, choices=(0, 1, 2, 3))
    p.add_argument("--metal-bundle", type=Path, default=None,
                   help="Pack HFS+ /Developer RAMDisk containing this .bundle + fw/")
    args = p.parse_args()

    if args.metal_bundle is not None:
        fw_bytes = build_hfs_dev_ramdisk(args.fw_dir, args.metal_bundle, args.out_fw)
    else:
        fw_bytes = build_fw_ramdisk(args.fw_dir, args.out_fw)
    kernel_bytes = args.kernel.read_bytes()
    if len(kernel_bytes) < 2_000_000 or kernel_bytes[:4] != bytes.fromhex("cffaedfe"):
        raise SystemExit("not a valid arm64 Mach-O kernel")
    for marker in (b"CEPHEUS GPU:", b"CEPHEUS METAL: IOAcceleratorES published"):
        if marker not in kernel_bytes:
            raise SystemExit(f"kernel missing marker: {marker!r}")

    src = args.source.read_bytes()
    if src[:8] != b"ANDROID!":
        raise SystemExit("expected Android boot image v0")
    k, _, r, _, second, _, _, page = struct.unpack_from("<8I", src, 8)
    if page != 4096 or second or struct.unpack_from("<I", src, 40)[0]:
        raise SystemExit("unsupported Aloha boot image layout")
    off = page + ((k + page - 1) // page) * page
    sizes = struct.pack("<III", k, r, second)
    old_fat = src[off:off + r]
    if src[576:584] != hashlib.sha1(src[page:page + k] + old_fat + sizes).digest()[:8]:
        raise SystemExit("source Aloha 8-byte boot id mismatch")

    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        fat = w / "fat.img"
        fat.write_bytes(old_fat)
        mcopy(fat, "::/EFI/UniXNU/Payloads/kernel.macho.adt", w / "adt-in")
        mcopy(fat, "::/EFI/UniXNU/unixnu.toml", w / "cfg-in")

        adt_out = ensure_ramdisk_prop((w / "adt-in").read_bytes())
        (w / "adt-out").write_bytes(adt_out)
        cfg_out = update_config((w / "cfg-in").read_text(), args.gpu_mode, args.metal_mode)
        (w / "cfg-out").write_text(cfg_out)

        mcopy(fat, args.kernel, "::/EFI/UniXNU/Payloads/kernel.macho", overwrite=True)
        mcopy(fat, w / "adt-out", "::/EFI/UniXNU/Payloads/kernel.macho.adt", overwrite=True)
        mcopy(fat, args.out_fw, "::/EFI/UniXNU/Payloads/gpu-fw.img", overwrite=True)
        mcopy(fat, w / "cfg-out", "::/EFI/UniXNU/unixnu.toml", overwrite=True)

        # Read-back verification of all 4 files
        mcopy(fat, "::/EFI/UniXNU/Payloads/kernel.macho", w / "k-chk")
        mcopy(fat, "::/EFI/UniXNU/Payloads/kernel.macho.adt", w / "adt-chk")
        mcopy(fat, "::/EFI/UniXNU/Payloads/gpu-fw.img", w / "fw-chk")
        mcopy(fat, "::/EFI/UniXNU/unixnu.toml", w / "cfg-chk")
        assert (w / "k-chk").read_bytes() == kernel_bytes, "kernel readback mismatch"
        assert (w / "adt-chk").read_bytes() == adt_out, "ADT readback mismatch"
        assert (w / "fw-chk").read_bytes() == fw_bytes, "gpu-fw readback mismatch"
        assert (w / "cfg-chk").read_text() == cfg_out, "unixnu.toml readback mismatch"
        payload = fat.read_bytes()
        assert len(payload) == r, f"FAT size changed: {len(payload)} != {r}"

    boot = bytearray(src)
    boot[off:off + r] = payload
    boot[576:584] = hashlib.sha1(src[page:page + k] + payload + sizes).digest()[:8]
    assert boot[:576] == src[:576] and boot[584:off] == src[584:off]
    assert boot[off + r:] == src[off + r:]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(boot)
    print(f"Wrote {args.output} ({len(boot)} B)")
    print(f"SHA256: {hashlib.sha256(boot).hexdigest()}")
    print("--- unixnu.toml ---")
    print(cfg_out.strip())


if __name__ == "__main__":
    main()
