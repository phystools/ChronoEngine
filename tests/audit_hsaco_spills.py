#!/usr/bin/env python3
"""Zero-Dependency Static AMDGPU HSACO Register & Spill Auditor.

Handles both Clang Offload Bundles (`__CLANG_OFFLOAD_BUNDLE__`) and raw AMDGPU ELFs.
Directly decodes the `AMDGPU` `.note` MsgPack metadata in pure Python (zero `llvm-readobj`
dependency!) to report exact per-kernel:
  - `private_segment_fixed_size` (register spill bytes — MUST be 0!)
  - `vgpr_count`, `sgpr_count`, `group_segment_fixed_size` (LDS bytes)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
from typing import Any


def _decode_msgpack(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]; return buf[pos + 1 : pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, pos)[0]; return buf[pos + 2 : pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, pos)[0]; return buf[pos + 4 : pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xD9:
        n = buf[pos]; return buf[pos + 1 : pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, pos)[0]; return buf[pos + 2 : pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, pos)[0]; return buf[pos + 4 : pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]; pos += 2
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]; pos += 4
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]; pos += 2
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]; pos += 4
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at {pos - 1}")


def _extract_amdgpu_metadata(hsaco_bytes: bytes) -> dict[str, Any]:
    # Find NT_AMDGPU_METADATA note header: namesz=7, descsz=..., type=32, name=b"AMDGPU\x00\x00"
    needle = b"AMDGPU\x00"
    idx = 0
    while True:
        p = hsaco_bytes.find(needle, idx)
        if p < 0:
            break
        if p >= 12:
            namesz, descsz, ntype = struct.unpack_from("<III", hsaco_bytes, p - 12)
            if namesz == 7 and ntype == 32 and descsz > 0 and p + 8 + descsz <= len(hsaco_bytes):
                desc = hsaco_bytes[p + 8 : p + 8 + descsz]
                val, _ = _decode_msgpack(desc, 0)
                if isinstance(val, dict) and "amdhsa.kernels" in val:
                    return val
        idx = p + 1
    raise RuntimeError("No AMDGPU MsgPack metadata note found in HSACO")


def audit_hsaco(hsaco_path: Path, fail_on_spill: bool = True, show_all: bool = False) -> int:
    meta = _extract_amdgpu_metadata(hsaco_path.read_bytes())
    raw_kernels = meta.get("amdhsa.kernels", [])
    kernels: list[tuple[str, int, int, int, int]] = []
    for k in raw_kernels:
        kernels.append((
            str(k.get(".name", "?")),
            int(k.get(".private_segment_fixed_size", 0)),
            int(k.get(".vgpr_count", 0)),
            int(k.get(".sgpr_count", 0)),
            int(k.get(".group_segment_fixed_size", 0)),
        ))

    spills = [k for k in kernels if k[1] > 0]
    print(f"[HSACO AUDIT] {hsaco_path.name}: {len(kernels)} kernels, {len(spills)} with spill > 0B")
    for k in kernels:
        if show_all or k[0].startswith("chrono_ml_") or k[1] > 0:
            tag = "SPILL!" if k[1] > 0 else "OK"
            print(f"  [{tag:6s}] {k[0]:36s} spill={k[1]:4d}B  vgpr={k[2]:3d}  sgpr={k[3]:3d}  lds={k[4]:5d}B")
    if fail_on_spill and spills:
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Dependency Static AMDGPU HSACO Register & Spill Auditor")
    ap.add_argument("hsaco", type=Path)
    ap.add_argument("--allow-spill", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    return audit_hsaco(args.hsaco, fail_on_spill=not args.allow_spill, show_all=args.all)


if __name__ == "__main__":
    raise SystemExit(main())
