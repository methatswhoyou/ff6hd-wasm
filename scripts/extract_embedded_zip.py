#!/usr/bin/env python3
"""Safely extract the embedded ZIP archive from work/bin/ff6hd into extracted/."""
import io
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
BIN_PATH = ROOT / "work" / "bin" / "ff6hd"
OUT_DIR = ROOT / "extracted"
MANIFEST_PATH = ROOT / "analysis" / "extracted_manifest.json"


def main() -> None:
    data = BIN_PATH.read_bytes()
    eocd = data.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError("No ZIP End-of-Central-Directory record found in binary")

    comment_len = int.from_bytes(data[eocd + 20 : eocd + 22], "little")
    zip_end = eocd + 22 + comment_len
    zip_data = data[:zip_end]

    with zipfile.ZipFile(io.BytesIO(zip_data), "r") as zf:
        infos = zf.infolist()
        out_root = OUT_DIR.resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        entries = []
        ext_counts: Counter[str] = Counter()
        total_uncompressed = 0

        for info in infos:
            if info.is_dir():
                continue
            target = (out_root / info.filename).resolve()
            if out_root not in target.parents and target != out_root:
                raise RuntimeError(f"Refusing path traversal entry: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            content = zf.read(info.filename)
            target.write_bytes(content)

            ext = target.suffix.lstrip(".") if target.suffix else "(none)"
            ext_counts[ext] += 1
            total_uncompressed += len(content)
            entries.append({
                "path": info.filename,
                "size": len(content),
                "compressed_size": info.compress_size,
                "crc32": f"{info.CRC:08x}",
                "ext": ext,
            })

    manifest = {
        "source_binary": str(BIN_PATH),
        "zip_eocd_offset": eocd,
        "zip_end_offset": zip_end,
        "total_files": len(entries),
        "total_uncompressed_bytes": total_uncompressed,
        "counts_by_ext": dict(sorted(ext_counts.items())),
        "entries": entries,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Extracted {len(entries)} files ({total_uncompressed:,} bytes) to {OUT_DIR}")
    print("Counts by extension:", dict(sorted(ext_counts.items())))


if __name__ == "__main__":
    main()
