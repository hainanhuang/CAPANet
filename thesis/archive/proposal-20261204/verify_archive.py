#!/usr/bin/env python3
"""Verify this archive's bytes; optionally compare them with the source tree."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside declared root: {relative}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    seal = json.loads((base / "seal.json").read_text())
    for name, expected in seal["sha256"].items():
        path = inside(base, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Metadata mismatch: {name}")
    manifest = json.loads((base / "manifest.json").read_text())
    entries = manifest["files"]
    names = [item["archive_path"] for item in entries]
    if len(names) != len(set(names)) or len(entries) != manifest["file_count"]:
        raise ValueError("Invalid or duplicate manifest entries")
    actual = {p.relative_to(base).as_posix()
              for p in (base / "snapshot").rglob("*") if p.is_file()}
    if actual != set(names):
        raise ValueError("Snapshot file inventory differs from manifest")
    total = 0
    for item in entries:
        path = inside(base, item["archive_path"])
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Snapshot mismatch: {item['archive_path']}")
        total += item["bytes"]
        if args.source_root:
            source = inside(args.source_root, item["source_path"])
            if not source.is_file() or digest(source) != item["sha256"]:
                raise ValueError(f"Source differs: {item['source_path']}")
    if total != manifest["total_bytes"]:
        raise ValueError("Total byte count differs from manifest")
    print(f"PASS archive: {len(entries)} snapshot files, {total} bytes; metadata and SHA-256 match")
    if args.source_root:
        print("PASS source: all archived files match the supplied source tree")
    print("Integrity only: checkpoints/logs and historical result-to-run mapping remain incomplete.")


if __name__ == "__main__":
    main()
