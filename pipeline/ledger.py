"""Atomic file writes, sharded JSONL.GZ output, ledger serialization, and manifest output."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Iterable


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a temp file in the same directory and atomically rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    count = 0
    with tmp.open("wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return count


def atomic_write_jsonl_gz(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    count = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def write_clean_shards(clean_dir: Path, records: Iterable[dict], shard_size: int) -> list[str]:
    """Write sharded *.jsonl.gz files atomically and remove any stale extra shards."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    written_shards: list[str] = []
    batch: list[dict] = []
    shard_idx = 0

    for row in records:
        batch.append(row)
        if len(batch) >= shard_size:
            shard_name = f"part-{shard_idx:05d}.jsonl.gz"
            atomic_write_jsonl_gz(clean_dir / shard_name, batch)
            written_shards.append(shard_name)
            batch.clear()
            shard_idx += 1

    if batch or shard_idx == 0:
        shard_name = f"part-{shard_idx:05d}.jsonl.gz"
        atomic_write_jsonl_gz(clean_dir / shard_name, batch)
        written_shards.append(shard_name)

    # Remove stale shard files from any prior run with more shards
    for p in clean_dir.glob("part-*.jsonl.gz"):
        if p.name not in written_shards:
            p.unlink(missing_ok=True)
    for tmp in clean_dir.glob(".*.tmp*"):
        tmp.unlink(missing_ok=True)

    return written_shards

