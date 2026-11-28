"""Extract a deterministic 1,000-row random sample from <out_dir>/clean/*.jsonl.gz."""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path


def sample_clean_output(out_dir: Path, sample_path: Path, n: int = 1000, seed: int = 42) -> int:
    clean_dir = out_dir / "clean"
    shards = sorted(clean_dir.glob("part-*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No clean shards found in {clean_dir}")

    # Deterministic reservoir sampling (Algorithm R) so we never load all shards into memory
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0

    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if seen < n:
                    reservoir.append(s)
                else:
                    j = rng.randint(0, seen)
                    if j < n:
                        reservoir[j] = s
                seen += 1

    # Sort deterministically by doc id so output order is clean and reproducible
    parsed = [json.loads(r) for r in reservoir]
    parsed.sort(key=lambda row: row["id"])

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("wt", encoding="utf-8", newline="\n") as out:
        for row in parsed:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(parsed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create 1,000-row random sample from clean output.")
    parser.add_argument("out_dir", type=Path, help="Pipeline output directory containing clean/")
    parser.add_argument("--out-file", type=Path, default=Path("sample_1000.jsonl"))
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    count = sample_clean_output(args.out_dir, args.out_file, n=args.n, seed=args.seed)
    print(f"Wrote {count} sampled rows to {args.out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

