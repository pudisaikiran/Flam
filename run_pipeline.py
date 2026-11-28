"""CLI entrypoint for the Flam Indic corpus curation pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pipeline.config import PipelineConfig
from pipeline.runner import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, redact PII, and check eval contamination on a raw corpus."
    )
    parser.add_argument("raw_dir", type=Path, help="Input directory containing raw downloaded files")
    parser.add_argument("out_dir", type=Path, help="Output directory for clean shards, ledger, eval, and manifest")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path(os.environ["EVAL_FILE"]) if os.environ.get("EVAL_FILE") else None,
        help="Optional existing eval.jsonl path for contamination checking (e.g. during follow-up)",
    )
    parser.add_argument(
        "--build-eval",
        action="store_true",
        help="Force holding out ~200 eval items even on small corpora",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=float(os.environ.get("NEAR_DUP_THRESHOLD", PipelineConfig.near_dup_threshold)),
        help="Jaccard threshold for MinHash LSH near-duplicate removal",
    )
    parser.add_argument(
        "--contamination-threshold",
        type=float,
        default=float(
            os.environ.get("CONTAMINATION_THRESHOLD", PipelineConfig.contamination_jaccard_threshold)
        ),
        help="Jaccard threshold for near-copy contamination detection",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=int(os.environ.get("SHARD_SIZE", PipelineConfig.shard_size)),
        help="Maximum documents per output *.jsonl.gz shard",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=int(os.environ.get("CHECKPOINT_INTERVAL", PipelineConfig.checkpoint_interval)),
        help="Number of input records per atomic checkpoint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("SEED", PipelineConfig.seed)),
        help="Deterministic seed for MinHash LSH and eval holdout",
    )
    parser.add_argument(
        "--stop-after-chunks",
        type=int,
        default=None,
        help="Testing hook: simulate an interruption after N chunks",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig(
        seed=args.seed,
        shard_size=args.shard_size,
        checkpoint_interval=args.checkpoint_interval,
        near_dup_threshold=args.near_dup_threshold,
        contamination_jaccard_threshold=args.contamination_threshold,
    )

    manifest = run_pipeline(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        config=cfg,
        eval_file=args.eval_file,
        build_eval=True if args.build_eval else None,
        stop_after_chunks=args.stop_after_chunks,
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

