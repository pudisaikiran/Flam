"""Print a compact summary of manifest.json & dropped examples to fill DECISIONS.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize pipeline run for DECISIONS.md")
    parser.add_argument("out_dir", type=Path, help="Output directory from run_pipeline.py")
    args = parser.parse_args()

    manifest_path = args.out_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("=== INPUT FILES ===")
    for f in m["input_files"]:
        print(f"  {f['path']}: {f['size_bytes']} bytes, sha256={f['sha256'][:16]}...")

    print("\n=== SOURCES ===")
    for src, stats in m["sources"].items():
        print(f"  {src}: input={stats['input_docs']}, kept={stats['kept_docs']}")

    print("\n=== READER ===")
    print(" ", m["reader"])

    print("\n=== FUNNEL BY LANGUAGE ===")
    for stage, counts in m["counts"]["funnel_by_language"].items():
        total = sum(counts.values())
        print(f"  {stage:22s}: {counts} (total={total})")

    print("\n=== DROP REASONS ===")
    for reason, cnt in m["counts"]["drop_reasons"].items():
        print(f"  {reason}: {cnt}")

    print("\n=== PII REDACTIONS ===")
    print(" ", m["counts"]["pii_redactions"])

    print("\n=== EVAL & CONTAMINATION ===")
    print(" ", m["eval"])

    print("\n=== NEAR-THRESHOLD DEDUP PAIRS ===")
    for p in m["diagnostics"]["near_threshold_dedup_pairs"][:5]:
        print(f"  jaccard={p['jaccard']} decision={p['decision']} ({p['doc_id']} vs {p['other_id']})")
        print(f"    A: {p['doc_preview']}")
        print(f"    B: {p['other_preview']}")

    print("\n=== REJECTED CONTAMINATION CANDIDATES ===")
    for c in m["diagnostics"]["rejected_contamination_candidates"][:5]:
        print(
            f"  eval={c['eval_id']} train={c['train_id']} jaccard={c['jaccard']} "
            f"overlap={c['token_overlap']} reason={c['reason']}"
        )
        print(f"    eval : {c['eval_preview']}")
        print(f"    train: {c['train_preview']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

