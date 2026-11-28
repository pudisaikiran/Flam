"""End-to-end streaming, deterministic, restart-safe pipeline orchestrator."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from .config import PipelineConfig
from .contamination import EvalItem, build_eval_holdout, check_contamination, load_eval_file
from .dedup import DedupIndex
from .langid import detect_language
from .ledger import (
    atomic_write_bytes,
    atomic_write_jsonl,
    atomic_write_jsonl_gz,
    atomic_write_text,
    write_clean_shards,
)
from .normalizer import normalize_text
from .pii import redact_pii
from .quality import evaluate_quality
from .reader import ReaderStats, discover_input_files, stream_raw_directory

LANGS = ("hi", "hi-Latn", "en", "other")


def _new_funnel() -> dict[str, dict[str, int]]:
    stages = ("input_lang", "after_quality", "after_dedup", "after_contamination")
    return {st: {lg: 0 for lg in LANGS} for st in stages}


def _config_fingerprint(config: PipelineConfig, file_hashes: dict[str, str], eval_hash: str) -> str:
    payload = {
        "config": asdict(config),
        "file_hashes": file_hashes,
        "eval_hash": eval_hash,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _cleanup_temp_files(state_dir: Path) -> None:
    for p in state_dir.glob(".*.tmp*"):
        p.unlink(missing_ok=True)


def run_pipeline(
    raw_dir: Path,
    out_dir: Path,
    config: PipelineConfig,
    eval_file: Path | None = None,
    build_eval: bool | None = None,
    stop_after_chunks: int | None = None,
) -> dict:
    """
    Execute all stages cleanly with atomic checkpointing per chunk.
    If killed mid-run and restarted with the same input & config, produces identical outputs.
    """
    raw_dir = raw_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = out_dir / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_temp_files(state_dir)

    # Pre-compute sorted input file hashes for manifest & checkpoint validation
    input_files = discover_input_files(raw_dir)
    if not input_files:
        raise FileNotFoundError(f"No supported raw data files found in {raw_dir}")

    # Resolve eval strategy before fingerprinting
    eval_out_path = out_dir / "eval.jsonl"
    eval_items: list[EvalItem] = []
    held_out_raw_ids: set[str] = set()
    eval_source_desc = "none"

    if eval_file is not None and eval_file.exists():
        eval_items = load_eval_file(eval_file)
        eval_source_desc = f"external:{eval_file.name}"
    elif build_eval is True or (build_eval is None and not eval_out_path.exists()):
        # Check if corpus is large enough for automatic holdout; otherwise check if repo eval exists
        approx_count = 0
        for _ in stream_raw_directory(raw_dir, config):
            approx_count += 1
            if approx_count >= config.min_docs_for_auto_holdout:
                break

        if build_eval is True or approx_count >= config.min_docs_for_auto_holdout:
            eval_items = build_eval_holdout(
                raw_dir, config, config.eval_target_hi, config.eval_target_hi_latn
            )
            held_out_raw_ids = {ev.raw_doc_id for ev in eval_items if ev.raw_doc_id}
            eval_source_desc = "auto_holdout"
        else:
            eval_source_desc = "skipped_small_corpus"
    elif eval_out_path.exists():
        eval_items = load_eval_file(eval_out_path)
        held_out_raw_ids = {ev.raw_doc_id for ev in eval_items if ev.raw_doc_id}
        eval_source_desc = "existing_out_eval"

    eval_rows = [
        {
            "eval_id": ev.eval_id,
            "text": ev.text,
            "lang": ev.lang,
            "source": ev.source,
            "raw_doc_id": ev.raw_doc_id,
        }
        for ev in eval_items
    ]
    eval_bytes = (
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + ("\n" if eval_rows else "")
    ).encode("utf-8")
    eval_hash = hashlib.sha256(eval_bytes).hexdigest()

    # Compute raw file hashes quickly via ReaderStats in a first metadata pass or on-the-fly
    from .reader import compute_file_sha256

    file_hashes = {
        p.relative_to(raw_dir).as_posix(): compute_file_sha256(p) for p in input_files
    }
    fingerprint = _config_fingerprint(config, file_hashes, eval_hash)

    meta_path = state_dir / "meta.json"
    resume_chunk = -1
    if meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_meta = {}
        if prev_meta.get("fingerprint") == fingerprint:
            # Find highest contiguous committed chunk
            while (state_dir / f"ckpt_{resume_chunk + 1:05d}.pkl").exists():
                resume_chunk += 1
        else:
            # Input or config changed -> clean stale state
            shutil.rmtree(state_dir)
            state_dir.mkdir(parents=True, exist_ok=True)

    if not meta_path.exists():
        atomic_write_text(
            meta_path,
            json.dumps({"fingerprint": fingerprint, "eval_source": eval_source_desc}, indent=2),
        )

    # Atomically write eval.jsonl before processing
    atomic_write_bytes(eval_out_path, eval_bytes)

    # Restore state if resuming from checkpoint
    if resume_chunk >= 0:
        ckpt_path = state_dir / f"ckpt_{resume_chunk:05d}.pkl"
        with ckpt_path.open("rb") as f:
            state = pickle.load(f)
        dedup_index: DedupIndex = state["dedup_index"]
        funnel: dict[str, dict[str, int]] = state["funnel"]
        drop_reasons: dict[str, int] = state["drop_reasons"]
        pii_totals: dict[str, int] = state["pii_totals"]
        source_stats: dict[str, dict[str, int]] = state["source_stats"]
        records_processed = state["records_processed"]
        # Ensure checkpoint config matches
        dedup_index.config = config
    else:
        dedup_index = DedupIndex(config=config)
        funnel = _new_funnel()
        drop_reasons = {}
        pii_totals = {"email": 0, "aadhaar": 0, "pan": 0, "phone": 0}
        source_stats = {}
        records_processed = 0

    reader_stats = ReaderStats()
    chunk_size = config.checkpoint_interval
    current_chunk = resume_chunk + 1
    skip_until = records_processed

    clean_buf: list[dict] = []
    ledger_buf: list[dict] = []
    chunks_executed_this_run = 0

    def _commit_chunk(chunk_idx: int) -> None:
        atomic_write_jsonl_gz(state_dir / f"clean_{chunk_idx:05d}.jsonl.gz", clean_buf)
        atomic_write_jsonl(state_dir / f"ledger_{chunk_idx:05d}.jsonl", ledger_buf)
        ckpt_payload = {
            "dedup_index": dedup_index,
            "funnel": funnel,
            "drop_reasons": drop_reasons,
            "pii_totals": pii_totals,
            "source_stats": source_stats,
            "records_processed": records_processed,
        }
        atomic_write_bytes(state_dir / f"ckpt_{chunk_idx:05d}.pkl", pickle.dumps(ckpt_payload))
        clean_buf.clear()
        ledger_buf.clear()

    for idx, rec in enumerate(stream_raw_directory(raw_dir, config, reader_stats)):
        if idx < skip_until:
            continue

        src_info = source_stats.setdefault(rec.source, {"input_docs": 0, "kept_docs": 0})
        src_info["input_docs"] += 1

        if rec.doc_id in held_out_raw_ids:
            drop_reasons["held_out_for_eval"] = drop_reasons.get("held_out_for_eval", 0) + 1
            ledger_buf.append(
                {
                    "id": rec.doc_id,
                    "status": "dropped",
                    "stage": "eval_holdout",
                    "reason": "held_out_for_eval",
                    "dup_of": None,
                }
            )
        else:
            # Stage 2: Normalize
            norm_text = normalize_text(rec.text)

            # Stage 3: Language ID (never trust source labels)
            lang = detect_language(norm_text, config)
            funnel["input_lang"][lang] += 1

            # Stage 4: Quality filter
            keep_q, q_reason = evaluate_quality(norm_text, config)
            if not keep_q:
                drop_reasons[q_reason] = drop_reasons.get(q_reason, 0) + 1
                ledger_buf.append(
                    {
                        "id": rec.doc_id,
                        "status": "dropped",
                        "stage": "quality",
                        "reason": q_reason,
                        "dup_of": None,
                    }
                )
            else:
                funnel["after_quality"][lang] += 1

                # Stage 5: Exact + Near-duplicate deduplication
                keep_d, d_reason, dup_of = dedup_index.check_and_add(rec.doc_id, norm_text)
                if not keep_d:
                    drop_reasons[d_reason] = drop_reasons.get(d_reason, 0) + 1
                    ledger_buf.append(
                        {
                            "id": rec.doc_id,
                            "status": "dropped",
                            "stage": "dedup",
                            "reason": d_reason,
                            "dup_of": dup_of,
                        }
                    )
                else:
                    funnel["after_dedup"][lang] += 1

                    # Stage 6: PII redaction
                    redacted_text, pii_counts = redact_pii(norm_text)
                    for k, v in pii_counts.items():
                        pii_totals[k] += v

                    clean_buf.append(
                        {
                            "id": rec.doc_id,
                            "text": redacted_text,
                            "lang": lang,
                            "source": rec.source,
                        }
                    )
                    ledger_buf.append(
                        {
                            "id": rec.doc_id,
                            "status": "kept",
                            "stage": "clean",
                            "reason": "ok",
                            "dup_of": None,
                        }
                    )

        records_processed += 1

        if len(ledger_buf) >= chunk_size:
            _commit_chunk(current_chunk)
            current_chunk += 1
            chunks_executed_this_run += 1
            print(f"[pipeline] checkpoint {current_chunk}: processed {records_processed} records", file=sys.stderr, flush=True)
            if stop_after_chunks is not None and chunks_executed_this_run >= stop_after_chunks:
                raise KeyboardInterrupt(
                    f"Simulated interruption after {chunks_executed_this_run} chunk(s)"
                )

    if ledger_buf:
        _commit_chunk(current_chunk)
        current_chunk += 1

    # Stage 7: Streaming contamination check against eval_items
    def _iter_chunk_clean_records():
        for c_idx in range(current_chunk):
            c_path = state_dir / f"clean_{c_idx:05d}.jsonl.gz"
            if not c_path.exists():
                continue
            with gzip.open(c_path, "rt", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        yield json.loads(ln)

    contamination_rows, leaking_train_map, rejected_candidates = check_contamination(
        _iter_chunk_clean_records(), eval_items, config
    )

    final_kept_count = 0

    def _iter_final_clean():
        nonlocal final_kept_count
        for row in _iter_chunk_clean_records():
            tid = row["id"]
            if tid in leaking_train_map:
                ev_id, method = leaking_train_map[tid]
                reason = f"leaked_eval:{method}"
                drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
                continue
            final_kept_count += 1
            funnel["after_contamination"][row["lang"]] += 1
            source_stats.setdefault(row["source"], {"input_docs": 0, "kept_docs": 0})
            source_stats[row["source"]]["kept_docs"] += 1
            yield row

    # Write final clean shards atomically in streaming batches
    shards = write_clean_shards(out_dir / "clean", _iter_final_clean(), config.shard_size)

    # Assemble and write final ledger atomically (updating any leaked rows)
    def _iter_final_ledger():
        for c_idx in range(current_chunk):
            l_path = state_dir / f"ledger_{c_idx:05d}.jsonl"
            if not l_path.exists():
                continue
            with l_path.open("rt", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    entry = json.loads(ln)
                    tid = entry["id"]
                    if entry["status"] == "kept" and tid in leaking_train_map:
                        ev_id, method = leaking_train_map[tid]
                        entry["status"] = "dropped"
                        entry["stage"] = "contamination"
                        entry["reason"] = f"leaked_eval:{method}"
                        entry["dup_of"] = ev_id
                    yield entry

    ledger_rows_written = atomic_write_jsonl(out_dir / "ledger.jsonl", _iter_final_ledger())
    atomic_write_jsonl(out_dir / "contamination.jsonl", contamination_rows)

    # Write diagnostics for DECISIONS.md (near-threshold dedup pairs + rejected contamination matches)
    near_pairs_dicts = [
        {
            "doc_id": p.doc_id,
            "other_id": p.other_id,
            "jaccard": p.jaccard,
            "decision": p.decision,
            "doc_preview": p.doc_preview,
            "other_preview": p.other_preview,
        }
        for p in dedup_index.near_threshold_pairs
    ]

    manifest = {
        "sources": source_stats,
        "input_files": [
            {
                "path": rel,
                "sha256": reader_stats.file_hashes.get(rel, file_hashes.get(rel)),
                "size_bytes": reader_stats.file_sizes.get(rel, 0),
            }
            for rel in sorted(file_hashes)
        ],
        "thresholds": asdict(config),
        "reader": {
            "total_records_parsed": reader_stats.total_records_seen,
            "skipped_malformed": reader_stats.skipped_malformed,
            "skip_reasons": reader_stats.skip_reasons,
        },
        "eval": {
            "purpose": "Hindi and Hinglish language-ID and fluency on held-out natural text.",
            "source": eval_source_desc,
            "eval_count": len(eval_items),
            "eval_sha256": eval_hash,
            "affected_eval_items": len(contamination_rows),
            "removed_train_docs": len(leaking_train_map),
        },
        "counts": {
            "total_input_docs": records_processed,
            "ledger_rows": ledger_rows_written,
            "final_kept_docs": final_kept_count,
            "funnel_by_language": funnel,
            "drop_reasons": dict(sorted(drop_reasons.items())),
            "pii_redactions": pii_totals,
            "clean_shards": shards,
        },
        "diagnostics": {
            "near_threshold_dedup_pairs": near_pairs_dicts[:15],
            "rejected_contamination_candidates": rejected_candidates[:10],
        },
    }
    atomic_write_text(
        out_dir / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    atomic_write_text(state_dir / "done.json", json.dumps({"fingerprint": fingerprint}))
    return manifest
