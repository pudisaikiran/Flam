"""Stage 7: Eval holdout selection and cross-script / near-copy contamination checker."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import PipelineConfig
from .dedup import exact_jaccard
from .langid import detect_language
from .normalizer import normalize_for_comparison, normalize_text
from .quality import evaluate_quality
from .reader import stream_raw_directory
from .translit import devanagari_to_latin, roman_phonetic_key

TOKEN_RE = re.compile(r"[\w\u0900-\u097f]+", re.UNICODE)


def _word_shingles(text: str, k: int = 3) -> frozenset[str]:
    tokens = TOKEN_RE.findall(text)
    if len(tokens) >= k:
        return frozenset(" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1))
    joined = " ".join(tokens)
    if len(joined) < 4:
        return frozenset({joined}) if joined else frozenset()
    return frozenset(joined[i : i + 4] for i in range(len(joined) - 3))


@dataclass
class EvalItem:
    eval_id: str
    text: str
    lang: str
    source: str
    raw_doc_id: str | None = None


def build_eval_holdout(
    raw_dir: Path, config: PipelineConfig, target_hi: int, target_hi_latn: int
) -> list[EvalItem]:
    """
    Deterministically select ~200 clean held-out eval items (hi and hi-Latn) before training runs.
    Uses a deterministic hash priority score per document so selection is streaming and reproducible.
    """
    def _collect(sample_modulo: bool) -> tuple[list[tuple[str, EvalItem]], list[tuple[str, EvalItem]]]:
        hi_pool: list[tuple[str, EvalItem]] = []
        latn_pool: list[tuple[str, EvalItem]] = []
        for rec in stream_raw_directory(raw_dir, config):
            if sample_modulo and int(rec.doc_id[:2], 16) >= 26:
                continue
            norm = normalize_text(rec.text)
            keep, _ = evaluate_quality(norm, config)
            if not keep:
                continue
            lang = detect_language(norm, config)
            if lang not in ("hi", "hi-Latn"):
                continue
            if len(norm.split()) < 5:
                continue
            prio = hashlib.sha256(f"{config.seed}:eval:{rec.doc_id}".encode("utf-8")).hexdigest()
            item = EvalItem(
                eval_id=f"eval_{rec.doc_id}",
                text=norm,
                lang=lang,
                source=rec.source,
                raw_doc_id=rec.doc_id,
            )
            if lang == "hi":
                hi_pool.append((prio, item))
            else:
                latn_pool.append((prio, item))
        return hi_pool, latn_pool

    hi_candidates, hi_latn_candidates = _collect(sample_modulo=True)
    if len(hi_candidates) < target_hi or len(hi_latn_candidates) < target_hi_latn:
        hi_candidates, hi_latn_candidates = _collect(sample_modulo=False)

    hi_candidates.sort(key=lambda x: x[0])
    hi_latn_candidates.sort(key=lambda x: x[0])

    selected: list[EvalItem] = []
    seen_norm: set[str] = set()
    for pool, limit in ((hi_candidates, target_hi), (hi_latn_candidates, target_hi_latn)):
        count = 0
        for _, item in pool:
            if count >= limit:
                break
            key = normalize_for_comparison(item.text)
            if key in seen_norm:
                continue
            seen_norm.add(key)
            selected.append(item)
            count += 1
    return selected


def load_eval_file(eval_path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with eval_path.open("rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            items.append(
                EvalItem(
                    eval_id=str(obj.get("eval_id") or obj.get("id") or f"eval_{idx}"),
                    text=str(obj["text"]),
                    lang=str(obj.get("lang", "hi")),
                    source=str(obj.get("source", "eval")),
                    raw_doc_id=obj.get("raw_doc_id"),
                )
            )
    return items


def check_contamination(
    clean_records: Iterable[dict[str, str]],
    eval_items: list[EvalItem],
    config: PipelineConfig,
) -> tuple[list[dict], dict[str, tuple[str, str]], list[dict]]:
    """
    Detect exact, normalized, near-copy, and Devanagari->Latin transliterated leaks.

    Returns:
      - contamination_rows: [{"eval_id": ..., "train_ids": [...], "method": ...}]
      - leaking_train_map: {train_id: (eval_id, method)}
      - rejected_candidates: near-miss pairs rejected below threshold (for DECISIONS.md)
    """
    if not eval_items:
        return [], {}, []

    # Pre-index eval items
    eval_exact: dict[str, list[EvalItem]] = {}
    eval_norm: dict[str, list[EvalItem]] = {}
    eval_shingles: dict[str, frozenset[str]] = {}
    eval_tokens: dict[str, set[str]] = {}
    token_to_evals: dict[str, list[EvalItem]] = {}

    eval_phonetic_hi: dict[str, list[EvalItem]] = {}
    eval_phonetic_shingles: dict[str, frozenset[str]] = {}
    phon_token_to_evals: dict[str, list[EvalItem]] = {}

    for ev in eval_items:
        eval_exact.setdefault(ev.text, []).append(ev)
        comp = normalize_for_comparison(ev.text)
        eval_norm.setdefault(comp, []).append(ev)

        sh = _word_shingles(comp)
        eval_shingles[ev.eval_id] = sh
        toks = set(TOKEN_RE.findall(comp))
        eval_tokens[ev.eval_id] = toks
        for tok in toks:
            if len(tok) >= 3:
                token_to_evals.setdefault(tok, []).append(ev)

        if ev.lang == "hi":
            phon = roman_phonetic_key(devanagari_to_latin(ev.text))
            if phon:
                eval_phonetic_hi.setdefault(phon, []).append(ev)
                eval_phonetic_shingles[ev.eval_id] = _word_shingles(phon, k=2)
                for tok in phon.split():
                    if len(tok) >= 2:
                        phon_token_to_evals.setdefault(tok, []).append(ev)

    eval_leaks: dict[str, set[str]] = {}
    eval_methods: dict[str, set[str]] = {}
    leaking_train_map: dict[str, tuple[str, str]] = {}
    rejected_candidates: list[dict] = []

    for rec in clean_records:
        tid = rec["id"]
        ttext = rec["text"]
        tlang = rec["lang"]
        tcomp = normalize_for_comparison(ttext)

        matched_eval: tuple[str, str] | None = None

        # 1. Exact
        if ttext in eval_exact:
            ev = eval_exact[ttext][0]
            matched_eval = (ev.eval_id, "exact")

        # 2. Normalized
        elif tcomp in eval_norm:
            ev = eval_norm[tcomp][0]
            matched_eval = (ev.eval_id, "normalized")

        # 3. Near-copy (same script)
        if matched_eval is None:
            ttoks = set(TOKEN_RE.findall(tcomp))
            cand_evals: dict[str, EvalItem] = {}
            for tok in ttoks:
                if len(tok) >= 3:
                    for ev in token_to_evals.get(tok, ()):
                        cand_evals[ev.eval_id] = ev

            if cand_evals:
                tsh = _word_shingles(tcomp)
                best_ev: EvalItem | None = None
                best_jac = 0.0
                best_overlap = 0
                for ev in cand_evals.values():
                    overlap = len(ttoks & eval_tokens[ev.eval_id])
                    jac = exact_jaccard(tsh, eval_shingles[ev.eval_id])
                    if jac > best_jac:
                        best_jac = jac
                        best_ev = ev
                        best_overlap = overlap

                if (
                    best_ev is not None
                    and best_jac >= config.contamination_jaccard_threshold
                    and best_overlap >= config.contamination_min_overlap_tokens
                ):
                    matched_eval = (best_ev.eval_id, "near_copy")
                elif (
                    best_ev is not None
                    and best_jac >= 0.25
                    and len(rejected_candidates) < 25
                ):
                    rejected_candidates.append(
                        {
                            "eval_id": best_ev.eval_id,
                            "train_id": tid,
                            "jaccard": round(best_jac, 4),
                            "token_overlap": best_overlap,
                            "reason": (
                                "below_overlap_min"
                                if best_overlap < config.contamination_min_overlap_tokens
                                else "below_jaccard_threshold"
                            ),
                            "eval_preview": best_ev.text[:140],
                            "train_preview": ttext[:140],
                        }
                    )

        # 4. Cross-script: Devanagari eval transliterated to Latin matched against hi-Latn training
        if matched_eval is None and tlang == "hi-Latn" and eval_phonetic_hi:
            tphon = roman_phonetic_key(ttext)
            if tphon in eval_phonetic_hi:
                ev = eval_phonetic_hi[tphon][0]
                matched_eval = (ev.eval_id, "transliterated_hi_to_latn")
            else:
                ptoks = set(tphon.split())
                pcands: dict[str, EvalItem] = {}
                for tok in ptoks:
                    if len(tok) >= 2:
                        for ev in phon_token_to_evals.get(tok, ()):
                            pcands[ev.eval_id] = ev
                if pcands:
                    psh = _word_shingles(tphon, k=2)
                    best_ev = None
                    best_jac = 0.0
                    best_overlap = 0
                    for ev in pcands.values():
                        ev_sh = eval_phonetic_shingles.get(ev.eval_id, frozenset())
                        jac = exact_jaccard(psh, ev_sh)
                        overlap = len(ptoks & set(roman_phonetic_key(devanagari_to_latin(ev.text)).split()))
                        if jac > best_jac:
                            best_jac = jac
                            best_ev = ev
                            best_overlap = overlap
                    if (
                        best_ev is not None
                        and best_jac >= config.contamination_jaccard_threshold
                        and best_overlap >= config.contamination_min_overlap_tokens
                    ):
                        matched_eval = (best_ev.eval_id, "transliterated_hi_to_latn")

        if matched_eval is not None:
            ev_id, method = matched_eval
            eval_leaks.setdefault(ev_id, set()).add(tid)
            eval_methods.setdefault(ev_id, set()).add(method)
            leaking_train_map[tid] = (ev_id, method)

    contamination_rows = [
        {
            "eval_id": ev_id,
            "train_ids": sorted(train_ids),
            "method": "+".join(sorted(eval_methods[ev_id])),
        }
        for ev_id, train_ids in sorted(eval_leaks.items())
    ]
    return contamination_rows, leaking_train_map, rejected_candidates
