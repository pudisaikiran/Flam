"""Stage 5: Exact (SHA-256) and deterministic MinHash LSH near-duplicate deduplication."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from .config import PipelineConfig
from .normalizer import normalize_for_comparison

MASK_64 = (1 << 64) - 1
WORD_RE = re.compile(r"[\w\u0900-\u097f]+", re.UNICODE)


def _hash64(data: str) -> int:
    """Deterministic 64-bit unsigned integer hash (independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(data.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def build_shingles(norm_text: str, config: PipelineConfig) -> frozenset[int]:
    """Build deterministic hashed n-gram shingles (bounded via bottom-k sketch for large docs)."""
    comp = normalize_for_comparison(norm_text)
    if not comp:
        return frozenset()

    words = WORD_RE.findall(comp)
    if len(words) >= config.short_doc_word_threshold and len(words) >= config.shingle_size:
        k = config.shingle_size
        shingles = {_hash64(" ".join(words[i : i + k])) for i in range(len(words) - k + 1)}
    else:
        compact = " ".join(words)
        n = config.char_shingle_size
        if len(compact) < n:
            return frozenset({_hash64(compact)}) if compact else frozenset()
        shingles = {_hash64(compact[i : i + n]) for i in range(len(compact) - n + 1)}

    if len(shingles) > config.max_shingles_per_doc:
        return frozenset(sorted(shingles)[: config.max_shingles_per_doc])
    return frozenset(shingles)


def exact_jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = sum(1 for x in a if x in b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


@dataclass
class NearDupPair:
    """Candidate near-duplicate pair logged near the decision threshold."""

    doc_id: str
    other_id: str
    jaccard: float
    decision: str  # "dropped" or "kept"
    doc_preview: str
    other_preview: str


@dataclass
class DedupIndex:
    """Deterministic, serializable exact + MinHash LSH deduplication state."""

    config: PipelineConfig
    exact_hashes: dict[str, str] = field(default_factory=dict)  # sha256 -> first doc_id
    shingles: dict[str, frozenset[int]] = field(default_factory=dict)  # doc_id -> shingle set
    signatures: dict[str, tuple[int, ...]] = field(default_factory=dict)  # doc_id -> MinHash sig
    buckets: dict[tuple[int, int], list[str]] = field(default_factory=dict)  # (band, band_hash) -> [doc_id]
    previews: dict[str, str] = field(default_factory=dict)  # doc_id -> short text preview
    near_threshold_pairs: list[NearDupPair] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.config.num_perm % self.config.lsh_bands != 0:
            raise ValueError("num_perm must be divisible by lsh_bands")
        rng = random.Random(self.config.seed)
        self._perms: list[tuple[int, int]] = [
            (rng.getrandbits(64) | 1, rng.getrandbits(64))
            for _ in range(self.config.num_perm)
        ]
        self._rows_per_band = self.config.num_perm // self.config.lsh_bands

    def compute_signature(self, shingle_set: frozenset[int]) -> tuple[int, ...]:
        # Fast Dietzfelbinger multiply-shift universal hashing (no big-int division)
        mask = MASK_64
        return tuple(
            min(((a * x + b) & mask) >> 32 for x in shingle_set)
            for a, b in self._perms
        )

    def _band_keys(self, sig: tuple[int, ...]) -> list[tuple[int, int]]:
        keys: list[tuple[int, int]] = []
        r = self._rows_per_band
        for band_idx in range(self.config.lsh_bands):
            slice_bytes = ",".join(str(v) for v in sig[band_idx * r : (band_idx + 1) * r])
            keys.append((band_idx, _hash64(slice_bytes)))
        return keys

    def _maybe_log_near_pair(
        self, doc_id: str, other_id: str, jac: float, decision: str, preview: str
    ) -> None:
        if len(self.near_threshold_pairs) >= self.config.max_near_dup_candidates_logged:
            return
        lo = self.config.near_dup_threshold - self.config.near_threshold_window
        hi = self.config.near_dup_threshold + self.config.near_threshold_window
        if lo <= jac <= hi:
            self.near_threshold_pairs.append(
                NearDupPair(
                    doc_id=doc_id,
                    other_id=other_id,
                    jaccard=round(jac, 4),
                    decision=decision,
                    doc_preview=preview,
                    other_preview=self.previews.get(other_id, ""),
                )
            )

    def check_and_add(self, doc_id: str, norm_text: str) -> tuple[bool, str, str | None]:
        """
        Check whether norm_text is an exact or near duplicate.
        Returns (keep, reason, dup_of).
        """
        content_hash = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
        if content_hash in self.exact_hashes:
            return False, "exact_duplicate", self.exact_hashes[content_hash]

        shingle_set = build_shingles(norm_text, self.config)
        preview = norm_text[:160].replace("\n", " ")

        # Skip near-dup LSH for ultra-short docs (< 3 shingles) so distinct short proverbs aren't merged
        if len(shingle_set) < 3:
            self.exact_hashes[content_hash] = doc_id
            return True, "ok", None

        sig = self.compute_signature(shingle_set)
        band_keys = self._band_keys(sig)

        candidates: set[str] = set()
        for key in band_keys:
            for existing_id in self.buckets.get(key, ()):
                candidates.add(existing_id)

        best_id: str | None = None
        best_jac = 0.0
        for cand_id in sorted(candidates):
            jac = exact_jaccard(shingle_set, self.shingles[cand_id])
            if jac > best_jac:
                best_jac = jac
                best_id = cand_id

        if best_id is not None and best_jac >= self.config.near_dup_threshold:
            self._maybe_log_near_pair(doc_id, best_id, best_jac, "dropped", preview)
            return False, "near_duplicate", best_id

        if best_id is not None:
            self._maybe_log_near_pair(doc_id, best_id, best_jac, "kept", preview)

        # Register new kept document
        self.exact_hashes[content_hash] = doc_id
        self.shingles[doc_id] = shingle_set
        self.signatures[doc_id] = sig
        self.previews[doc_id] = preview
        for key in band_keys:
            bucket = self.buckets.setdefault(key, [])
            if len(bucket) < self.config.max_bucket_size:
                bucket.append(doc_id)

        return True, "ok", None

