"""Central configuration and tunable thresholds for the curation pipeline."""

from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    """All pipeline thresholds, seeds, and sharding settings in one place."""

    # Determinism & sharding
    seed: int = 42
    shard_size: int = 5000
    checkpoint_interval: int = 2500

    # Stage 3: Language ID thresholds
    # Devanagari characters / total script letters
    hi_devanagari_ratio: float = 0.25
    # Minimum Hindi-romanized markers/score for Latin text to be labelled hi-Latn
    hinglish_min_hits: int = 2
    hinglish_min_ratio: float = 0.08
    # Minimum alphabetic characters to consider classifying as hi/hi-Latn/en
    min_alpha_chars_for_lang: int = 2

    # Stage 4: Quality filter thresholds (no hard min character length so proverbs/poems/tables survive)
    max_mojibake_ratio: float = 0.05
    max_replacement_chars: int = 2
    max_control_ratio: float = 0.02
    max_html_tag_ratio: float = 0.25
    max_repeated_char_run: int = 10
    max_line_dup_ratio: float = 0.60
    min_line_count_for_dup_check: int = 5
    max_url_count: int = 5
    max_hashtag_ratio: float = 0.35

    # Stage 5: Deduplication (MinHash + LSH)
    shingle_size: int = 3          # word 3-grams (with char 4-gram fallback for short docs)
    char_shingle_size: int = 4
    short_doc_word_threshold: int = 6
    num_perm: int = 64
    lsh_bands: int = 16            # 16 bands x 4 rows = 64 permutations (99.98% recall @ 0.80)
    max_shingles_per_doc: int = 256
    max_bucket_size: int = 64
    near_dup_threshold: float = 0.80
    near_threshold_window: float = 0.12  # log candidate pairs in [threshold - window, threshold + window]
    max_near_dup_candidates_logged: int = 200

    # Stage 7: Eval holdout & contamination
    eval_target_hi: int = 100
    eval_target_hi_latn: int = 100
    min_docs_for_auto_holdout: int = 1000
    contamination_jaccard_threshold: float = 0.70
    contamination_min_overlap_tokens: int = 5

    # Default encoding fallback order when reading malformed bytes (utf-8-sig strips BOM cleanly)
    fallback_encodings: tuple[str, ...] = field(
        default=("utf-8-sig", "utf-8", "cp1252", "latin-1")
    )

