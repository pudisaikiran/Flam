# Flam Indic Corpus Curation Pipeline

Clean, streaming, deterministic, and restart-safe pipeline for curating a Hindi (`hi`) and Hinglish (`hi-Latn`) training corpus and contamination-checked eval set.

## Quick Start

1. **Download public datasets into `raw/` (requires internet):**
   ```bash
   ./download.sh
   # Or on Windows PowerShell:
   python scripts/download_data.py --raw-dir raw
   ```
   This saves raw files untouched inside `raw/` and generates `raw/SOURCES.md` and `raw/SHA256SUMS.txt`.

2. **Run the offline curation pipeline:**
   ```bash
   ./run.sh raw out
   # Or on Windows PowerShell:
   python run_pipeline.py raw out
   ```

3. **Inspect run numbers for `DECISIONS.md` and create the 1,000-row sample:**
   ```bash
   python scripts/report_summary.py out
   python scripts/sample_output.py out --out-file sample_1000.jsonl
   ```

4. **Run automated tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

## Pipeline Architecture
- `pipeline/config.py`: All thresholds, regexes, seeds, and sharding settings in one place.
- `pipeline/reader.py`: Streaming reader (`.jsonl`, `.jsonl.gz`, `.json`, `.txt`, `.csv`, `.tsv`, `.xml.gz`, `.parquet`) with per-record `try/except` and malformed skip counts.
- `pipeline/normalizer.py`: Strips zero-width/invisible characters, applies NFC + Devanagari nukta canonicalization, normalizes whitespace and smart punctuation.
- `pipeline/langid.py`: Labels `hi`, `hi-Latn`, `en`, `other` using script ratios + unambiguous Hindi-romanization lexicon (ignores source labels).
- `pipeline/quality.py`: Filters mojibake, HTML/script markup, boilerplate, and spam while preserving short proverbs, poems, and structured digit tables.
- `pipeline/dedup.py`: Exact SHA-256 + deterministic MinHash LSH (`seed=42`) verified by exact shingle Jaccard.
- `pipeline/pii.py`: Redacts `<EMAIL>`, `<AADHAAR>` (Verhoeff-validated), `<PAN>`, and `<PHONE>` while preserving ordinary numbers.
- `pipeline/contamination.py`: Holds out ~200 eval items (`100 hi`, `100 hi-Latn`) and detects exact, normalized, near-copy, and Devanagari->Latin transliterated leaks.
- `pipeline/runner.py`: Chunk-checkpointed, atomically renamed orchestrator (`clean/part-*.jsonl.gz`, `ledger.jsonl`, `eval.jsonl`, `contamination.jsonl`, `manifest.json`).

