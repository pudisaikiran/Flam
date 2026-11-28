# DECISIONS.md

> Replace the `<FILL_FROM_RUN>` placeholders below after running `./download.sh` and `./run.sh raw out` (run `python scripts/report_summary.py out` to print all numbers and candidate examples directly from `out/manifest.json`).

## 1. Sources
| Source | URL | License | Input Docs | Kept Docs | Raw Size |
|---|---|---|---:|---:|---:|
| `<FILL_SOURCE_1>` | `<URL>` | `<LICENSE>` | `<N>` | `<N>` | `<MB>` |
| `<FILL_SOURCE_2>` | `<URL>` | `<LICENSE>` | `<N>` | `<N>` | `<MB>` |
| `<FILL_SOURCE_3 (Hinglish)>` | `<URL>` | `<LICENSE>` | `<N>` | `<N>` | `<MB>` |

*(If Hinglish required fallback or any public dataset failed, note the exact datasets tried and license notes from `raw/SOURCES.md`.)*

## 2. Funnel (Per Language)
| Stage | `hi` | `hi-Latn` | `en` | `other` | Total |
|---|---:|---:|---:|---:|---:|
| Raw records parsed (skipped malformed: `<SKIPPED>`) | — | — | — | — | `<TOTAL_SEEN>` |
| Held out for eval (removed before training) | `<EV_HI>` | `<EV_HILATN>` | 0 | 0 | `<EV_TOTAL>` |
| After Normalization + Language ID | `<IN_HI>` | `<IN_HILATN>` | `<IN_EN>` | `<IN_OTHER>` | `<IN_TOTAL>` |
| After Quality Filters | `<Q_HI>` | `<Q_HILATN>` | `<Q_EN>` | `<Q_OTHER>` | `<Q_TOTAL>` |
| After Exact + Near-Duplicate Dedup | `<D_HI>` | `<D_HILATN>` | `<D_EN>` | `<D_OTHER>` | `<D_TOTAL>` |
| After Eval Contamination Removal | `<C_HI>` | `<C_HILATN>` | `<C_EN>` | `<C_OTHER>` | `<C_TOTAL>` |

PII redactions applied: `<EMAIL>`: `<N>`, `<PHONE>`: `<N>`, `<AADHAAR>`: `<N>`, `<PAN>`: `<N>`.

## 3. Near-Duplicates
- **Method & Threshold**: Deterministic 128-permutation MinHash with 16-band LSH (`8` rows/band, fixed `seed=42`) over word 3-grams (char 4-gram fallback for `< 6` word texts), verified by exact shingle Jaccard similarity at threshold **`0.80`**.
- **How threshold was chosen**: `<EXPLAIN_FROM_YOUR_DATA_E.G._INSPECTED_0.70_TO_0.90_CANDIDATES>`
- **Three pairs near the threshold (`0.68–0.92`)**:
  1. `jaccard = <J1>` (`<doc_id_1>` vs `<other_id_1>`) -> **Decision**: `<kept/dropped>`. Snippet: `"..."` vs `"..."`.
  2. `jaccard = <J2>` (`<doc_id_2>` vs `<other_id_2>`) -> **Decision**: `<kept/dropped>`. Snippet: `"..."` vs `"..."`.
  3. `jaccard = <J3>` (`<doc_id_3>` vs `<other_id_3>`) -> **Decision**: `<kept/dropped>`. Snippet: `"..."` vs `"..."`.

## 4. Quality Filters
- **Deliberate edge-case handling**: No hard minimum character or word count (`short proverbs`, `dohas/poems`, and `structured digit tables` survive). Only empty text, zero-alphanumeric noise, single-character strings, UTF-8/Latin-1 mojibake (`à¤`, `\ufffd`), HTML/script tag soup, web chrome boilerplate, and repetition/URL/hashtag spam are dropped.
- **Three false positives (documents removed that shouldn't have been)** *(or argument from inspecting dropped ledger rows)*:
  1. `<doc_id>` (`<reason>`): `"<snippet>"` — why it should have survived.
  2. `<doc_id>` (`<reason>`): `"<snippet>"` — why it should have survived.
  3. `<doc_id>` (`<reason>`): `"<snippet>"` — why it should have survived.

## 5. Eval Set & Contamination
- **Eval purpose (one line)**: Measures Hindi (`hi`) and Hinglish (`hi-Latn`) language identification and natural text fluency on held-out documents.
- **Method**: Held out `~200` items (`~100 hi`, `~100 hi-Latn`) deterministically before training; checked cleaned corpus for (a) `exact`, (b) `normalized` (NFC/nukta/punctuation-folded), (c) `near_copy` (3-gram Jaccard `>= 0.70` with `>= 5` overlapping tokens), and (d) `transliterated_hi_to_latn` (Devanagari eval items transliterated + phonetically folded against `hi-Latn` training text).
- **Result**: `<AFFECTED_EVAL_COUNT>` eval items affected; `<REMOVED_TRAIN_COUNT>` leaking training documents removed.
- **One rejected candidate match**: `eval_id=<ID>`, `train_id=<ID>`, `jaccard=<J>`, `overlap=<K>` — **Rejected because**: `<e.g., common proverb/phrase overlap below minimum token overlap / threshold>`.

## 6. Reproducibility
1. `raw/SOURCES.md` and `raw/SHA256SUMS.txt` record exact sources, URLs, licenses, download dates, and file SHA-256 digests.
2. `manifest.json` pins every raw file SHA-256, `eval_sha256`, and all `PipelineConfig` thresholds (`seed=42`).
3. Input files are sorted by relative path; doc IDs are deterministic hashes of `(rel_path, record_index, raw_sha256)`; all hashing uses `SHA-256`/`BLAKE2b` (never Python's salted `hash()`); chunk checkpoints + atomic `os.replace` ensure an interrupted and restarted run matches an uninterrupted run identically.

## 7. Scale (2 TB on Object Storage)
At 2 TB, our single-process **in-memory `DedupIndex` (`exact_hashes`, `shingles`, `buckets`)** and single-writer JSONL ledger break first (RAM exhaustion and single-node I/O bottleneck). To scale to 2 TB on S3/GCS, I would partition Stage 1–4 and Stage 6 embarrassingly parallel across workers (reading/writing Parquet partitions directly on object storage), push exact/LSH band keys into a partitioned distributed shuffle (e.g., Ray/Spark by LSH band hash) rather than holding all buckets on one host, and shard the ledger alongside each partition.

## 8. Wrap-Up
- **What I didn't get to (priority order)**:
  1. `<e.g., Parquet output via pyarrow for columnar analytics at >100k scale>`
  2. `<e.g., Perplexity / n-gram LM fluency scoring to catch subtle machine-translated Hindi>`
  3. `<e.g., Expanded Hinglish phonetic normalization (spelling variations in chat data)>`
- **Actual time spent**: `<FILL_HOURS_AND_MINUTES>`

