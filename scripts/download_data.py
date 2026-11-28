"""
Download raw public Hindi & Hinglish corpora into raw/ without altering the raw payloads,
and generate raw/SOURCES.md + raw/SHA256SUMS.txt.

Prefers direct file downloads via huggingface_hub / Wikimedia (fast, single-request, avoids 429)
and falls back cleanly to datasets-server with exponential backoff if needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import requests

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    HfApi = None  # type: ignore
    hf_hub_download = None  # type: ignore

USER_AGENT = "FlamIndicCorpusAssignment/1.0 (https://huggingface.co; contact@example.com)"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
WIKI_ABSTRACT_URL = "https://dumps.wikimedia.org/hiwiki/latest/hiwiki-latest-abstract.xml.gz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def hf_dataset_license(repo_id: str) -> str:
    if HfApi is None:
        return "See Hugging Face dataset card"
    try:
        info = HfApi().dataset_info(repo_id)
        if info.card_data and getattr(info.card_data, "license", None):
            lic = info.card_data.license
            return ", ".join(lic) if isinstance(lic, list) else str(lic)
        for tag in info.tags or []:
            if tag.startswith("license:"):
                return tag.split(":", 1)[1]
    except Exception:
        pass
    return "See Hugging Face dataset card"


def download_hf_repo_file(
    repo_id: str,
    raw_dir: Path,
    dest_prefix: str,
    preferred_subpath: str | None = None,
    max_bytes: int = 120 * 1024 * 1024,
) -> tuple[Path, str]:
    """
    Download one raw data file directly from a Hugging Face dataset repo via hf_hub_download.
    Avoids datasets-server /rows rate limits (429) and keeps the raw file untouched.
    """
    if HfApi is None or hf_hub_download is None:
        raise RuntimeError("huggingface_hub is not installed")

    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=True)
    siblings = info.siblings or []

    # Rank candidate raw files: prefer data jsonl/csv/tsv/txt, then parquet within size bounds
    ignored_json = {"dataset_infos.json", "config.json", "dataset_dict.json", "state.json"}
    candidates: list[tuple[int, int, str]] = []
    for sib in siblings:
        fname = sib.rfilename
        low = fname.lower()
        base = Path(fname).name.lower()
        if base in ignored_json:
            continue
        if preferred_subpath and preferred_subpath not in fname:
            continue
        if low.endswith((".jsonl", ".jsonl.gz", ".json", ".csv", ".tsv", ".txt")):
            ext_rank = 0
        elif low.endswith(".parquet"):
            ext_rank = 1
        else:
            continue
        size = sib.size or 0
        if size < 1024 or size > max_bytes:
            continue
        # Prefer train shards over tiny splits if available, else test/validation
        split_rank = 0 if "train" in low else (1 if "test" in low else 2)
        candidates.append((ext_rank, split_rank, fname))

    if not candidates:
        raise RuntimeError(f"No suitable raw file under {max_bytes} bytes found in {repo_id}")

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    chosen = candidates[0][2]

    cached_path = Path(
        hf_hub_download(repo_id=repo_id, filename=chosen, repo_type="dataset")
    )
    suffix = "".join(Path(chosen).suffixes[-2:]) if chosen.lower().endswith(".gz") else Path(chosen).suffix
    out_path = raw_dir / f"{dest_prefix}{suffix}"
    shutil.copyfile(cached_path, out_path)
    url = f"https://huggingface.co/datasets/{repo_id}/blob/main/{chosen}"
    return out_path, url


def fetch_hf_rows_to_jsonl(
    repo_id: str,
    config_name: str,
    split: str,
    out_path: Path,
    target_rows: int,
    source_name: str,
) -> int:
    """Fallback: stream rows from Hugging Face datasets-server with 429 exponential backoff."""
    written = 0
    offset = 0
    batch_size = 100
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    headers = {"User-Agent": USER_AGENT}

    with tmp_path.open("wt", encoding="utf-8", newline="\n") as f:
        while written < target_rows:
            length = min(batch_size, target_rows - written)
            payload = None
            for attempt in range(5):
                resp = requests.get(
                    HF_ROWS_URL,
                    params={
                        "dataset": repo_id,
                        "config": config_name,
                        "split": split,
                        "offset": offset,
                        "length": length,
                    },
                    headers=headers,
                    timeout=30,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(
                    f"HF datasets-server HTTP {resp.status_code} for {repo_id}: {resp.text[:200]}"
                )
            if payload is None:
                raise RuntimeError(f"HF datasets-server failed after retries for {repo_id}")

            rows = payload.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", {})
                f.write(json.dumps({"source": source_name, **row}, ensure_ascii=False) + "\n")
                written += 1
            offset += len(rows)
            if len(rows) < length:
                break
            time.sleep(0.25)

    if written == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"No rows returned from {repo_id} ({config_name}/{split})")

    tmp_path.replace(out_path)
    return written


def download_wikimedia_abstracts(out_path: Path) -> int:
    """Download Hindi Wikipedia abstract XML.gz untouched with required Wikimedia User-Agent."""
    tmp_path = out_path.with_suffix(".xml.gz.tmp")
    total_bytes = 0
    with requests.get(
        WIKI_ABSTRACT_URL,
        headers={"User-Agent": USER_AGENT},
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total_bytes += len(chunk)
    tmp_path.replace(out_path)
    return total_bytes


def generate_hinglish_fallback(hi_file: Path, out_path: Path, limit: int = 1500) -> int:
    """Fallback only if all public Hinglish endpoints fail: transliterate Hindi docs & mark clearly."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pipeline.config import PipelineConfig
    from pipeline.reader import stream_raw_directory
    from pipeline.translit import devanagari_to_latin

    # Stream from temporary single-file view via reader
    written = 0
    cfg = PipelineConfig()
    with out_path.open("wt", encoding="utf-8", newline="\n") as fout:
        for rec in stream_raw_directory(hi_file.parent, cfg):
            if rec.file_rel_path != hi_file.name:
                continue
            if written >= limit:
                break
            roman = devanagari_to_latin(rec.text)
            if len(roman.split()) < 4:
                continue
            fout.write(
                json.dumps(
                    {"source": "synthetic_hinglish_fallback", "text": roman},
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Hindi & Hinglish raw corpora into raw/.")
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--wiki-rows", type=int, default=6000)
    parser.add_argument("--hindi-rows", type=int, default=6000)
    parser.add_argument("--hinglish-rows", type=int, default=2000)
    parser.add_argument(
        "--full-wiki-dump",
        action="store_true",
        help="Prefer full hiwiki-latest-abstract.xml.gz from Wikimedia instead of HF parquet shard",
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    sources_log: list[dict] = []
    attempts_log: list[str] = []

    # 1. Hindi Wikipedia (CC BY-SA)
    wiki_file: Path | None = None
    existing_wiki = next((p for p in raw_dir.glob("wikipedia_hi.*") if not p.name.endswith(".tmp")), None)
    if existing_wiki is not None:
        print(f"Reusing existing {existing_wiki.name} ({existing_wiki.stat().st_size} bytes)")
        wiki_file = existing_wiki
        sources_log.append(
            {
                "name": "Wikimedia Wikipedia (20231101.hi)",
                "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
                "license": "cc-by-sa-3.0, gfdl",
                "download_date": today,
                "file": existing_wiki.name,
                "records": "raw shard",
                "size_bytes": existing_wiki.stat().st_size,
                "sha256": sha256_file(existing_wiki),
            }
        )
    elif not args.full_wiki_dump:
        print("Downloading Hindi Wikipedia shard via Hugging Face Hub ...")
        try:
            target, file_url = download_hf_repo_file(
                "wikimedia/wikipedia",
                raw_dir,
                "wikipedia_hi",
                preferred_subpath="20231101.hi/",
                max_bytes=120 * 1024 * 1024,
            )
            wiki_file = target
            sources_log.append(
                {
                    "name": "Wikimedia Wikipedia (20231101.hi)",
                    "url": file_url,
                    "license": hf_dataset_license("wikimedia/wikipedia"),
                    "download_date": today,
                    "file": target.name,
                    "records": "raw shard",
                    "size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
        except Exception as exc:
            attempts_log.append(f"wikimedia/wikipedia Hub shard failed: {exc}")

    if wiki_file is None:
        xml_target = raw_dir / "hiwiki-latest-abstract.xml.gz"
        print(f"Downloading {WIKI_ABSTRACT_URL} -> {xml_target} ...")
        try:
            size_b = download_wikimedia_abstracts(xml_target)
            wiki_file = xml_target
            sources_log.append(
                {
                    "name": "Hindi Wikipedia Abstracts Dump",
                    "url": WIKI_ABSTRACT_URL,
                    "license": "CC BY-SA 4.0 / GFDL",
                    "download_date": today,
                    "file": xml_target.name,
                    "records": "full dump (streamed XML)",
                    "size_bytes": size_b,
                    "sha256": sha256_file(xml_target),
                }
            )
        except Exception as exc:
            attempts_log.append(f"Wikimedia abstract dump failed: {exc}")

    # 2. Second public Hindi corpus
    hindi_candidates = [
        ("cfilt/iitb-english-hindi", "default", "train", "iitb_hi"),
        ("ai4bharat/IndicCorpV2", "hin_Deva", "train", "indiccorp_hi"),
        ("Statmt/cc100", "hi", "train", "cc100_hi"),
    ]
    hindi2_file: Path | None = None
    for repo_id, cfg_name, split_name, src_label in hindi_candidates:
        print(f"Trying second Hindi source {repo_id} via Hugging Face Hub ...")
        try:
            target, file_url = download_hf_repo_file(
                repo_id, raw_dir, src_label, max_bytes=80 * 1024 * 1024
            )
            hindi2_file = target
            sources_log.append(
                {
                    "name": repo_id,
                    "url": file_url,
                    "license": hf_dataset_license(repo_id),
                    "download_date": today,
                    "file": target.name,
                    "records": "raw shard",
                    "size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
            break
        except Exception as exc:
            attempts_log.append(f"{repo_id} Hub download: {exc}")
            # Fallback to datasets-server slice
            try:
                target = raw_dir / f"{src_label}.jsonl"
                n = fetch_hf_rows_to_jsonl(
                    repo_id, cfg_name, split_name, target, args.hindi_rows, src_label
                )
                hindi2_file = target
                sources_log.append(
                    {
                        "name": repo_id,
                        "url": f"https://huggingface.co/datasets/{repo_id}",
                        "license": hf_dataset_license(repo_id),
                        "download_date": today,
                        "file": target.name,
                        "records": n,
                        "size_bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    }
                )
                break
            except Exception as exc2:
                attempts_log.append(f"{repo_id} datasets-server: {exc2}")

    # 3. Hinglish corpus (>= 1,000 docs)
    hinglish_candidates = [
        ("Roshan32/Hinglish_Dataset_instruction_and_raw", "default", "train", "roshan_hinglish"),
        ("DSMJ910/hinglish-instruct-10k", "default", "train", "dsmj_hinglish"),
        ("charantehara/hinglish-llm", "default", "train", "charantehara_hinglish"),
        ("suyash2739/News_Hinglish_English", "default", "train", "news_hinglish"),
        ("Abhishekcr448/Hinglish-Everyday-Conversations-1M", "default", "train", "hinglish_conv"),
        ("findnitish/hinglish-top", "default", "train", "hinglish_top"),
    ]
    hinglish_ok = False
    existing_hinglish = raw_dir / "roshan_hinglish.csv"
    if existing_hinglish.exists():
        print(f"Reusing existing {existing_hinglish.name} ({existing_hinglish.stat().st_size} bytes)")
        hinglish_ok = True
        sources_log.append(
            {
                "name": "Roshan32/Hinglish_Dataset_instruction_and_raw",
                "url": "https://huggingface.co/datasets/Roshan32/Hinglish_Dataset_instruction_and_raw/blob/main/hinglish_dataset_.csv",
                "license": "apache-2.0",
                "download_date": today,
                "file": existing_hinglish.name,
                "records": "raw file",
                "size_bytes": existing_hinglish.stat().st_size,
                "sha256": sha256_file(existing_hinglish),
            }
        )
    for repo_id, cfg_name, split_name, src_label in ([] if hinglish_ok else hinglish_candidates):
        print(f"Trying Hinglish source {repo_id} via Hugging Face Hub ...")
        try:
            target, file_url = download_hf_repo_file(
                repo_id, raw_dir, src_label, max_bytes=80 * 1024 * 1024
            )
            hinglish_ok = True
            sources_log.append(
                {
                    "name": repo_id,
                    "url": file_url,
                    "license": hf_dataset_license(repo_id),
                    "download_date": today,
                    "file": target.name,
                    "records": "raw file",
                    "size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
            break
        except Exception as exc:
            attempts_log.append(f"{repo_id} Hub download: {exc}")

    if not hinglish_ok:
        src_for_fallback = hindi2_file or wiki_file
        if src_for_fallback is not None:
            fb_target = raw_dir / "hinglish_synthetic_fallback.jsonl"
            n = generate_hinglish_fallback(
                src_for_fallback, fb_target, limit=max(args.hinglish_rows, 1500)
            )
            sources_log.append(
                {
                    "name": "Synthetic Hinglish Fallback (Devanagari->Latin transliterated)",
                    "url": "local-fallback",
                    "license": "Derived from Hindi source above",
                    "download_date": today,
                    "file": fb_target.name,
                    "records": n,
                    "size_bytes": fb_target.stat().st_size,
                    "sha256": sha256_file(fb_target),
                }
            )

    # Write raw/SOURCES.md and raw/SHA256SUMS.txt
    md_lines = [
        "# Raw Data Sources",
        "",
        f"Downloaded on: `{today}`",
        "",
        "| Source Name | URL | License | File | Records | Size (bytes) | SHA-256 |",
        "|---|---|---|---|---:|---:|---|",
    ]
    sha_lines: list[str] = []
    for s in sources_log:
        md_lines.append(
            f"| {s['name']} | {s['url']} | {s['license']} | `{s['file']}` | {s['records']} | {s['size_bytes']} | `{s['sha256']}` |"
        )
        sha_lines.append(f"{s['sha256']}  {s['file']}")

    if attempts_log:
        md_lines.extend(["", "## Failed / Fallback Attempts", ""])
        for entry in attempts_log:
            md_lines.append(f"- {entry}")

    (raw_dir / "SOURCES.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (raw_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"Done. Wrote {len(sources_log)} source(s) to {raw_dir}/SOURCES.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
