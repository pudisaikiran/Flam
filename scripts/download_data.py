"""
Download raw public Hindi & Hinglish corpora into raw/ without altering the raw payloads,
and generate raw/SOURCES.md + raw/SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import requests

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None  # type: ignore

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
        return "Check dataset card on Hugging Face"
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


def fetch_hf_rows_to_jsonl(
    repo_id: str,
    config_name: str,
    split: str,
    out_path: Path,
    target_rows: int,
    source_name: str,
) -> int:
    """Stream rows from Hugging Face datasets-server into a raw JSONL file."""
    written = 0
    offset = 0
    batch_size = 100
    tmp_path = out_path.with_suffix(".jsonl.tmp")

    with tmp_path.open("wt", encoding="utf-8", newline="\n") as f:
        while written < target_rows:
            length = min(batch_size, target_rows - written)
            resp = requests.get(
                HF_ROWS_URL,
                params={
                    "dataset": repo_id,
                    "config": config_name,
                    "split": split,
                    "offset": offset,
                    "length": length,
                },
                timeout=30,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"HF datasets-server HTTP {resp.status_code} for {repo_id}: {resp.text[:200]}")
            payload = resp.json()
            rows = payload.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", {})
                row_with_src = {"source": source_name, **row}
                f.write(json.dumps(row_with_src, ensure_ascii=False) + "\n")
                written += 1
            offset += len(rows)
            if len(rows) < length:
                break

    if written == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"No rows returned from {repo_id} ({config_name}/{split})")

    tmp_path.replace(out_path)
    return written


def download_wikimedia_abstracts(out_path: Path) -> int:
    """Download Hindi Wikipedia abstract XML.gz untouched."""
    tmp_path = out_path.with_suffix(".xml.gz.tmp")
    total_bytes = 0
    with requests.get(WIKI_ABSTRACT_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total_bytes += len(chunk)
    tmp_path.replace(out_path)
    return total_bytes


def generate_hinglish_fallback(hi_jsonl_path: Path, out_path: Path, limit: int = 1500) -> int:
    """Fallback only if all public Hinglish endpoints fail: transliterate Hindi docs & mark clearly."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pipeline.translit import devanagari_to_latin

    written = 0
    with hi_jsonl_path.open("rt", encoding="utf-8") as fin, out_path.open(
        "wt", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            if written >= limit:
                break
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("sentence") or obj.get("content") or ""
            if not txt:
                continue
            roman = devanagari_to_latin(txt)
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
        help="Download full hiwiki-latest-abstract.xml.gz from Wikimedia instead of HF slice",
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    sources_log: list[dict] = []
    attempts_log: list[str] = []

    # 1. Hindi Wikipedia (CC BY-SA)
    wiki_file: Path | None = None
    if args.full_wiki_dump:
        target = raw_dir / "hiwiki-latest-abstract.xml.gz"
        print(f"Downloading {WIKI_ABSTRACT_URL} -> {target} ...")
        size_b = download_wikimedia_abstracts(target)
        wiki_file = target
        sources_log.append(
            {
                "name": "Hindi Wikipedia Abstracts Dump",
                "url": WIKI_ABSTRACT_URL,
                "license": "CC BY-SA 4.0 / GFDL",
                "download_date": today,
                "file": target.name,
                "records": "full dump (streamed XML)",
                "size_bytes": size_b,
                "sha256": sha256_file(target),
            }
        )
    else:
        target = raw_dir / "wikipedia_hi.jsonl"
        print(f"Downloading Hindi Wikipedia ({args.wiki_rows} rows) -> {target} ...")
        try:
            n = fetch_hf_rows_to_jsonl(
                "wikimedia/wikipedia", "20231101.hi", "train", target, args.wiki_rows, "wikipedia_hi"
            )
            wiki_file = target
            sources_log.append(
                {
                    "name": "Wikimedia Wikipedia (20231101.hi)",
                    "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
                    "license": hf_dataset_license("wikimedia/wikipedia"),
                    "download_date": today,
                    "file": target.name,
                    "records": n,
                    "size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
        except Exception as exc:
            attempts_log.append(f"wikimedia/wikipedia failed: {exc}; falling back to Wikimedia XML dump")
            xml_target = raw_dir / "hiwiki-latest-abstract.xml.gz"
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

    # 2. Second public Hindi corpus (IITB English-Hindi Hindi split / IndicCorp / CC-100)
    hindi_candidates = [
        ("cfilt/iitb-english-hindi", "default", "train", "iitb_hi"),
        ("ai4bharat/IndicCorpV2", "hin_Deva", "train", "indiccorp_hi"),
        ("Statmt/cc100", "hi", "train", "cc100_hi"),
    ]
    hindi2_file: Path | None = None
    for repo_id, cfg_name, split_name, src_label in hindi_candidates:
        target = raw_dir / f"{src_label}.jsonl"
        print(f"Trying second Hindi source {repo_id} ({cfg_name}) -> {target} ...")
        try:
            n = fetch_hf_rows_to_jsonl(repo_id, cfg_name, split_name, target, args.hindi_rows, src_label)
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
        except Exception as exc:
            attempts_log.append(f"{repo_id} ({cfg_name}): {exc}")

    # 3. Hinglish corpus (>= 1,000 docs)
    hinglish_candidates = [
        ("Abhishekcr448/Hinglish-Everyday-Conversations-1M", "default", "train", "hinglish_conv"),
        ("findnitish/hinglish-top", "default", "train", "hinglish_top"),
        ("cmu_hinglish_dog", "default", "train", "cmu_hinglish_dog"),
        ("L3Cube-Pune/HingCorpus", "default", "train", "l3cube_hingcorpus"),
    ]
    hinglish_ok = False
    for repo_id, cfg_name, split_name, src_label in hinglish_candidates:
        target = raw_dir / f"{src_label}.jsonl"
        print(f"Trying Hinglish source {repo_id} -> {target} ...")
        try:
            n = fetch_hf_rows_to_jsonl(repo_id, cfg_name, split_name, target, args.hinglish_rows, src_label)
            hinglish_ok = True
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
        except Exception as exc:
            attempts_log.append(f"{repo_id}: {exc}")

    if not hinglish_ok:
        src_for_fallback = hindi2_file or (wiki_file if wiki_file and wiki_file.suffix == ".jsonl" else None)
        if src_for_fallback is not None:
            fb_target = raw_dir / "hinglish_synthetic_fallback.jsonl"
            n = generate_hinglish_fallback(src_for_fallback, fb_target, limit=max(args.hinglish_rows, 1500))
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
