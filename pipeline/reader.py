"""Stage 1: Streaming, fault-tolerant input reader for raw corpus files."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .config import PipelineConfig

TEXT_FIELD_PRIORITY = (
    "text",
    "content",
    "body",
    "sentence",
    "document",
    "article",
    "abstract",
    "transcript",
    "utterance",
    "message",
    "hindi",
    "hi",
    "hinglish",
    "prompt",
    "response",
    "output",
)

METADATA_FIELDS = {
    "id",
    "doc_id",
    "url",
    "source",
    "lang",
    "language",
    "date",
    "timestamp",
    "title",
    "hash",
    "sha256",
    "license",
}

SUPPORTED_SUFFIXES = (
    ".jsonl.gz",
    ".json.gz",
    ".txt.gz",
    ".csv.gz",
    ".tsv.gz",
    ".xml.gz",
    ".jsonl",
    ".json",
    ".txt",
    ".csv",
    ".tsv",
    ".xml",
    ".parquet",
)


@dataclass
class RawRecord:
    """One streamed raw document before normalization/cleaning."""

    doc_id: str
    text: str
    source: str
    file_rel_path: str
    record_index: int
    raw_lang_hint: str | None = None


@dataclass
class ReaderStats:
    """Tracks discovered input files, hashes, and malformed record skips."""

    input_files: list[str] = field(default_factory=list)
    file_hashes: dict[str, str] = field(default_factory=dict)
    file_sizes: dict[str, int] = field(default_factory=dict)
    total_records_seen: int = 0
    skipped_malformed: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)

    def record_skip(self, reason: str) -> None:
        self.skipped_malformed += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


def compute_file_sha256(path: Path) -> str:
    """Stream-compute SHA-256 hex digest of a file without loading it into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def discover_input_files(raw_dir: Path) -> list[Path]:
    """Return sorted list of supported raw data files inside raw_dir."""
    files: list[Path] = []
    for root, dirs, filenames in os.walk(raw_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            low = fname.lower()
            if low in {"sources.md", "sources_meta.json", "readme.md"}:
                continue
            if low.endswith(".sha256") or low.endswith(".tmp"):
                continue
            if any(low.endswith(sfx) for sfx in SUPPORTED_SUFFIXES):
                files.append(Path(root) / fname)
    files.sort(key=lambda p: p.relative_to(raw_dir).as_posix())
    return files


def make_doc_id(file_rel_path: str, record_index: int, raw_text: str) -> str:
    """Deterministic unique ID per raw input document."""
    payload = f"{file_rel_path}\0{record_index}\0{hashlib.sha256(raw_text.encode('utf-8', errors='replace')).hexdigest()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _extract_text_from_obj(obj: object) -> tuple[str | None, str | None, str | None]:
    """Extract (text, source_hint, lang_hint) from an arbitrary JSON/dict object."""
    if isinstance(obj, str):
        return obj, None, None
    if not isinstance(obj, dict):
        return None, None, None

    source_hint = None
    for k in ("source", "dataset", "origin"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            source_hint = v.strip()
            break

    lang_hint = None
    for k in ("lang", "language"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            lang_hint = v.strip()
            break

    for key in TEXT_FIELD_PRIORITY:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            title = obj.get("title")
            if isinstance(title, str) and title.strip() and key != "title" and title.strip() not in val:
                return f"{title.strip()}\n{val}", source_hint, lang_hint
            return val, source_hint, lang_hint

    # Handle nested dict fields (e.g. translation: {"hi": "...", "en": "..."})
    for key in ("translation", "data", "row"):
        nested = obj.get(key)
        if isinstance(nested, dict):
            for lang_k in ("hi", "hinglish", "hi-Latn", "en"):
                if isinstance(nested.get(lang_k), str) and nested[lang_k].strip():
                    return nested[lang_k], source_hint, lang_k

    # Generic fallback: pick the longest string value that is not obvious metadata
    best_str = ""
    for k, v in obj.items():
        if k.lower() in METADATA_FIELDS:
            continue
        if isinstance(v, str) and len(v) > len(best_str):
            best_str = v
    if best_str.strip():
        return best_str, source_hint, lang_hint

    return None, source_hint, lang_hint


def _open_text_stream(path: Path, encodings: tuple[str, ...]):
    """Yield decoded text lines, falling back across encodings if needed."""
    is_gz = path.name.lower().endswith(".gz")
    last_err: Exception | None = None
    for enc in encodings:
        try:
            if is_gz:
                with gzip.open(path, "rt", encoding=enc, errors="strict") as f:
                    for line in f:
                        yield line
                    return
            else:
                with path.open("rt", encoding=enc, errors="strict") as f:
                    for line in f:
                        yield line
                    return
        except (UnicodeDecodeError, OSError, EOFError) as exc:
            last_err = exc
            continue

    # Last-resort lossy UTF-8 stream so a single bad byte never halts the run
    try:
        if is_gz:
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    yield line
        else:
            with path.open("rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    yield line
    except Exception as exc:  # pragma: no cover - extreme file corruption
        raise RuntimeError(f"Unreadable stream {path}: {last_err or exc}") from exc


def _iter_jsonl(path: Path, config: PipelineConfig, stats: ReaderStats) -> Iterator[tuple[str, str | None, str | None]]:
    for line in _open_text_stream(path, config.fallback_encodings):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except Exception:
            stats.record_skip("invalid_json_line")
            continue
        text, src, lang = _extract_text_from_obj(obj)
        if text is None:
            stats.record_skip("missing_text_field")
            continue
        yield text, src, lang


def _iter_json(path: Path, config: PipelineConfig, stats: ReaderStats) -> Iterator[tuple[str, str | None, str | None]]:
    try:
        raw_str = "".join(_open_text_stream(path, config.fallback_encodings))
        data = json.loads(raw_str)
    except Exception:
        stats.record_skip("invalid_json_file")
        return

    if isinstance(data, dict):
        for container_key in ("data", "records", "rows", "items", "documents"):
            if isinstance(data.get(container_key), list):
                data = data[container_key]
                break
        else:
            data = [data]

    if not isinstance(data, list):
        stats.record_skip("unsupported_json_root")
        return

    for item in data:
        try:
            text, src, lang = _extract_text_from_obj(item)
            if text is None:
                stats.record_skip("missing_text_field")
                continue
            yield text, src, lang
        except Exception:
            stats.record_skip("malformed_json_item")


def _iter_txt(path: Path, config: PipelineConfig, stats: ReaderStats) -> Iterator[tuple[str, str | None, str | None]]:
    # Peek first 200 lines to decide paragraph-mode vs line-mode cleanly while streaming
    lines_iter = _open_text_stream(path, config.fallback_encodings)
    head: list[str] = []
    for _ in range(200):
        try:
            head.append(next(lines_iter))
        except StopIteration:
            break

    has_blank_sep = any(not ln.strip() for ln in head)

    def all_lines():
        yield from head
        yield from lines_iter

    if has_blank_sep:
        buf: list[str] = []
        for ln in all_lines():
            if ln.strip():
                buf.append(ln.rstrip("\r\n"))
            elif buf:
                yield "\n".join(buf), None, None
                buf.clear()
        if buf:
            yield "\n".join(buf), None, None
    else:
        for ln in all_lines():
            s = ln.strip()
            if s:
                yield s, None, None


def _iter_csv_tsv(
    path: Path, delimiter: str, config: PipelineConfig, stats: ReaderStats
) -> Iterator[tuple[str, str | None, str | None]]:
    stream = _open_text_stream(path, config.fallback_encodings)
    try:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            return
        for row in reader:
            try:
                text, src, lang = _extract_text_from_obj(row)
                if text is None:
                    stats.record_skip("missing_text_field")
                    continue
                yield text, src, lang
            except Exception:
                stats.record_skip("malformed_delimited_row")
    except Exception:
        stats.record_skip("malformed_delimited_file")


def _iter_xml(path: Path, stats: ReaderStats) -> Iterator[tuple[str, str | None, str | None]]:
    """Stream Wikimedia abstract XML or MediaWiki pages XML with O(1) memory."""
    is_gz = path.name.lower().endswith(".gz")
    opener = gzip.open if is_gz else open
    try:
        with opener(path, "rb") as f:
            context = ET.iterparse(f, events=("end",))
            for _, elem in context:
                tag = elem.tag.rsplit("}", 1)[-1]
                if tag == "doc":
                    title = (elem.findtext("title") or "").strip()
                    abstract = (elem.findtext("abstract") or "").strip()
                    # Strip standard Wikipedia prefix "विकिपीडिया: " / "Wikipedia: "
                    if title.startswith("विकिपीडिया: "):
                        title = title[len("विकिपीडिया: ") :].strip()
                    combined = f"{title}\n{abstract}".strip() if title and abstract else (abstract or title)
                    if combined:
                        yield combined, "wikipedia_hi", "hi"
                    else:
                        stats.record_skip("empty_xml_doc")
                    elem.clear()
                elif tag == "page":
                    ns = elem.findtext("./{*}ns") or elem.findtext("ns") or "0"
                    if ns.strip() == "0":
                        title = (elem.findtext("./{*}title") or elem.findtext("title") or "").strip()
                        body = (
                            elem.findtext("./{*}revision/{*}text")
                            or elem.findtext("revision/text")
                            or ""
                        ).strip()
                        if body:
                            combined = f"{title}\n{body}".strip() if title else body
                            yield combined, "wikipedia_hi", "hi"
                    elem.clear()
    except Exception:
        stats.record_skip("malformed_xml_stream")


def _iter_parquet(path: Path, stats: ReaderStats) -> Iterator[tuple[str, str | None, str | None]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise ImportError(
            f"Cannot read {path.name}: 'pyarrow' is required for .parquet files. Run: pip install pyarrow"
        ) from exc

    try:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                text, src, lang = _extract_text_from_obj(row)
                if text is None:
                    stats.record_skip("missing_text_field")
                    continue
                yield text, src, lang
    except Exception:
        stats.record_skip("malformed_parquet_file")


def stream_raw_directory(
    raw_dir: Path, config: PipelineConfig, stats: ReaderStats | None = None
) -> Iterator[RawRecord]:
    """Stream RawRecords deterministically across all files in raw_dir."""
    if stats is None:
        stats = ReaderStats()

    files = discover_input_files(raw_dir)
    for path in files:
        rel = path.relative_to(raw_dir).as_posix()
        stats.input_files.append(rel)
        stats.file_hashes[rel] = compute_file_sha256(path)
        stats.file_sizes[rel] = path.stat().st_size

        low = path.name.lower()
        default_source = path.stem.split(".")[0]

        if low.endswith(".jsonl") or low.endswith(".jsonl.gz"):
            row_iter = _iter_jsonl(path, config, stats)
        elif low.endswith(".json") or low.endswith(".json.gz"):
            row_iter = _iter_json(path, config, stats)
        elif low.endswith(".txt") or low.endswith(".txt.gz"):
            row_iter = _iter_txt(path, config, stats)
        elif low.endswith(".csv") or low.endswith(".csv.gz"):
            row_iter = _iter_csv_tsv(path, ",", config, stats)
        elif low.endswith(".tsv") or low.endswith(".tsv.gz"):
            row_iter = _iter_csv_tsv(path, "\t", config, stats)
        elif low.endswith(".xml") or low.endswith(".xml.gz"):
            row_iter = _iter_xml(path, stats)
        elif low.endswith(".parquet"):
            row_iter = _iter_parquet(path, stats)
        else:
            continue

        idx = 0
        try:
            for text, src_hint, lang_hint in row_iter:
                stats.total_records_seen += 1
                doc_id = make_doc_id(rel, idx, text)
                yield RawRecord(
                    doc_id=doc_id,
                    text=text,
                    source=src_hint or default_source,
                    file_rel_path=rel,
                    record_index=idx,
                    raw_lang_hint=lang_hint,
                )
                idx += 1
        except ImportError:
            raise
        except Exception:
            stats.record_skip("stream_read_error")
            continue

