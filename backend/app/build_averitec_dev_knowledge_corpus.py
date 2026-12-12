"""Audit and build an offline AVeriTeC development knowledge corpus.

This module never opens a URL and never loads pickle files.  It reads only
JSON-lines members under ``output_dev`` and writes the generated corpus to an
explicit external path (SandDisk by default).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/Volumes/SandDisk/averitec/dev_knowledge_store")
DEFAULT_OUTPUT = Path("/Volumes/SandDisk/averitec/processed_dev_corpus")
DEFAULT_REPORT = ROOT / "data/reports/verification/averitec_dev_knowledge_store_audit.json"
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src"}
CHUNK_SIZE = 12000
CHUNK_OVERLAP = 1000


def _hash(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def canonical_url(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    parts = urlsplit(value.strip())
    query = [
        (key, val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
        if key.casefold() not in TRACKING_KEYS and not key.casefold().startswith("utm_")
    ]
    return urlunsplit(
        (parts.scheme.casefold(), parts.netloc.casefold(), parts.path, urlencode(query), "")
    )


def _source_files(source: Path) -> list[Path]:
    output = source / "output_dev"
    if not output.is_dir():
        raise FileNotFoundError(f"Expected development directory not found: {output}")
    files = sorted(p for p in output.glob("*.json") if not p.name.startswith("._"))
    if not files:
        raise ValueError(f"No supported JSON files found in {output}")
    return files


def _iter_records(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                yield line_number, None, str(exc)
                continue
            if not isinstance(value, dict):
                yield line_number, None, "record is not a JSON object"
                continue
            yield line_number, value, None


def _record_text(record: dict[str, Any]) -> str:
    values = record.get("url2text")
    if isinstance(values, list):
        return "\n".join(str(item) for item in values if isinstance(item, str)).strip()
    if isinstance(values, str):
        return values.strip()
    for key in ("text", "snippet", "content"):
        if isinstance(record.get(key), str):
            return str(record[key]).strip()
    return ""


def _chunks(text: str) -> Iterator[tuple[int, str]]:
    if len(text) <= CHUNK_SIZE:
        yield 0, text
        return
    start = 0
    index = 0
    while start < len(text):
        end = min(len(text), start + CHUNK_SIZE)
        yield index, text[start:end]
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
        index += 1


def audit_and_build(
    source: Path = DEFAULT_SOURCE,
    output: Path = DEFAULT_OUTPUT,
    report: Path = DEFAULT_REPORT,
    *,
    build: bool = True,
) -> dict[str, Any]:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not str(source).startswith("/Volumes/SandDisk/"):
        raise ValueError("The knowledge-store source must remain on SandDisk")
    if not str(output).startswith("/Volumes/SandDisk/"):
        raise ValueError("The generated corpus must remain on SandDisk")

    files = _source_files(source)
    if build and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty corpus directory: {output}")
    if build:
        output.mkdir(parents=True, exist_ok=False)
        corpus_path = output / "evidence_chunks.jsonl.partial"
        corpus_handle = corpus_path.open("x", encoding="utf-8")
    else:
        corpus_handle = None

    seen_hashes: set[str] = set()
    seen_documents: set[str] = set()
    missing = Counter()
    malformed: list[dict[str, Any]] = []
    language_counts: Counter[str] = Counter()
    url_count = 0
    record_count = 0
    duplicate_count = 0
    chunk_count = 0
    try:
        for member in files:
            for line_number, record, error in _iter_records(member):
                if error:
                    malformed.append({"member": str(member.relative_to(source)), "line": line_number, "error": error})
                    continue
                assert record is not None
                record_count += 1
                url = canonical_url(record.get("url"))
                if url:
                    url_count += 1
                else:
                    missing["url"] += 1
                text = _record_text(record)
                if not text:
                    missing["text"] += 1
                    continue
                language = str(record.get("language") or "unknown")
                language_counts[language] += 1
                digest = _hash(text)
                if digest in seen_hashes:
                    duplicate_count += 1
                    continue
                seen_hashes.add(digest)
                member_path = str(member.relative_to(source))
                document_id = _hash(f"{url or member_path}|{digest}")
                if document_id in seen_documents:
                    duplicate_count += 1
                    continue
                seen_documents.add(document_id)
                if corpus_handle is not None:
                    for chunk_index, chunk_text in _chunks(text):
                        chunk_id = _hash(f"{document_id}|{chunk_index}|{_hash(chunk_text)}")
                        item = {
                            "document_id": document_id,
                            "chunk_id": chunk_id,
                            "title": str(record.get("title") or record.get("query") or "AVeriTeC development evidence"),
                            "text": chunk_text,
                            "url": url,
                            "publisher": record.get("publisher"),
                            "source_category": str(record.get("source_category") or "unknown"),
                            "language": language if language in {"hi", "en", "hinglish", "romanized_hi"} else "en",
                            "content_hash": _hash(chunk_text),
                            "archive_member_path": member_path,
                            "source_record_id": record.get("claim_id"),
                            "retrieved_at": record.get("retrieved_at"),
                        }
                        corpus_handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                        chunk_count += 1
    finally:
        if corpus_handle is not None:
            corpus_handle.close()

    if corpus_handle is not None:
        final_path = output / "evidence_chunks.jsonl"
        corpus_path.replace(final_path)

    report_data = {
        "generated_at": datetime.now(UTC).isoformat(),
        "offline_only": True,
        "license": "CC-BY-NC-4.0",
        "source_path": str(source),
        "output_path": str(output) if build else None,
        "file_count": len(files),
        "json_file_count": len(files),
        "record_count": record_count,
        "document_count": len(seen_documents),
        "chunk_count": chunk_count,
        "source_url_count": url_count,
        "duplicate_content_count": duplicate_count,
        "unique_content_hash_count": len(seen_hashes),
        "content_hash_sample": sorted(seen_hashes)[:20],
        "missing_fields": dict(missing),
        "malformed_record_count": len(malformed),
        "malformed_records_sample": malformed[:20],
        "language_metadata": dict(language_counts),
        "unsupported_files": [str(p.relative_to(source)) for p in source.rglob("*") if p.is_file() and p.suffix.lower() != ".json"],
        "extraction_warnings": [
            "The corpus is derived from the official AVeriTeC development knowledge store.",
            "No URLs were opened; all processing was local and offline.",
            "MacOS ._ metadata files are ignored.",
        ],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(report_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    result = audit_and_build(args.source, args.output, args.report, build=not args.audit_only)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
