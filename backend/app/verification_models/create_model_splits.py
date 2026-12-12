"""Create a leakage-safe internal train/validation split for AVeriTeC models.

Groups records by claim hash, canonical URL, evidence text hash, and
evidence document identity to guarantee zero cross-split leakage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.averitec_utils import load_jsonl
from app.verification_canonicalize import record_signatures, stable_hash

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "data/processed/verification/averitec/train.jsonl"
OUTPUT_DIR = ROOT / "data/splits/verification/averitec_model_train"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.json"
TARGET_VAL_RATIO = 0.20
SEED = 42


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        lr, rr = self.find(left), self.find(right)
        if lr != rr:
            self.parent[rr] = lr


def create_model_splits(
    source_path: Path = SOURCE_PATH,
    output_dir: Path = OUTPUT_DIR,
    val_ratio: float = TARGET_VAL_RATIO,
    seed: int = SEED,
) -> dict[str, Any]:
    records = load_jsonl(source_path)
    if not records:
        raise ValueError(f"No records found in {source_path}")

    # 1. Compute signatures for each record
    record_items = []
    for r in records:
        sig = record_signatures(r)
        record_items.append({"record": r, "sig": sig, "id": str(r["record_id"])})

    ids = [item["id"] for item in record_items]
    uf = _UnionFind(ids)

    key_records: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for item in record_items:
        rec_id = item["id"]
        sig = item["sig"]
        for key_type, vals in (
            ("claim", [sig["claim_hash"]]),
            ("url", sig["url_hashes"]),
            ("evidence", sig["evidence_hashes"]),
            ("document", sig["evidence_document_hashes"]),
        ):
            for v in vals:
                if v:
                    key_records[(key_type, v)].append(rec_id)

    for rec_ids in key_records.values():
        first = rec_ids[0]
        for other in rec_ids[1:]:
            uf.union(first, other)

    # 2. Group items by connected component
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in record_items:
        root = uf.find(item["id"])
        groups[root].append(item)

    # Deterministic group sorting
    group_list = []
    for root, members in groups.items():
        member_ids = sorted(m["id"] for m in members)
        group_hash = stable_hash("|".join(member_ids)).removeprefix("sha256:")[:16]
        group_list.append({
            "group_id": f"group-{group_hash}",
            "size": len(members),
            "members": members,
            "labels": Counter(str(m["record"].get("label")) for m in members),
        })

    rng = random.Random(seed)
    rng.shuffle(group_list)
    # Sort slightly by size descending so large clusters are placed first
    group_list.sort(key=lambda g: g["size"], reverse=True)

    target_val_count = int(len(records) * val_ratio)
    train_groups = []
    val_groups = []
    val_count = 0

    # Label-balanced greedy allocation
    val_labels = Counter()

    for g in group_list:
        # Check if adding to validation keeps ratio and doesn't severely overshoot
        if val_count + g["size"] <= target_val_count + 15:
            val_groups.append(g)
            val_count += g["size"]
            val_labels.update(g["labels"])
        else:
            train_groups.append(g)

    train_records = [m["record"] for g in train_groups for m in g["members"]]
    val_records = [m["record"] for g in val_groups for m in g["members"]]

    # Sort deterministically by record_id
    train_records.sort(key=lambda r: str(r.get("record_id")))
    val_records.sort(key=lambda r: str(r.get("record_id")))

    # 3. Verification of Zero Leakage
    def get_keys(recs: list[dict[str, Any]]) -> dict[str, set[str]]:
        claims, urls, evidence, docs = set(), set(), set(), set()
        for r in recs:
            s = record_signatures(r)
            claims.add(s["claim_hash"])
            urls.update(s["url_hashes"])
            evidence.update(s["evidence_hashes"])
            docs.update(s["evidence_document_hashes"])
        return {"claims": claims, "urls": urls, "evidence": evidence, "docs": docs}

    train_keys = get_keys(train_records)
    val_keys = get_keys(val_records)

    claim_leak = train_keys["claims"] & val_keys["claims"]
    url_leak = train_keys["urls"] & val_keys["urls"]
    ev_leak = train_keys["evidence"] & val_keys["evidence"]
    doc_leak = train_keys["docs"] & val_keys["docs"]

    if claim_leak or url_leak or ev_leak or doc_leak:
        raise ValueError(
            f"Cross-split leakage detected! Claims: {len(claim_leak)}, URLs: {len(url_leak)}, "
            f"Evidence: {len(ev_leak)}, Docs: {len(doc_leak)}"
        )

    # 4. Save files
    output_dir.mkdir(parents=True, exist_ok=True)
    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "validation.jsonl"

    with train_file.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_file.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_hash = hashlib.sha256(train_file.read_bytes()).hexdigest()
    val_hash = hashlib.sha256(val_file.read_bytes()).hexdigest()

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "averitec",
        "split_type": "group_safe_model_train_validation",
        "source_path": str(source_path),
        "total_source_records": len(records),
        "total_overlap_groups": len(group_list),
        "train_group_count": len(train_groups),
        "validation_group_count": len(val_groups),
        "train_record_count": len(train_records),
        "validation_record_count": len(val_records),
        "validation_ratio_actual": round(len(val_records) / len(records), 4),
        "train_labels": dict(Counter(str(r.get("label")) for r in train_records)),
        "validation_labels": dict(Counter(str(r.get("label")) for r in val_records)),
        "leakage_verification": {
            "claim_overlap": len(claim_leak),
            "url_overlap": len(url_leak),
            "evidence_text_overlap": len(ev_leak),
            "evidence_document_overlap": len(doc_leak),
            "status": "PASSED_ZERO_LEAKAGE",
        },
        "artifacts": {
            "train_file": str(train_file),
            "train_sha256": train_hash,
            "validation_file": str(val_file),
            "validation_sha256": val_hash,
        },
        "license": "CC-BY-NC-4.0",
        "official_dev_untouched": True,
    }

    manifest_file = output_dir / "split_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = create_model_splits()
    print(json.dumps(m, indent=2, ensure_ascii=False))
