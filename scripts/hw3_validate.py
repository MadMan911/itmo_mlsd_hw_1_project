"""Verify public HW3 contracts; optionally verify full locally retained source texts."""

from __future__ import annotations

import argparse
import json

from scripts.evaluate_bm25 import validate_questions
from scripts.hw3_common import MODEL
from scripts.hw3_data import CORPUS, QUESTIONS, RAW, ROOT, read_jsonl

from app.corpus import sha256


def validate_public() -> None:
    questions = read_jsonl(QUESTIONS)
    manifest = json.loads((ROOT / "reports/hw3/data_manifest.json").read_text())
    if sha256(QUESTIONS.read_bytes()) != manifest["questions_sha256"]:
        raise ValueError("Published question manifest mismatch")
    groups, texts = {}, {}
    for q in questions:
        previous = groups.setdefault(q["group_id"], q["split"])
        if previous != q["split"]:
            raise ValueError("Question group leakage")
        previous = texts.setdefault(q["evidence_sha256"], q["split"])
        if previous != q["split"]:
            raise ValueError("Identical evidence leaks across splits")
        if sha256(q["reference_answer"].encode()) != q["evidence_sha256"]:
            raise ValueError("Reference answer differs from bound evidence")
        if not q["provenance"].startswith("model_authored"):
            raise ValueError("Provenance missing")
    legacy = read_jsonl(ROOT / "data/evaluation/development_questions.jsonl")
    for q in questions:
        if q["split"] == "development":
            continue
        for old in legacy:
            if old["expected_action"] != "answer_from_snapshot":
                continue
            if (
                q["relevant_url"] == old["relevant_url"]
                and q["evidence_start"] < old["evidence_end"]
                and old["evidence_start"] < q["evidence_end"]
            ):
                raise ValueError("Open HW2 evidence leaks into new evaluation")
    model = json.loads(MODEL.read_text())
    if model["questions_sha256"] != manifest["questions_sha256"]:
        raise ValueError("Model was fitted on another dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    validate_public()
    if args.local:
        manifest = json.loads((ROOT / "reports/hw3/data_manifest.json").read_text())
        if sha256(RAW.read_bytes()) != manifest["raw_sha256"]:
            raise ValueError("Raw snapshot mismatch; a new scrape is not the historical snapshot")
        if sha256(CORPUS.read_bytes()) != manifest["corpus_sha256"]:
            raise ValueError("Corpus mismatch")
        docs = {r["url"]: r for r in read_jsonl(RAW) if r["status"] == "ok"}
        validate_questions(read_jsonl(QUESTIONS), docs)
        for c in read_jsonl(CORPUS):
            if docs[c["url"]]["text"][c["start"] : c["end"]] != c["text"]:
                raise ValueError("Chunk offsets do not recover source text")
    print("HW3 data/model contracts verified" + (" including local sources" if args.local else ""))


if __name__ == "__main__":
    main()
