"""Build a frozen, explicitly synthetic HW3 benchmark with source-bound labels."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from app.corpus import chunks, sha256

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/20261111_itmo_bachelor_v1/documents.jsonl"
QUESTIONS = ROOT / "data/evaluation/hw3_questions.jsonl"
CORPUS = ROOT / "data/processed/hw3_v1/chunks.jsonl"

# Authored from the snapshot, before fitting or measuring the models.
RULE_QUESTIONS = {
    3: "На какой курс принимают абитуриентов бакалавриата?",
    4: "Какое образование необходимо иметь для поступления в бакалавриат?",
    10: "Поступление в бакалавриат проводится по конкурсу?",
    13: "Какие списки университет формирует по каждой конкурсной группе?",
    33: "Какое максимальное количество баллов можно получить за вступительный экзамен?",
    35: "Можно ли сдавать внутренние вступительные испытания дистанционно?",
    36: "Сколько действуют результаты внутренних экзаменов университета?",
    37: "Сколько раз разрешено сдавать каждый внутренний вступительный экзамен?",
    38: "На каком языке проходят внутренние вступительные испытания?",
    40: "Что делать, если пропустил внутренний экзамен по болезни?",
    41: "Предусмотрен ли резервный день внутренних вступительных экзаменов?",
    43: "В какой срок публикуют результаты внутренних вступительных испытаний?",
    44: "Когда можно ознакомиться с проверенной работой вступительного экзамена?",
    45: "Можно ли подать апелляцию на результат внутреннего экзамена?",
    58: "Нужны ли отдельные заявления на бюджет и платные места?",
    62: "Как обозначаются приоритеты зачисления и какой из них выше?",
    64: "Где указать необходимость специальных условий на вступительных испытаниях?",
    65: "На каком языке нужно подавать заявление о приеме?",
    66: "Можно ли изменить конкурсные группы и приоритеты после подачи заявления?",
    69: "Нужен ли заверенный перевод документов, выданных на иностранном языке?",
    70: "Нужна ли легализация документов об образовании из другой страны?",
    71: "Проверяет ли университет подлинность документов поступающих?",
    72: "В каком виде формируется личное дело поступающего?",
    74: "Где поступающему получить свой уникальный код?",
    75: "Как часто обновляются списки подавших заявление?",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-local", action="store_true")
    args = parser.parse_args()
    if CORPUS.exists() or (QUESTIONS.exists() and not args.rebuild_local):
        raise FileExistsError("Use a new dataset version; frozen inputs cannot be overwritten")
    docs = {r["url"]: r for r in read_jsonl(RAW) if r["status"] == "ok"}
    with (ROOT / "reports/data/20261111_itmo_bachelor_reviewed_v2/documents.csv").open() as f:
        eligible = {r["url"] for r in csv.DictReader(f) if r["retrieval_eligible"] == "True"}
    legacy = read_jsonl(ROOT / "data/evaluation/development_questions.jsonl")
    fragments, facts = [], []

    def add_fragment(doc: dict, start: int, end: int, kind: str) -> None:
        text = doc["text"][start:end]
        for c in chunks(text, 180, 30):
            a, b = start + c.start, start + c.end
            fragments.append(
                {
                    "chunk_id": sha256(f"{doc['url']}:{a}:{b}".encode())[:20],
                    "url": doc["url"],
                    "title": doc["title"],
                    "start": a,
                    "end": b,
                    "text": doc["text"][a:b],
                    "kind": kind,
                }
            )

    def fact(doc: dict, start: int, end: int, question: str, group: str, topic: str) -> None:
        excerpt = doc["text"][start:end].strip()
        start = doc["text"].index(excerpt, start, end)
        end = start + len(excerpt)
        facts.append(
            {
                "group_id": group,
                "topic": topic,
                "question": question,
                "relevant_url": doc["url"],
                "raw_sha256": doc["raw_sha256"],
                "evidence_start": start,
                "evidence_end": end,
                "evidence_sha256": sha256(excerpt.encode()),
                "reference_answer": excerpt,
                "expected_action": "answer_from_snapshot",
            }
        )

    for url in sorted(eligible):
        doc = docs[url]
        add_fragment(doc, 0, len(doc["text"]), "window")

    faq = docs["https://abit.itmo.ru/faq"]
    matches = list(re.finditer(r"(?m)^([^\n]+\?)\n", faq["text"]))
    # The first FAQ mixes bachelor/master deadlines. Keep it as development in HW2.
    for i, m in enumerate(matches[1:], 1):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(faq["text"])
        start = m.end()
        text = faq["text"][start:end].strip()
        # Section headings are separate lines after the answer.
        text = re.sub(
            r"\n(?:ЕГЭ|Зачисление|Военный учебный центр|Контракт|Льготы|Олимпиады|Разное)$",
            "",
            text,
        )
        end = start + len(text)
        add_fragment(faq, m.start(), end, "faq")
        group = f"faq_{i:02}"
        if i in {13, 15}:
            group = "faq_military_deferral"
        if i in {10, 11}:
            group = "faq_passing_score"
        fact(faq, start, end, m.group(1), group, "faq")

    rules = docs["https://abit.itmo.ru/page/66"]
    matches = list(re.finditer(r"(?m)^(\d{1,3})\.\s", rules["text"]))
    for i, m in enumerate(matches):
        number = int(m.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(rules["text"])
        add_fragment(rules, m.start(), end, "numbered_rule")
        if number not in RULE_QUESTIONS:
            continue
        start = m.end()
        excerpt = rules["text"][start:end].strip()
        # Long provisions are not silently shortened into incomplete labels.
        if len(excerpt.split()) > 170:
            continue
        group = "rules_reserve_day" if number in {40, 41} else f"rule_{number}"
        fact(rules, start, start + len(excerpt), RULE_QUESTIONS[number], group, "rules")

    with (ROOT / "data/sources/program_sections.csv").open() as f:
        sections = {r["url"]: r for r in csv.DictReader(f)}
    for url, doc in sorted(docs.items()):
        if "/program/bachelor/" not in url:
            continue
        if url in sections:
            section = sections[url]
            assert doc["raw_sha256"] == section["raw_sha256"]
            a, b = int(section["start"]), int(section["end"])
            assert sha256(doc["text"][a:b].encode()) == section["text_sha256"]
        else:
            a = doc["text"].lower().find("о программе\n")
            if a < 0:
                continue
            b = doc["text"].find("Учебный план", a)
            if b < 0:
                continue
        add_fragment(doc, a, b, "program_description")
        a = doc["text"].find("\n", a) + 1
        # First complete descriptive paragraph; never a year/fee from mixed pages.
        b = doc["text"].find("\n", a)
        if b <= a or b - a < 80:
            continue
        fact(
            doc,
            a,
            b,
            f"О чем программа бакалавриата «{doc['title']}»?",
            "program_" + url.rsplit("/", 1)[-1],
            "programs",
        )

    # Any overlap with open HW2 evidence is development only, including its paraphrases.
    legacy_groups = {
        f["group_id"]
        for f in facts
        for q in legacy
        if q["expected_action"] == "answer_from_snapshot"
        and f["relevant_url"] == q["relevant_url"]
        and f["evidence_start"] < q["evidence_end"]
        and q["evidence_start"] < f["evidence_end"]
    }
    # Three paraphrases share a fact family. Cross-topic duplicate facts were grouped above.
    questions = []
    for f in facts:
        value = int(sha256(("hw3-v1-2026:" + f["group_id"]).encode())[:8], 16) % 100
        split = (
            "train"
            if value < 55
            else "validation"
            if value < 70
            else "calibration"
            if value < 85
            else "test"
        )
        if f["group_id"] in legacy_groups:
            split = "development"
        variants = [
            f["question"],
            "Подскажите, пожалуйста: " + f["question"],
            "Поступаю в ИТМО на бакалавриат. " + f["question"],
        ]
        for j, question in enumerate(variants):
            questions.append(
                {
                    **f,
                    "question": question,
                    "split": split,
                    "question_id": f"{f['group_id']}_{f['evidence_start']}_{j}",
                    "provenance": "model_authored_template_paraphrase_not_human",
                }
            )
    fragments = sorted({f["chunk_id"]: f for f in fragments}.values(), key=lambda f: f["chunk_id"])
    expected = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    if QUESTIONS.exists() and QUESTIONS.read_text() != expected:
        raise ValueError("Rebuilt labels differ from the frozen benchmark; use the exact snapshot")
    write_jsonl(CORPUS, fragments)
    if not QUESTIONS.exists():
        write_jsonl(QUESTIONS, questions)
    manifest = {
        "raw_sha256": sha256(RAW.read_bytes()),
        "questions_sha256": sha256(QUESTIONS.read_bytes()),
        "corpus_sha256": sha256(CORPUS.read_bytes()),
        "chunks": len(fragments),
        "questions": dict(Counter(q["split"] for q in questions)),
        "groups": dict(Counter({q["group_id"]: q["split"] for q in questions}.values())),
        "topics": dict(Counter(q["topic"] for q in questions)),
        "legacy_overlap_groups": sorted(legacy_groups),
        "split_seed": "sha256(hw3-v1-2026:group_id), buckets 55/15/15/15",
        "limitations": [
            "synthetic templated questions, no independent human annotation",
            "one known evidence span, not exhaustive relevance judgments",
            "shared templates across splits; not a natural-user benchmark",
            "smaller than planned 150/50/100/150; not acceptance testing",
        ],
    }
    path = ROOT / "reports/hw3/data_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
