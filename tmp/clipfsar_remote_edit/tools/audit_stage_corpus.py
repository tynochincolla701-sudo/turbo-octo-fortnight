"""Read-only rule audit for normalized ordered-stage corpora.

The script reports suspicious descriptions; it never edits or rewrites YAML.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml


FIELDS = [
    "class_name", "stage_1", "stage_2", "stage_3",
    "observable_stage_1", "observable_stage_2", "observable_stage_3",
    "ordered_structure_valid", "cyclic_or_repetitive",
    "static_or_continuous_action", "description_too_generic",
    "possible_semantic_error", "notes",
]

CYCLIC = {"chew", "clap", "dribble", "ride bike", "run", "shake hands", "walk", "wave"}
STATIC_CONTINUOUS = {"handstand", "sit", "stand", "smile", "smoke", "talk"}
GENERIC_PHRASES = ("preparing to", "starting the", "continuing to", "completing the")
NON_VISUAL = ("to show affection", "passionately", "sufficient", "intending", "thinking")
KNOWN_SEMANTIC_ERRORS = {
    "drink": "stage 3 says 'inhaling the liquid'; likely verb-level semantic error",
}


def _stages(value):
    if isinstance(value, dict):
        value = value.get("sub_act_en_li", value.get("stages", []))
    return list(value) if isinstance(value, list) else []


def audit(corpus_path: Path):
    corpus = yaml.safe_load(corpus_path.read_text(encoding="utf-8")) or {}
    rows = []
    for class_name, value in corpus.items():
        stages = _stages(value)
        padded = (stages + [""] * 3)[:3]
        lower = [str(stage).lower() for stage in padded]
        observable = [bool(stage) and not any(term in stage for term in NON_VISUAL) for stage in lower]
        cyclic = class_name.lower() in CYCLIC or any(
            term in " ".join(lower) for term in ("repeat", "rhythm", "continuously", "multiple")
        )
        static = class_name.lower() in STATIC_CONTINUOUS or any(
            term in " ".join(lower) for term in ("maintaining", "keep", "holding")
        )
        generic = sum(any(term in stage for term in GENERIC_PHRASES) for stage in lower) >= 2
        notes = []
        if cyclic:
            notes.append("ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily")
        if static:
            notes.append("continuous/static evidence may not contain three distinct temporal stages")
        if not all(observable):
            notes.append("contains a weakly or non-visually observable phrase")
        if generic:
            notes.append("multiple descriptions are generic transition templates")
        semantic_note = KNOWN_SEMANTIC_ERRORS.get(class_name.lower(), "")
        if semantic_note:
            notes.append(semantic_note)
        rows.append({
            "class_name": class_name,
            "stage_1": padded[0], "stage_2": padded[1], "stage_3": padded[2],
            "observable_stage_1": observable[0], "observable_stage_2": observable[1],
            "observable_stage_3": observable[2],
            "ordered_structure_valid": len(stages) == 3 and all(bool(s.strip()) for s in padded),
            "cyclic_or_repetitive": cyclic,
            "static_or_continuous_action": static,
            "description_too_generic": generic,
            "possible_semantic_error": bool(semantic_note),
            "notes": "; ".join(notes) or "no rule-based flag; manual review still recommended",
        })
    return rows


def write_reports(rows, csv_path: Path, md_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    flagged = [row for row in rows if any(row[key] for key in (
        "cyclic_or_repetitive", "static_or_continuous_action",
        "description_too_generic", "possible_semantic_error",
    )) or not all(row[f"observable_stage_{index}"] for index in (1, 2, 3))]
    lines = [
        "# HMDB51 stage corpus audit", "",
        "This is a read-only, rule-based audit. No corpus entry was rewritten.", "",
        f"- Classes audited: {len(rows)}", f"- Classes flagged for manual review: {len(flagged)}", "",
        "| class | cyclic | static/continuous | generic | semantic error | notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in flagged:
        note = str(row["notes"]).replace("|", "\\|")
        lines.append(
            f"| {row['class_name']} | {row['cyclic_or_repetitive']} | "
            f"{row['static_or_continuous_action']} | {row['description_too_generic']} | "
            f"{row['possible_semantic_error']} | {note} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.corpus)
    write_reports(rows, args.csv, args.markdown)
    print(f"audited={len(rows)} csv={args.csv} markdown={args.markdown}")


if __name__ == "__main__":
    main()
