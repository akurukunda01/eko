
import argparse
import ast
import csv
import json
from pathlib import Path

from .data import ANSWER_SEPARATOR

SOURCE = Path("ecgqa/ptbxl")
QUESTIONS = SOURCE / "template" / "test"
OPTIONS_FILE = SOURCE / "answers_for_each_template.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecg-qa", required=True, type=Path, help="ecg-qa checkout")
    parser.add_argument("--opentslm", required=True, type=Path, help="ecg_qa_cot_test.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.ecg_qa.expanduser()

    selected = opentslm_questions(args.opentslm.expanduser())
    questions = [row for row in ecg_qa_questions(root) if question_key(row) in selected]
    missing = len(selected) - len(questions)
    if missing:
        parser.error(f"{missing} OpenTSLM questions are not in ECG-QA's template test split")

    questions.sort(key=lambda row: row["sample_id"])
    templates = {row["template_id"] for row in questions}
    test = {"options": {template: names for template, names in template_options(root).items()
                        if template in templates},
            "questions": [record(row) for row in questions]}
    args.output.write_text(json.dumps(test) + "\n")
    print(f"{len(questions)} questions, {len(templates)} templates: {args.output}")


def question_key(row):
    """Identify a question by the fields ECG-QA and OpenTSLM share."""
    return tuple(row["ecg_id"]), int(row["template_id"]), row["question"].strip()


def opentslm_questions(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {question_key({**row, "ecg_id": ast.literal_eval(row["ecg_id"])})
                for row in csv.DictReader(stream)}


def ecg_qa_questions(root):
    files = sorted((root / QUESTIONS).glob("*.json"))
    if not files:
        raise SystemExit(f"No ECG-QA template test questions under {root}")
    for file in files:
        yield from json.loads(file.read_text())


def template_options(root):
    """Read each template's answer options. The answer line separates them, so none may
    contain the separator."""
    with (root / OPTIONS_FILE).open(newline="") as stream:
        options = {int(row["template_id"]): ast.literal_eval(row["classes"])
                   for row in csv.DictReader(stream)}
    for template, names in options.items():
        if any(ANSWER_SEPARATOR in name for name in names):
            raise SystemExit(f"Template {template} has an option containing {ANSWER_SEPARATOR!r}")
    return options


def record(row):
    (ecg_id,) = row["ecg_id"]
    return {"sample_id": row["sample_id"], "ecg_id": ecg_id,
            "template_id": row["template_id"], "question_type": row["question_type"],
            "attribute_type": row["attribute_type"], "question": row["question"],
            "answer": sorted(row["answer"])}


if __name__ == "__main__":
    main()
