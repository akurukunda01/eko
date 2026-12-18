"""ECG-QA questions about PTB-XL waveforms.

ECG-QA: Oh et al., "ECG-QA: A Comprehensive Question Answering Dataset Combined With
Electrocardiogram" (arXiv:2306.15681). Reads the test file prepare.py writes.
"""

import json
from pathlib import Path

# Verify questions have one answer. Choose and query answers are sets.
ONE_ANSWER_TYPE = "single-verify"

ANSWER_PREFIX = "Answer:"
ANSWER_SEPARATOR = ";"

# ECG-QA's answer when no option applies.
NO_ANSWER = "none"


def load_cases(path, *, end_marker="", max_samples=None):
    """Return one single-turn case per question, in file order.

    end_marker is the text the agent must write after its answer line, if any.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"No ECG-QA test file at {path}; --dataset must be the file "
                         "benchmark.ecg_qa.prepare writes")
    test = json.loads(path.read_text())
    options = {int(template): tuple(names) for template, names in test["options"].items()}
    return [_case(row, options[row["template_id"]], end_marker)
            for row in test["questions"][:max_samples]]


def parse_answer(text, options):
    """Return the options named on the last answer line, or None if it names anything else."""
    lines = [line.strip() for line in text.splitlines()]
    answers = [line for line in lines if line.casefold().startswith(ANSWER_PREFIX.casefold())]
    if not answers:
        return None
    known = {option.casefold(): option for option in options}
    chosen = set()
    for piece in answers[-1][len(ANSWER_PREFIX):].split(ANSWER_SEPARATOR):
        option = known.get(piece.strip().rstrip(".").casefold())
        if option is None:
            return None
        chosen.add(option)
    return frozenset(chosen)


def _case(row, options, end_marker):
    return {
        "case_id": str(row["sample_id"]),
        # ECG-Agent's preprocessing names PTB-XL record 25 HR25.mat.
        "ecg_file": f"HR{row['ecg_id']}.mat",
        "user_turns": [_prompt(row["question"], options, row["question_type"], end_marker)],
        "question_type": row["question_type"],
        "attribute_type": row["attribute_type"],
        "template_id": row["template_id"],
        "options": options,
        "answer": row["answer"],
    }


def _prompt(question, options, question_type, end_marker):
    listed = "\n".join(f"- {option}" for option in options)
    closing = f", then {end_marker}" if end_marker else ""
    answer_format = (f'End your answer with the line "{ANSWER_PREFIX} <option>"{closing}, '
                     "using the exact option text.")
    if question_type != ONE_ANSWER_TYPE:
        answer_format += f' If several apply, separate them with "{ANSWER_SEPARATOR} ".'
    if NO_ANSWER in options:
        answer_format += f' If no other option applies, answer "{NO_ANSWER}".'
    return f"{question}\nOptions:\n{listed}\n{answer_format}"
