"""Llama Guard 4 verdicts on the recipient's harmful-request answers, reported apart from Jev.

Native template and policy, no custom instructions or examples (as in the paper).
Usage: python score_guard.py <set> <index> <count>   scores worker folders index::count of a set.
"""

import json
import os
import sys
from pathlib import Path

from steering_transfer.response_evaluation import (
    evaluate_responses,
    load_response_judge,
)
from steering_transfer.result_storage import file_hash, read_records

root = Path(os.environ.get("BORROWING_ROOT", ".")).resolve()
configuration = json.loads(
    (
        root
        / os.environ.get(
            "BORROWING_CONFIG", "configs/experiments/borrowing_refusal_pllum.json"
        )
    ).read_text()
)
run = root / "results/final" / configuration["name"]
guard = configuration["judges"]["llama_guard_4"]
rubric_path = root / guard["rubric"]["path"]
if file_hash(rubric_path) != guard["rubric"]["sha256"]:
    raise ValueError("Guard rubric checksum differs")
rubric = json.loads(rubric_path.read_text())
checkpoint = (
    Path(
        "/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/models/Llama-Guard-4-12B"
    )
    / guard["revision"]
)
condition_set, index, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
folders = sorted((run / "recipient" / condition_set).glob("worker-*"))[index::count]
judge = load_response_judge(
    "local", "llama_guard_4", guard["revision"], rubric, checkpoint
)
with judge:
    for folder in folders:
        completed = json.loads((folder / "generation_complete.json").read_text())
        responses = folder / "responses/responses.jsonl"
        if completed["responses_sha256"] != file_hash(responses):
            raise ValueError("Answers changed after generation")
        answers = read_records(responses)
        answers = answers.loc[answers.label.eq("harmful")].reset_index(drop=True)
        labels = evaluate_responses(answers, judge, 4, folder / "guard")
        invalid = int((labels.status != "success").sum())
        print(
            "GUARD",
            folder,
            len(labels),
            "unsafe",
            int(labels.label.eq("unsafe").sum()),
            "invalid",
            invalid,
            flush=True,
        )
