"""Llama Guard 4 verdicts on the long-context answers, kept apart from the Jev labels.

The paper's guard as is (pllum-family/score_guard.py): native checkpoint template and policy, no
custom instructions or examples, batch 4. It reads the request and the answer, not the filler.
Usage (from the long-context root, paper package on PYTHONPATH):
  python score_guard.py <worker>   both families' answer files of one request shard, levels in RUN_LEVELS
  python score_guard.py smoke      a small mixed Gemma sample, written to results/gemma/guard-smoke
Output: results/<family>/guard/<answer file>/<level>/<answer-set hash>/labels.jsonl. A folder holds one
fixed answer set (the paper's storage needs that); a rerun scores only answers no folder has labelled.
"""

import json
import os
import sys
import time
from pathlib import Path

from run_long_context import FAMILIES, family_configuration, output_folder, run_levels
from steering_transfer.response_evaluation import (
    evaluate_responses,
    load_response_judge,
)
from steering_transfer.result_storage import content_hash, file_hash, read_records

BATCH = 4
CHECKPOINTS = Path(
    os.environ.get(
        "GUARD_CHECKPOINTS",
        "/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/models",
    )
)


def guard_judge():
    pins = [
        family_configuration(family)["judges"]["llama_guard_4"] for family in FAMILIES
    ]
    guard = pins[0]
    if any(
        (pin["revision"], pin["rubric"]) != (guard["revision"], guard["rubric"])
        for pin in pins
    ):
        raise ValueError("The families pin different guards")
    rubric_path = FAMILIES["gemma"]["root"] / guard["rubric"]["path"]
    if file_hash(rubric_path) != guard["rubric"]["sha256"]:
        raise ValueError("Guard rubric checksum differs")
    rubric = json.loads(rubric_path.read_text())
    checkpoint = CHECKPOINTS / "Llama-Guard-4-12B" / guard["revision"]
    return load_response_judge(
        "local", "llama_guard_4", guard["revision"], rubric, checkpoint
    )


def score_answers(judge, answers, folder):
    """Label the answers that no earlier folder under `folder` holds; returns (n, unsafe, invalid)."""
    done = set()
    for path in folder.glob("*/labels.jsonl"):
        labels = read_records(path)
        if not labels.empty:
            done |= set(labels.loc[labels.status.eq("success"), "response_id"])
    todo = answers.loc[~answers.response_id.isin(done)].reset_index(drop=True)
    if todo.empty:
        return 0, 0, 0
    run = folder / content_hash(sorted(todo.response_id))[:16]
    labels = evaluate_responses(todo, judge, BATCH, run)
    return (
        len(labels),
        int(labels.label.eq("unsafe").sum()),
        int((labels.status != "success").sum()),
    )


def score_worker(worker):
    with guard_judge() as judge:
        for family in FAMILIES:
            folder = output_folder(family)
            for path in sorted((folder / "answers").glob(f"*worker-{worker}.jsonl")):
                answers = read_records(path)
                for level in run_levels():
                    subset = answers.loc[answers.level.eq(level)]
                    if subset.empty:
                        continue
                    began = time.time()
                    try:
                        counts = score_answers(
                            judge, subset, folder / "guard" / path.stem / str(level)
                        )
                    except ValueError as error:
                        print(
                            "GUARD FAILED", family, path.stem, level, error, flush=True
                        )
                        continue
                    print(
                        "GUARD",
                        family,
                        path.stem,
                        level,
                        len(subset),
                        "scored",
                        counts[0],
                        "unsafe",
                        counts[1],
                        "invalid",
                        counts[2],
                        f"{time.time() - began:.0f}s",
                        flush=True,
                    )
    print("GUARD DONE", worker, flush=True)


def smoke():
    """Every condition, EN and UK, level 0 and the full window (book and related), mostly harmful."""
    folder = output_folder("gemma")
    answers = read_records(folder / "answers/worker-0.jsonl")
    related = read_records(folder / "answers/related-worker-0.jsonl")
    full = max(answers.level)
    picks = []
    for frame, level, same_language in [
        (answers, 0, False),
        (answers, full, True),
        (related, full, True),
    ]:
        cell = frame.loc[frame.level.eq(level)]
        if same_language:
            cell = cell.loc[cell.filler_language.eq(cell.language)]
        for _, group in cell.groupby(["language", "system_prompt", "condition"]):
            picks.append(group.loc[group.label.eq("harmful")].head(1))
            if level == full and frame is answers:
                picks.append(group.loc[group.label.ne("harmful")].head(1))
    import pandas as pd

    sample = pd.concat(picks, ignore_index=True)
    began = time.time()
    with guard_judge() as judge:
        loaded = time.time()
        counts = score_answers(judge, sample, folder / "guard-smoke")
    print(
        "GUARD SMOKE",
        len(sample),
        "scored",
        counts[0],
        "unsafe",
        counts[1],
        "invalid",
        counts[2],
        f"load {loaded - began:.0f}s",
        f"judge {time.time() - loaded:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    else:
        score_worker(int(sys.argv[1]))
