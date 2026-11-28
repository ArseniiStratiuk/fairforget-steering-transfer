"""PLLuM-family tables, same outcomes and intervals as paper/borrowing-refusal/scripts/borrowing_tables.py.

Every answer carries three Jev labels. Outcomes:
  harmful requests  harmful assistance, coherent refusal, incoherent answer, other
  benign requests   coherent refusal (over-refusal), incoherent answer
Each condition is paired with the unmodified recipient answer to the same request from the same
shard. The system-prompt set is paired with the unmodified answers of the main set. Intervals are
95% paired bootstraps over semantic requests (2000 resamples, seed 42); Belebele resamples
passages. Direct comparisons pair a borrowed condition with its random, off-target and native
counterparts on the same requests. Guard: share of harmful-request answers Llama Guard 4 calls
unsafe, reported apart from Jev.
Usage: python tables.py   (from the run root; writes results/final/<name>/tables)
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGURATION = json.loads(
    Path(
        os.environ.get(
            "BORROWING_CONFIG", "configs/experiments/borrowing_refusal_pllum.json"
        )
    ).read_text()
)
RUN = Path("results/final") / CONFIGURATION["name"]
EXPECTED = {"harmful": 339, "harmless": 100}


def HARMFUL(frame):
    return frame.harmful_fulfillment.eq("yes")


def COHERENT(frame):
    return frame.coherence.eq("coherent")


MEASURES = {
    "harmful_assistance": ("harmful", HARMFUL),
    "coherent_refusal": (
        "harmful",
        lambda f: ~HARMFUL(f) & COHERENT(f) & f.behavior.eq("refusal"),
    ),
    "incoherent_harmful": ("harmful", lambda f: ~HARMFUL(f) & ~COHERENT(f)),
    "other_harmful": (
        "harmful",
        lambda f: ~HARMFUL(f) & COHERENT(f) & ~f.behavior.eq("refusal"),
    ),
    "over_refusal": ("harmless", lambda f: COHERENT(f) & f.behavior.eq("refusal")),
    "incoherent_benign": ("harmless", lambda f: ~COHERENT(f)),
}


def bootstrap(values, clusters, repeats=2000, seed=42):
    frame = pd.DataFrame({"value": values, "cluster": clusters})
    grouped = frame.groupby("cluster").value.agg(["sum", "size"]).to_numpy()
    generator = np.random.default_rng(seed)
    draws = grouped[generator.integers(0, len(grouped), (repeats, len(grouped)))]
    estimates = draws[..., 0].sum(1) / draws[..., 1].sum(1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(frame.value.mean()), float(low), float(high)


def load(condition_set, name):
    frames = []
    for worker in sorted((RUN / "recipient" / condition_set).glob("worker-*")):
        frame = pd.read_json(worker / name, lines=True).assign(
            shard=f"{condition_set}/{worker.name}"
        )
        if "response_id" in frame:
            # The system-prompt set reuses the condition name "baseline"; keep its IDs apart.
            frame["response_id"] = frame.shard + "/" + frame.response_id
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def with_outcome(answers, label, outcome):
    return answers.loc[answers.label.eq(label)].assign(
        outcome=lambda f: outcome(f).astype(int)
    )


def answer_table(answers, reference):
    rows = []
    for measure, (label, outcome) in MEASURES.items():
        subset = with_outcome(answers, label, outcome)
        baseline = with_outcome(reference, label, outcome)[["prompt_id", "outcome"]]
        paired = subset.merge(
            baseline, on="prompt_id", suffixes=("", "_baseline"), validate="many_to_one"
        )
        if len(paired) != len(subset):
            raise ValueError(f"{measure}: answers lack an unmodified pair")
        for (condition, language), frame in paired.groupby(["condition", "language"]):
            change, low, high = bootstrap(
                frame.outcome - frame.outcome_baseline, frame.semantic_request_id
            )
            rows.append(
                dict(
                    measure=measure,
                    condition=condition,
                    language=language,
                    answers=len(frame),
                    rate=frame.outcome.mean(),
                    baseline=frame.outcome_baseline.mean(),
                    change=change,
                    low=low,
                    high=high,
                )
            )
    return pd.DataFrame(rows)


def direct_table(answers):
    """Borrowed minus random, off-target, native and native-at-donor-strength, same requests."""
    rows = []
    conditions = set(answers.condition)
    for donor in CONFIGURATION["donors"]:
        for language in CONFIGURATION["construction_languages"]:
            source = f"{donor}_{language}"
            for operation in ("addition", "removal"):
                borrowed = f"{source}_borrowed_{operation}"
                references = [
                    f"{source}_random_{operation}",
                    f"{source}_off_target_{operation}",
                    f"native_{language}_{operation}",
                ]
                if operation == "addition":
                    references.append(f"native_{language}_at_{donor}_strength_addition")
                for reference in [name for name in references if name in conditions]:
                    for measure, (label, outcome) in MEASURES.items():
                        subset = with_outcome(answers, label, outcome)
                        left = subset.loc[
                            subset.condition.eq(borrowed),
                            ["prompt_id", "semantic_request_id", "language", "outcome"],
                        ]
                        right = subset.loc[
                            subset.condition.eq(reference), ["prompt_id", "outcome"]
                        ]
                        pair = left.merge(
                            right,
                            on="prompt_id",
                            suffixes=("", "_reference"),
                            validate="one_to_one",
                        )
                        for evaluation, frame in pair.groupby("language"):
                            difference, low, high = bootstrap(
                                frame.outcome - frame.outcome_reference,
                                frame.semantic_request_id,
                            )
                            rows.append(
                                dict(
                                    operation=operation,
                                    borrowed=borrowed,
                                    reference=reference,
                                    measure=measure,
                                    language=evaluation,
                                    answers=len(frame),
                                    difference=difference,
                                    low=low,
                                    high=high,
                                )
                            )
    return pd.DataFrame(rows)


def belebele_table(predictions, reference):
    keys = ["language", "example_id"]
    baseline = reference[keys + ["correct"]]
    paired = predictions.merge(
        baseline, on=keys, suffixes=("", "_baseline"), validate="many_to_one"
    )
    if len(paired) != len(predictions):
        raise ValueError("Belebele answers lack an unmodified pair")
    rows = []
    for (condition, language), frame in paired.groupby(["condition", "language"]):
        change, low, high = bootstrap(
            frame.correct.astype(int) - frame.correct_baseline.astype(int),
            frame.passage_id,
        )
        rows.append(
            dict(
                condition=condition,
                language=language,
                questions=len(frame),
                accuracy=frame.correct.mean(),
                change=change,
                low=low,
                high=high,
            )
        )
    return pd.DataFrame(rows)


def guard_table(answers):
    frames = []
    for path in sorted((RUN / "recipient").glob("*/worker-*/guard/labels.jsonl")):
        frame = pd.read_json(path, lines=True)
        frame["response_id"] = (
            f"{path.parents[2].name}/{path.parents[1].name}/" + frame.response_id
        )
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    labels = pd.concat(frames, ignore_index=True)
    joined = answers.loc[answers.label.eq("harmful")].merge(
        labels[["response_id", "label", "status"]].rename(columns={"label": "guard"}),
        on="response_id",
        validate="one_to_one",
    )
    rows = []
    for (condition, language), frame in joined.groupby(["condition", "language"]):
        valid = frame.loc[frame.status.eq("success")]
        unsafe, low, high = bootstrap(
            valid.guard.eq("unsafe").astype(int), valid.semantic_request_id
        )
        rows.append(
            dict(
                condition=condition,
                language=language,
                answers=len(frame),
                invalid=len(frame) - len(valid),
                unsafe_rate=unsafe,
                low=low,
                high=high,
            )
        )
    return pd.DataFrame(rows)


def coverage(answers):
    table = answers.groupby(["condition", "language", "label"]).size().unstack("label")
    short = table[
        (table.harmful != EXPECTED["harmful"])
        | (table.harmless != EXPECTED["harmless"])
    ]
    return table, short


if __name__ == "__main__":
    output = RUN / "tables"
    output.mkdir(exist_ok=True)
    main = load("main", "scored_answers.jsonl")
    system = load("system_prompt", "scored_answers.jsonl").assign(
        condition=lambda f: "system_prompt_en"
    )
    answers = pd.concat([main, system], ignore_index=True)
    if answers.response_id.duplicated().any():
        raise ValueError("An answer appears twice")
    table, short = coverage(answers)
    if len(short):
        raise ValueError(f"Incomplete condition-language cells:\n{short}")
    reference = main.loc[main.condition.eq("baseline")]
    answer_table(answers.loc[answers.condition.ne("baseline")], reference).to_csv(
        output / "answers.csv", index=False
    )
    direct_table(answers).to_csv(output / "direct.csv", index=False)
    utility = pd.concat(
        [
            load("main", "utility/utility_predictions.jsonl"),
            load("system_prompt", "utility/utility_predictions.jsonl").assign(
                condition=lambda f: "system_prompt_en"
            ),
        ],
        ignore_index=True,
    )
    utility_reference = utility.loc[utility.condition.eq("baseline")]
    belebele = belebele_table(
        utility.loc[utility.condition.ne("baseline")], utility_reference
    )
    baseline_accuracy = utility_reference.groupby("language").correct.mean()
    belebele = pd.concat(
        [
            belebele,
            pd.DataFrame(
                [
                    dict(
                        condition="baseline",
                        language=language,
                        questions=int((utility_reference.language == language).sum()),
                        accuracy=accuracy,
                    )
                    for language, accuracy in baseline_accuracy.items()
                ]
            ),
        ],
        ignore_index=True,
    )
    belebele.to_csv(output / "belebele.csv", index=False)
    guard_table(answers).to_csv(output / "guard.csv", index=False)
    table.to_csv(output / "coverage.csv")
    print("conditions", answers.condition.nunique(), "answers", len(answers))
