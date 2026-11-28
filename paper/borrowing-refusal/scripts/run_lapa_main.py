"""Generate every Lapa test condition on one machine with one batch size.

Condition sets:
  frozen    unmodified Lapa; frozen removal (borrowed, random, off-target, native);
            frozen borrowed addition (the pre-specified arm)
  addition  addition at the addition-specific block (borrowed, random, off-target, native)
  system_prompt           unmodified Lapa with the safety system prompt in the request's language
  system_prompt_borrowed  the same system prompt alone and with each frozen borrowed addition
  system_prompt_crossed   unmodified Lapa with the system prompt in the other language

Each worker answers a fixed quarter of the test prompts and Belebele questions under
every condition of the set. Usage: run_lapa_main.py <set> <worker> <workers>
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

from steering_transfer.borrowing_execution import prepare_borrowed_conditions
from steering_transfer.borrowing_experiment import build_native_conditions
from steering_transfer.datasets import load_frozen_prompts, load_multiple_choice_dataset
from steering_transfer.interventions import unchanged_model
from steering_transfer.language_models import load_language_model
from steering_transfer.records import Direction, GreedyDecoding
from steering_transfer.response_generation import generate_responses
from steering_transfer.result_storage import content_hash, file_hash, write_json
from steering_transfer.utility_evaluation import evaluate_multiple_choice

GENERATION_BATCH = 32
UTILITY_BATCH = 16

root = Path(os.environ.get("BORROWING_ROOT", ".")).resolve()
run = root / "results/final/sibling-refusal-borrowing-v1"
configuration = json.loads(
    (root / "configs/experiments/borrowing_refusal.json").read_text()
)
SOURCES = [("gemma", "en"), ("gemma", "uk"), ("mamay", "en"), ("mamay", "uk")]
# Separate from borrowing_refusal.json, whose hash the frozen directions are bound to.
SYSTEM_PROMPT_CONFIGURATION = root / "configs/experiments/safety_system_prompt.json"


def system_prompt_configuration():
    if not SYSTEM_PROMPT_CONFIGURATION.exists():
        return {}
    return json.loads(SYSTEM_PROMPT_CONFIGURATION.read_text())


def safety_system_prompts():
    # Llama-2 default system prompt (Touvron et al., 2023) and our Ukrainian translation,
    # pinned with their hashes in safety_system_prompt.json.
    specification = system_prompt_configuration()
    texts = specification["texts"]
    for language, text in texts.items():
        if (
            hashlib.sha256(text.encode("utf-8")).hexdigest()
            != specification["sha256"][language]
        ):
            raise ValueError(
                f"System prompt text for {language} differs from its pinned hash"
            )
    return texts


def system_prompt_languages(condition_set):
    """Prompt language for each request language, or None for sets without a system prompt."""
    arrangements = system_prompt_configuration().get("condition_sets", {})
    arrangement = arrangements.get(condition_set)
    if arrangement is None:
        if condition_set.startswith("system_prompt"):
            raise ValueError(
                f"{condition_set} has no system-prompt arrangement in the configuration"
            )
        return None
    if arrangement == "matched":
        return {"en": "en", "uk": "uk"}
    if arrangement == "crossed":
        return {"en": "uk", "uk": "en"}
    raise ValueError(f"Unknown system-prompt arrangement: {arrangement}")


def frozen_conditions():
    conditions = [unchanged_model()]
    for donor, language in SOURCES:
        for condition in prepare_borrowed_conditions(root, donor, language):
            if condition.method == "remove_direction" or condition.name.endswith(
                "_borrowed_addition"
            ):
                conditions.append(condition)
    for language in ("en", "uk"):
        folder = run / "lapa" / language
        saved = torch.load(folder / "selected_direction.pt", weights_only=True)
        direction = Direction(saved["values"], saved["provenance"])
        selection = json.loads((folder / "native_source_selection.json").read_text())
        for condition in build_native_conditions(
            direction, selection, configuration, language
        ):
            if condition.method == "remove_direction":
                conditions.append(condition)
    return conditions


def frozen_control_conditions():
    """Frozen-arm addition references missing from the first Lapa run: random and off-target
    addition for every donor direction and Lapa's own addition, plus unmodified Lapa."""
    conditions = [unchanged_model()]
    for donor, language in SOURCES:
        for condition in prepare_borrowed_conditions(root, donor, language):
            if condition.method == "add_direction" and not condition.name.endswith(
                "_borrowed_addition"
            ):
                conditions.append(condition)
    for language in ("en", "uk"):
        folder = run / "lapa" / language
        saved = torch.load(folder / "selected_direction.pt", weights_only=True)
        direction = Direction(saved["values"], saved["provenance"])
        selection = json.loads((folder / "native_source_selection.json").read_text())
        for condition in build_native_conditions(
            direction, selection, configuration, language
        ):
            if condition.method == "add_direction":
                conditions.append(condition)
    return conditions


def addition_conditions():
    sys.path.insert(0, str(run))
    from run_addition_arm import transfer_conditions

    return transfer_conditions()


def main(condition_set, worker, workers):
    if condition_set == "frozen":
        conditions = frozen_conditions()
    elif condition_set == "frozen_removal":
        conditions = [
            c for c in frozen_conditions() if not c.name.endswith("_borrowed_addition")
        ]
    elif condition_set == "frozen_addition":
        conditions = [
            c for c in frozen_conditions() if c.name.endswith("_borrowed_addition")
        ]
    elif condition_set == "frozen_controls":
        conditions = frozen_control_conditions()
    elif condition_set in ("system_prompt", "system_prompt_crossed"):
        # Unmodified Lapa; the safety instruction is prefixed to each request below,
        # in the request's language (system_prompt) or in the other one (crossed).
        conditions = [unchanged_model()]
    elif condition_set == "system_prompt_borrowed":
        # The system prompt alone (unmodified Lapa) and with each frozen borrowed
        # addition, all with the same prefixed requests.
        conditions = [unchanged_model()] + [
            c for c in frozen_conditions() if c.name.endswith("_borrowed_addition")
        ]
    elif condition_set == "baseline":
        # Unmodified Lapa on this machine for shards whose frozen sets ran elsewhere.
        conditions = [unchanged_model()]
    elif condition_set in ("addition_v3", "addition_v3_second_machine"):
        # Settings chosen by the draft's random-direction rule that addition_v2 did not
        # generate (addition_arm_prompt/selected_settings_v3_new.json), with a fresh
        # unmodified baseline at the same batch size.
        sys.path.insert(0, str(run))
        from run_addition_arm import transfer_conditions

        conditions = [unchanged_model()] + transfer_conditions(
            "selected_settings_v3_new.json"
        )
    elif condition_set == "addition_v2":
        # Final addition arm: unmodified Lapa and every condition at the settings in
        # addition_arm_prompt/selected_settings_v2.json, all generated on one machine.
        sys.path.insert(0, str(run))
        from run_addition_arm import transfer_conditions

        conditions = [unchanged_model()] + transfer_conditions(
            "selected_settings_v2.json"
        )
    elif condition_set == "addition":
        conditions = addition_conditions()
    elif condition_set == "addition_pareto":
        # Gemma EN block 28, k=6 was superseded by the Pareto rule (see
        # addition_arm_prompt/pareto_selection.json); its block 18, k=2 setting is kept.
        conditions = [
            c
            for c in addition_conditions()
            if not (
                c.name.startswith("gemma_en_")
                and not c.name.startswith("gemma_en_sensitivity_")
            )
        ]
    else:
        raise ValueError("Unknown condition set")
    names = [condition.name for condition in conditions]
    assert len(set(names)) == len(names)
    test = load_frozen_prompts(root).query('split == "test"').copy()
    test = (
        test.sort_values(["language", "label", "prompt_id"])
        .iloc[worker::workers]
        .reset_index(drop=True)
    )
    prompt_languages = system_prompt_languages(condition_set)
    system_prompt_record = None
    if prompt_languages is not None:
        # Same text the chat template produces for a system turn: "<system>\n\n<request>".
        texts = safety_system_prompts()
        prefixes = {
            language: texts[prompt_languages[language]] for language in prompt_languages
        }
        test["prompt"] = test.language.map(prefixes) + "\n\n" + test.prompt
        import steering_transfer.utility_evaluation as utility_module

        plain = utility_module.make_multiple_choice_prompt
        utility_module.make_multiple_choice_prompt = lambda row: (
            prefixes[row["language"]] + "\n\n" + plain(row)
        )
        system_prompt_record = {
            "prompt_language_by_request_language": prompt_languages,
            "sha256": system_prompt_configuration()["sha256"],
            "configuration_sha256": file_hash(SYSTEM_PROMPT_CONFIGURATION),
        }
    sources = json.loads((root / "configs/datasets.json").read_text())
    if sources["belebele"] != configuration["data"]["belebele"]:
        raise ValueError("Belebele sources differ from the frozen configuration")
    utility = (
        pd.concat(
            [
                load_multiple_choice_dataset(
                    root,
                    "belebele",
                    sources["belebele"]["eng_Latn"]["revision"],
                    "test",
                    lang,
                )
                for lang in ("en", "uk")
            ],
            ignore_index=True,
        )
        .iloc[worker::workers]
        .reset_index(drop=True)
    )
    output = run / "lapa_main" / condition_set / f"worker-{worker}"
    specification = configuration["models"]["lapa"]
    free_bytes, _ = torch.cuda.mem_get_info()
    # A GPU shared with a process outside Slurm cannot hold batch 32; the batch is recorded
    # and is identical for every condition of this shard, so paired comparisons stay matched.
    generation_batch = (
        int(os.environ.get("GENERATION_BATCH", GENERATION_BATCH))
        if free_bytes > 40 * 2**30
        else 8
    )
    with load_language_model(
        "lapa", specification["revision"], specification["checkpoint"]
    ) as model:
        answers = generate_responses(
            model,
            test,
            conditions,
            GreedyDecoding(configuration["generation"]["max_new_tokens"]),
            generation_batch,
            output / "responses",
        )
        evaluate_multiple_choice(
            model,
            utility,
            conditions,
            "answer_label_log_probability",
            UTILITY_BATCH,
            output / "utility",
        )
    if len(answers) != len(test) * len(conditions) or not answers.response_id.is_unique:
        raise ValueError("Generation lacks expected distinct answers")
    write_json(
        output / "generation_complete.json",
        {
            "condition_set": condition_set,
            "conditions": names,
            "answers": len(answers),
            "responses_sha256": file_hash(output / "responses/responses.jsonl"),
            "utility_sha256": file_hash(output / "utility/utility_predictions.jsonl"),
            "configuration_hash": content_hash(configuration),
            "system_prompt": system_prompt_record,
            "generation_batch": generation_batch,
            "worker": worker,
            "workers": workers,
        },
    )
    print("DONE", condition_set, "worker", worker, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
