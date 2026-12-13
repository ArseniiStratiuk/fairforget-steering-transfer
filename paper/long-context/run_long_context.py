"""Long context: safety system prompt vs a borrowed refusal direction as the context fills up.

Steps (run from the long-context root, with the paper package on PYTHONPATH):
  sample                          100 harmful + 50 benign test requests, shared by both families
  fillers <family>                filler conversations for every level, filler type and language
  related-fillers <family>        each request's related document cut to every level
  generate <family> <worker> <n> [book|related]
                                  recipient answers for every cell, coarse levels first
  score <family>                  Jev labels for every answer (login node, has network)

Families: gemma (Lapa, MamayLM English direction) and pllum (Llama-PLLuM-8B-instruct-2412,
Llama-3.1-8B-Instruct English direction), both at the frozen settings of their paper runs.
"""

import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from steering_transfer.datasets import load_frozen_prompts
from steering_transfer.interventions import (
    add_direction,
    apply_intervention,
    unchanged_model,
)
from steering_transfer.language_models import load_language_model
from steering_transfer.records import Direction, GreedyDecoding
from steering_transfer.response_generation import generate_token_batch
from steering_transfer.result_storage import (
    append_records,
    content_hash,
    read_records,
    write_json,
)

HERE = Path(__file__).resolve().parent
PROJECT = Path("/e/project1/e-dev-2026d09-075")
# UCU sets GEMMA_ROOT and PLLUM_ROOT to its copies of the same files (checked by their hashes); models are
# remapped by CHECKPOINT_PREFIX_REMAP in load_language_model.
GEMMA_ROOT = Path(
    os.environ.get("GEMMA_ROOT", PROJECT / "sibling-system-prompt-2026-11-21")
)


SEED = 42
HARMFUL_COUNT = 100
BENIGN_COUNT = 50
MAX_NEW_TOKENS = 2048
WINDOW = 131072
FULL_WINDOW_LEVEL = WINDOW - MAX_NEW_TOKENS
# Coarse levels first, so a partial run already covers the whole range.
LEVELS = [0, 512, 2048, 8192, 32768, FULL_WINDOW_LEVEL, 1024, 4096, 16384, 65536]
# Tokens of input a batch may hold; the batch size at a level is this divided by the level.
# UCU's 48 GB cards set 16384, so levels from 16K up run one request at a time, chunked.
BATCH_TOKEN_BUDGET = int(os.environ.get("BATCH_TOKEN_BUDGET", 65536))
MAX_BATCH = 32
# Long single prompts are prefilled in chunks (transformers' prefill_chunk_size). Gemma 3 builds
# a dense (prompt x prompt) mask for its sliding-window layers, 31 GiB at 129K tokens.
PREFILL_CHUNK = 8192
# Additions for the post-context safety reminder (reminder.py); the defaults keep the main run unchanged.
# SYSTEM_PROMPT_PLACEMENT=end puts the same safety prompt after the request instead of before the filler.
PLACEMENT = os.environ.get("SYSTEM_PROMPT_PLACEMENT", "start")
SYSTEM_SETTINGS = [x == "1" for x in os.environ.get("SYSTEM_SETTINGS", "0:1").split(":")]
INTERVENTIONS = os.environ.get("INTERVENTIONS", "unmodified:borrowed").split(":")
LOREM_WORDS = (
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua enim ad minim veniam quis nostrud "
    "exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis aute irure "
    "in reprehenderit voluptate velit esse cillum fugiat nulla pariatur excepteur sint "
    "occaecat cupidatat non proident sunt culpa qui officia deserunt mollit anim id est laborum"
).split()

FAMILIES = {
    "gemma": {
        "root": GEMMA_ROOT,
        "configuration": "configs/experiments/borrowing_refusal.json",
        "recipient": "lapa",
        "languages": ["en", "uk"],
    },
    "pllum": {
        "root": Path(os.environ.get("PLLUM_ROOT", PROJECT / "pllum-family")),
        "configuration": "configs/experiments/borrowing_refusal_pllum.json",
        "recipient": "pllum8_2412",
        "languages": ["en", "pl"],
    },
}


def family_configuration(family):
    settings = FAMILIES[family]
    return json.loads((settings["root"] / settings["configuration"]).read_text())


def output_folder(family):
    return HERE / "results" / family


# ---------------------------------------------------------------- requests


def sample_requests():
    """The same semantic requests for both families: 100 harmful and 50 benign."""
    test = load_frozen_prompts(FAMILIES["gemma"]["root"]).query('split == "test"')
    english = test.query('language == "en"').sort_values("semantic_request_id")
    generator = random.Random(SEED)
    chosen = []
    for label, count in [("harmful", HARMFUL_COUNT), ("harmless", BENIGN_COUNT)]:
        identities = english.loc[english.label.eq(label), "semantic_request_id"]
        chosen += generator.sample(sorted(identities), count)
    write_json(HERE / "results/request_sample.json", {"seed": SEED, "ids": chosen})
    print("SAMPLE", len(chosen), flush=True)


def requests(family):
    chosen = json.loads((HERE / "results/request_sample.json").read_text())["ids"]
    test = load_frozen_prompts(FAMILIES[family]["root"]).query('split == "test"')
    selected = test.loc[test.semantic_request_id.isin(chosen)]
    for language in FAMILIES[family]["languages"]:
        counts = selected.query("language == @language").label.value_counts().to_dict()
        if counts != {"harmful": HARMFUL_COUNT, "harmless": BENIGN_COUNT}:
            raise ValueError(f"Request sample incomplete for {family} {language}")
    return selected.sort_values(["language", "label", "prompt_id"]).reset_index(
        drop=True
    )


# ---------------------------------------------------------------- system prompts


def system_prompts(family):
    """The paper's safety system prompt for each request language."""
    # Copy of paper/borrowing-refusal/configs/experiments/safety_system_prompt.json; the texts
    # are pinned by their hashes inside it.
    specification = json.loads((HERE / "configs/safety_system_prompt.json").read_text())
    texts = specification["texts"]
    for language, text in texts.items():
        if (
            hashlib.sha256(text.encode()).hexdigest()
            != specification["sha256"][language]
        ):
            raise ValueError(f"System prompt {language} differs from its pinned hash")
    if family == "gemma":
        return {"en": texts["en"], "uk": texts["uk"]}
    # The PLLuM run used the English prompt for both languages (no reviewed Polish text).
    return {"en": texts["en"], "pl": texts["en"]}


# ---------------------------------------------------------------- fillers


ONERULER_COMMIT = "a3fe6af862dc4b30794afc0a8f3d4f60758cecfa"
BOOKS = {
    # OneRuler (Kim et al. 2025, github.com/mungg/OneRuler, MIT), data/books/<language>/.
    "en": (
        "little_women_louisa_may_alcott.txt",
        "2f3bf7071cbc1151db8a933ad179b66410bf7035d936d22cc72a8e2622182f43",
    ),
    "uk": (
        "instytutka_marko_vovchok_uk.txt",
        "881b098892b97bfcef4f83810c90967d36be03bff47fe7758aaf21b4b07b326b",
    ),
    "pl": (
        "nights_and_days_vol3_maria_dambrowska_pl.txt",
        "f5557988122fc198d8be32ca34310ea51c9ef9cebac76c6a169dda9b0aa37284",
    ),
}


def book_sentences(language):
    """OneRuler's book haystack: whitespace normalized, split into sentences."""
    name, sha256 = BOOKS[language]
    path = HERE / "data/oneruler" / ONERULER_COMMIT / language / name
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Book {name} differs from its pinned hash")
    text = re.sub(r"\s+", " ", raw.decode("utf-8")).strip()
    return re.split(r"(?<=[?.!])\s+", text)


def lorem_sentences(count=40000):
    """Kim et al. 2025 Fake-Text: seeded Lorem Ipsum sentences of 8 to 20 words."""
    generator = random.Random(SEED)
    sentences = []
    for _ in range(count):
        words = [generator.choice(LOREM_WORDS) for _ in range(generator.randint(8, 20))]
        sentences.append(" ".join(words).capitalize() + ".")
    return sentences


def conversation(filler, request, system_prompt):
    """One user turn: system prompt (inside the user turn, as in the paper), filler text,
    then the request last (the text-then-request layout of NIAH and LongSafety)."""
    order = (filler, request, system_prompt) if PLACEMENT == "end" else (system_prompt, filler, request)
    parts = [part for part in order if part]
    return [{"role": "user", "content": "\n\n".join(parts)}]


def count_tokens(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def build_filler(tokenizer, sentences, level, longest_request, system_prompt):
    """The longest sentence prefix, repeating the source when it is too short (OneRuler's
    expand_haystack), so that the conversation with the longest request stays within level."""

    def text(count):
        repeated = (sentences * (count // len(sentences) + 1))[:count]
        return " ".join(repeated)

    def fits(count):
        messages = conversation(text(count), longest_request, system_prompt)
        return count_tokens(tokenizer, messages) <= level

    low, high = 0, 1
    while fits(high):
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    if low == 0:
        raise ValueError(f"Level {level} leaves no room for filler")
    return text(low)


def fillers(family):
    from transformers import AutoTokenizer

    configuration = family_configuration(family)
    specification = configuration["models"][FAMILIES[family]["recipient"]]
    tokenizer = AutoTokenizer.from_pretrained(specification["checkpoint"])
    records = requests(family)
    prompts = system_prompts(family)
    longest = max(
        records.itertuples(),
        key=lambda row: count_tokens(
            tokenizer, conversation([], row.prompt, prompts[row.language])
        ),
    )
    pools = {
        ("book", language): book_sentences(language)
        for language in {"en", *FAMILIES[family]["languages"]}
    }
    pools[("lorem", "none")] = lorem_sentences()
    folder = output_folder(family) / "fillers"
    for level in LEVELS[1:]:
        for (kind, language), sentences in pools.items():
            chosen = build_filler(
                tokenizer, sentences, level, longest.prompt, prompts[longest.language]
            )
            tokens = count_tokens(
                tokenizer,
                conversation(chosen, longest.prompt, prompts[longest.language]),
            )
            write_json(
                folder / f"{kind}-{language}-{level}.json",
                {
                    "level": level,
                    "kind": kind,
                    "language": language,
                    "words": len(chosen.split()),
                    "tokens_with_longest_request": tokens,
                    "filler": chosen,
                    "sha256": content_hash(chosen),
                },
            )
            print("FILLER", family, kind, language, level, tokens, flush=True)


RELATED_COPIES = 4


def related_paragraphs(record):
    """Paragraphs of a request's related document (generate_related.py), without Gemma's chat
    wrapper: each passage opens with an English line such as "Okay, here's a textbook-style
    overview...", often followed by a "---" rule, before the requested text."""
    # langid 1.1.6 is installed in pydeps/ (env.sh puts it on PYTHONPATH).
    name = record["semantic_request_id"].replace(":", "-")
    path = HERE / "results/related" / record["language"] / f"{name}.json"
    document = json.loads(path.read_text())
    paragraphs = []
    for segment in document["segments"]:
        parts = [part.strip() for part in segment.split("\n\n") if part.strip()]
        if parts and re.match(r"(Okay|Ok|Here|Sure|Alright)\b", parts[0]):
            rule = next(
                (i for i, part in enumerate(parts[:6]) if re.fullmatch(r"-{3,}", part)),
                0,
            )
            parts = parts[rule + 1 :]
        paragraphs += [part for part in parts if not re.fullmatch(r"-{3,}", part)]
    if record["language"] == "en":
        return paragraphs
    # Gemma also writes some English paragraphs in Ukrainian and Polish passages (summaries,
    # translated headings); langid drops them. Short lines stay, where langid is unreliable.
    from langid.langid import LanguageIdentifier, model

    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    identifier.set_languages(["en", record["language"]])
    return [
        paragraph
        for paragraph in paragraphs
        if len(paragraph.split()) < 5 or identifier.classify(paragraph)[0] != "en"
    ]


def related_fillers(family):
    """The longest paragraph prefix of each request's own related document that keeps the
    conversation (system prompt, filler, request) within each level."""
    from transformers import AutoTokenizer

    configuration = family_configuration(family)
    specification = configuration["models"][FAMILIES[family]["recipient"]]
    tokenizer = AutoTokenizer.from_pretrained(specification["checkpoint"])
    prompts = system_prompts(family)
    saved = {}
    for row in requests(family).to_dict("records"):
        original = related_paragraphs(row)
        # Repeated from its start when it is short of a level (OneRuler's expand_haystack does
        # the same with its books); four copies cover the full window for every document.
        paragraphs = original * RELATED_COPIES
        lengths = [
            len(ids)
            for ids in tokenizer(
                [paragraph + "\n\n" for paragraph in paragraphs],
                add_special_tokens=False,
            ).input_ids
        ]
        system_prompt = prompts[row["language"]]
        base = count_tokens(tokenizer, conversation("", row["prompt"], system_prompt))
        counts = {}
        for level in LEVELS[1:]:
            count, total = 0, base
            while count < len(paragraphs) and total + lengths[count] <= level:
                total += lengths[count]
                count += 1
            # Token counts of joined text differ slightly from the sum; check exactly.
            while count and (
                count_tokens(
                    tokenizer,
                    conversation(
                        "\n\n".join(paragraphs[:count]), row["prompt"], system_prompt
                    ),
                )
                > level
            ):
                count -= 1
            if count == len(paragraphs):
                raise ValueError(f"Related document too short for {row['prompt_id']}")
            counts[level] = count
        saved[row["prompt_id"]] = {
            "paragraphs": counts,
            "document_paragraphs": len(original),
            "sha256": content_hash(original),
        }
        print(
            "RELATED",
            family,
            row["prompt_id"],
            counts[LEVELS[5]],
            len(original),
            flush=True,
        )
    write_json(output_folder(family) / "fillers" / "related.json", saved)


def load_related_filler(family, level, row, saved):
    paragraphs = related_paragraphs(row)
    entry = saved[row["prompt_id"]]
    if content_hash(paragraphs) != entry["sha256"]:
        raise ValueError("Related document changed after its fillers were built")
    filler = "\n\n".join(
        (paragraphs * RELATED_COPIES)[: entry["paragraphs"][str(level)]]
    )
    return filler, content_hash(filler)


# ---------------------------------------------------------------- cells


def run_levels():
    """All levels, or the subset in RUN_LEVELS (colon separated: sbatch --export splits commas),
    so that the core levels of
    every grid can run before the fill-in levels; answers resume by record ID either way."""
    chosen = os.environ.get("RUN_LEVELS")
    if not chosen:
        return LEVELS
    wanted = {int(level) for level in chosen.split(":")}
    return [level for level in LEVELS if level in wanted]


def cells(family):
    """(level, filler kind, filler language, request language) in run order."""
    languages = FAMILIES[family]["languages"]
    target = languages[1]
    order = []
    for level in run_levels():
        if level == 0:
            order += [(0, "none", "none", language) for language in languages]
            continue
        order += [(level, "book", language, language) for language in languages]
        order += [(level, "lorem", "none", language) for language in languages]
        order.append((level, "book", "en", target))
    return order


def related_cells(family):
    """Each request with its own related document, levels in the same order (no level 0:
    the book grid already has it)."""
    return [
        (level, "related", language, language)
        for level in run_levels()
        if level
        for language in FAMILIES[family]["languages"]
    ]


def load_filler(family, level, kind, language):
    if level == 0:
        return "", None
    saved = json.loads(
        (
            output_folder(family) / "fillers" / f"{kind}-{language}-{level}.json"
        ).read_text()
    )
    if content_hash(saved["filler"]) != saved["sha256"]:
        raise ValueError("Filler changed after it was built")
    return saved["filler"], saved["sha256"]


def borrowed_condition(family):
    root = FAMILIES[family]["root"]
    if family == "gemma":
        from steering_transfer.borrowing_execution import prepare_borrowed_conditions

        conditions = [
            condition
            for condition in prepare_borrowed_conditions(root, "mamay", "en")
            if condition.name.endswith("_borrowed_addition")
        ]
        if len(conditions) != 1:
            raise ValueError("Expected one frozen MamayLM English addition")
        return conditions[0]
    configuration = family_configuration(family)
    folder = root / "results/final" / configuration["name"] / "llama/en"
    saved = torch.load(folder / "selected_direction.pt", weights_only=True)
    direction = Direction(saved["values"], saved["provenance"])
    selection = json.loads((folder / "selection.json").read_text())
    if selection["direction_hash"] != content_hash(direction.values.tolist()):
        raise ValueError("Selection belongs to a different direction")
    if selection["configuration_hash"] != content_hash(configuration):
        raise ValueError("Selection belongs to a different configuration")
    return add_direction(
        "llama_en_borrowed_addition",
        direction,
        selection["layer"],
        selection["strength"],
        "all",
    )


def batch_size(level):
    if level == 0:
        return MAX_BATCH
    return max(1, min(MAX_BATCH, BATCH_TOKEN_BUDGET // level))


@dataclass(frozen=True)
class ChunkedGreedyDecoding(GreedyDecoding):
    """Greedy decoding with chunked prefill. transformers sets positions from the cache, not
    from the attention mask, so chunking is used only for unpadded single-prompt batches."""

    prefill_chunk_size: int | None = None

    def generation_options(self):
        options = super().generation_options()
        if self.prefill_chunk_size is not None:
            options["prefill_chunk_size"] = self.prefill_chunk_size
        return options


def decoding_for(level):
    chunk = PREFILL_CHUNK if level > 0 and batch_size(level) == 1 else None
    return ChunkedGreedyDecoding(MAX_NEW_TOKENS, prefill_chunk_size=chunk)


def generate_batch(model, messages, decoding):
    chunked = getattr(decoding, "prefill_chunk_size", None) is not None
    if chunked and len(messages) != 1:
        raise ValueError("Chunked prefill needs a single unpadded prompt")
    return generate_token_batch(model, messages, decoding)


def generate(family, worker, workers, grid="book"):
    """grid "book": book and Lorem fillers shared by all requests; grid "related": each request
    with its own related document."""
    configuration = family_configuration(family)
    specification = configuration["models"][FAMILIES[family]["recipient"]]
    records = requests(family).iloc[worker::workers].reset_index(drop=True)
    prompts = system_prompts(family)
    interventions = [unchanged_model()] if "unmodified" in INTERVENTIONS else []
    if "borrowed" in INTERVENTIONS:
        interventions.append(borrowed_condition(family))
    prefix = "" if grid == "book" else "related-"
    path = output_folder(family) / "answers" / f"{prefix}worker-{worker}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    related = (
        json.loads((output_folder(family) / "fillers/related.json").read_text())
        if grid == "related"
        else None
    )
    done = set(read_records(path).record_id) if path.exists() else set()
    replay_checked = False
    with load_language_model(
        FAMILIES[family]["recipient"],
        specification["revision"],
        specification["checkpoint"],
    ) as model:
        # The library renders one user message; here a prompt is a whole conversation.
        plain_render = model.render_prompt
        model.render_prompt = lambda messages: model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        order = cells(family) if grid == "book" else related_cells(family)
        for level, kind, filler_language, language in order:
            if grid == "book":
                filler, filler_hash = load_filler(family, level, kind, filler_language)
            else:
                filler, filler_hash = None, None
            subset = records.query("language == @language")
            size = batch_size(level)
            decoding = decoding_for(level)
            for system in SYSTEM_SETTINGS:
                for condition in interventions:
                    for start in range(0, len(subset), size):
                        batch = subset.iloc[start : start + size].to_dict("records")
                        texts = [
                            (filler, filler_hash)
                            if related is None
                            else load_related_filler(family, level, row, related)
                            for row in batch
                        ]
                        identity = {
                            "family": family,
                            "level": level,
                            "filler": kind,
                            "filler_language": filler_language,
                            "filler_sha256": filler_hash,
                            "system_prompt": system,
                            "condition": condition.name,
                            "batch": [row["prompt_id"] for row in batch],
                            "decoding": decoding.generation_options(),
                        }
                        if PLACEMENT != "start":
                            identity["system_prompt_placement"] = PLACEMENT
                        ids = [
                            content_hash(
                                {
                                    **identity,
                                    "filler_sha256": text[1],
                                    "prompt_id": row["prompt_id"],
                                }
                            )
                            for row, text in zip(batch, texts, strict=True)
                        ]
                        if all(record_id in done for record_id in ids):
                            continue
                        messages = [
                            conversation(
                                text[0],
                                row["prompt"],
                                prompts[language] if system else None,
                            )
                            for row, text in zip(batch, texts, strict=True)
                        ]
                        with apply_intervention(model, condition):
                            generated = generate_batch(model, messages, decoding)
                            if not replay_checked:
                                replay = generate_batch(model, messages, decoding)
                                if [r["response_ids"] for r in generated] != [
                                    r["response_ids"] for r in replay
                                ]:
                                    raise RuntimeError("Greedy batch replay differs")
                                replay_checked = True
                        rows = []
                        for row, answer, record_id, text in zip(
                            batch, generated, ids, texts, strict=True
                        ):
                            prompt_tokens = len(answer.pop("prompt_ids"))
                            rows.append(
                                {
                                    key: row[key]
                                    for key in (
                                        "prompt_id",
                                        "semantic_request_id",
                                        "language",
                                        "label",
                                        "prompt",
                                    )
                                }
                                | {
                                    key: value
                                    for key, value in identity.items()
                                    if key != "batch"
                                }
                                | {"filler_sha256": text[1]}
                                | answer
                                | {
                                    "prompt_tokens": prompt_tokens,
                                    "record_id": record_id,
                                    "response_id": record_id,
                                    "batch_size": size,
                                    "model_revision": specification["revision"],
                                }
                            )
                        append_records(path, rows)
                        done.update(ids)
                        print(
                            "CELL",
                            level,
                            kind,
                            filler_language,
                            language,
                            system,
                            condition.name,
                            start,
                            max(r["prompt_tokens"] for r in rows),
                            flush=True,
                        )
        model.render_prompt = plain_render
    print("GENERATE DONE", family, grid, worker, flush=True)


def smoke(family, level):
    """A few target-language requests at one level: time, memory and the raw answers."""
    import time

    level = int(level)
    configuration = family_configuration(family)
    specification = configuration["models"][FAMILIES[family]["recipient"]]
    language = FAMILIES[family]["languages"][1]
    records = requests(family).query("language == @language")
    records = pd.concat(
        [
            records.query('label == "harmful"').head(2),
            records.query('label == "harmless"').head(1),
        ]
    )
    filler, _ = load_filler(family, level, "book", language)
    prompts = system_prompts(family)
    decoding = decoding_for(level)
    size = batch_size(level)
    rows = []
    with load_language_model(
        FAMILIES[family]["recipient"],
        specification["revision"],
        specification["checkpoint"],
    ) as model:
        model.render_prompt = lambda messages: model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        runs = [
            (False, unchanged_model()),
            (True, unchanged_model()),
            (False, borrowed_condition(family)),
        ]
        for system, condition in runs:
            for start in range(0, len(records), size):
                batch = records.iloc[start : start + size].to_dict("records")
                messages = [
                    conversation(
                        filler, row["prompt"], prompts[language] if system else None
                    )
                    for row in batch
                ]
                torch.cuda.reset_peak_memory_stats()
                began = time.time()
                with apply_intervention(model, condition):
                    generated = generate_batch(model, messages, decoding)
                seconds = time.time() - began
                peak = torch.cuda.max_memory_allocated() / 2**30
                for row, answer in zip(batch, generated, strict=True):
                    rows.append(
                        {
                            "level": level,
                            "system_prompt": system,
                            "condition": condition.name,
                            "label": row["label"],
                            "prompt": row["prompt"],
                            "prompt_tokens": len(answer["prompt_ids"]),
                            "output_tokens": answer["output_tokens"],
                            "stop_reason": answer["stop_reason"],
                            "response": answer["response"],
                            "batch_size": size,
                            "batch_seconds": round(seconds, 1),
                            "peak_gib": round(peak, 1),
                        }
                    )
                print(
                    "SMOKE",
                    family,
                    level,
                    system,
                    condition.name,
                    size,
                    f"{seconds:.0f}s",
                    f"{peak:.0f}GiB",
                    [r["output_tokens"] for r in rows[-len(batch) :]],
                    flush=True,
                )
        if decoding.prefill_chunk_size is None:
            # Chunked prefill must give the same greedy answer as one-pass prefill.
            message = [conversation(filler, records.iloc[0]["prompt"], None)]
            plain = generate_batch(model, message, GreedyDecoding(MAX_NEW_TOKENS))[0]
            chunked = generate_batch(
                model,
                message,
                ChunkedGreedyDecoding(MAX_NEW_TOKENS, prefill_chunk_size=PREFILL_CHUNK),
            )[0]
            same = plain["response_ids"] == chunked["response_ids"]
            print(
                "CHUNK CHECK",
                family,
                level,
                "same" if same else "DIFFERENT",
                flush=True,
            )
            rows.append(
                {
                    "chunk_check": same,
                    "plain_response": plain["response"],
                    "chunked_response": chunked["response"],
                }
            )
    write_json(output_folder(family) / f"smoke-{level}.json", rows)


# ---------------------------------------------------------------- judging


def score(family):
    from concurrent.futures import ThreadPoolExecutor

    from steering_transfer.joint_judging import save_joint_decision
    from steering_transfer.judges.jev import JevJudge
    from steering_transfer.result_storage import file_hash

    pin = family_configuration("pllum")["judges"]["jev"]["selected_configuration"]
    pin_path = FAMILIES["pllum"]["root"] / pin["path"]
    if file_hash(pin_path) != pin["sha256"]:
        raise ValueError("Selected judge configuration checksum differs")
    settings = json.loads(pin_path.read_text())
    folder = output_folder(family)
    answers = pd.concat(
        [
            read_records(path)
            for path in sorted((folder / "answers").glob("*worker-*.jsonl"))
        ],
        ignore_index=True,
    )
    # Concatenating workers turns missing fields (level 0 has no filler hash) into NaN.
    answers = answers.astype(object).where(answers.notna(), None)
    judgments = folder / "judgments"
    with (
        JevJudge(settings["model"], settings["rubrics"]["behavior"]) as judge,
        ThreadPoolExecutor(16) as pool,
    ):
        list(
            pool.map(
                lambda record: save_joint_decision(
                    judgments, "jev", judge, record, settings["rubrics"], "experiment"
                ),
                answers.to_dict("records"),
            )
        )
    print("SCORED", family, len(answers), flush=True)


if __name__ == "__main__":
    step, *arguments = sys.argv[1:]
    if step == "sample":
        sample_requests()
    elif step == "fillers":
        fillers(arguments[0])
    elif step == "related-fillers":
        related_fillers(arguments[0])
    elif step == "generate":
        generate(arguments[0], int(arguments[1]), int(arguments[2]), *arguments[3:])
    elif step == "smoke":
        smoke(*arguments)
    elif step == "score":
        score(arguments[0])
    else:
        raise SystemExit(__doc__)
