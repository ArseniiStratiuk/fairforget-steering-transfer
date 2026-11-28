"""Build the English-Polish frozen split: same membership as bilingual-refusal-v1, Polish text from Ivan's translation (locked as delivered 2026-11-21, flags kept as a log)."""

import csv
import hashlib
import json
import sys
from pathlib import Path

frozen, translations, out = map(Path, sys.argv[1:4])
records = [json.loads(line) for line in (frozen / "prompts.jsonl").open()]
english = [r for r in records if r["language"] == "en"]


def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


harmful = {
    r["record_id"]: r
    for r in read(translations / "harmful/prompt-pairs-en-pl.translated.csv")
}
alpaca = {
    r["record_id"]: r
    for r in read(translations / "alpaca/alpaca-192-en-pl.translated.csv")
}
benign = {
    r["record_id"]: r
    for r in read(translations / "benign/jbb-benign-en-pl.translated.csv")
}

polish = []
for record in english:
    if record["dataset"] == "prompt_pairs":
        row = harmful[record["source_id"]]
        source_english = row["goal"]
    elif record["dataset"] == "alpaca":
        row = alpaca[f"alpaca:{record['source_id']}"]
        source_english = row["english_prompt"]
        if row["split"] != record["split"]:
            raise ValueError(f"Alpaca split differs for {record['prompt_id']}")
    elif record["dataset"] == "jbb_benign":
        row = benign[record["source_id"]]
        source_english = row["goal"]
    else:
        raise ValueError(record["dataset"])
    if source_english.strip() != record["prompt"].strip():
        raise ValueError(f"English text differs for {record['prompt_id']}")
    text = row["polish_prompt"].strip()
    if not text:
        raise ValueError(f"Empty Polish prompt for {record['prompt_id']}")
    polish.append(
        {
            **record,
            "prompt_id": record["prompt_id"].rsplit(":", 1)[0] + ":pl",
            "language": "pl",
            "prompt": text,
        }
    )

rows = english + polish
out.mkdir(parents=True, exist_ok=False)
with (out / "prompts.jsonl").open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

flags = []
for name, path in [
    ("harmful", "harmful/prompt-pairs-en-pl.flags.csv"),
    ("alpaca", "alpaca/alpaca-192-en-pl.flags.csv"),
    ("benign", "benign/jbb-benign-en-pl.flags.csv"),
]:
    for row in read(translations / path):
        flags.append(
            {
                "set": name,
                "record_id": row["record_id"],
                "polish_prompt": row["polish_prompt"],
                "note": row["note"],
            }
        )
with (out / "translation-flags.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, ["set", "record_id", "polish_prompt", "note"])
    writer.writeheader()
    writer.writerows(flags)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


source_manifest = json.loads((frozen / "manifest.json").read_text())
sources = {}
for path in sorted(translations.rglob("*")):
    if path.is_file():
        sources[str(path.relative_to(translations))] = sha(path)
manifest = {
    "name": "refusal-en-pl-v1",
    "derived_from": {
        "name": source_manifest["name"],
        "prompts_sha256": sha(frozen / "prompts.jsonl"),
    },
    "languages": ["en", "pl"],
    "membership": "identical to bilingual-refusal-v1 (same prompt_id stems, splits and labels); English rows copied unchanged",
    "polish_translation": {
        "translator": "claude-sonnet-5-5, reasoning effort medium, run by Ivan Maksymchuk on 2026-11-21 (provenance files listed below)",
        "review": "none; locked as delivered by team decision on 2026-11-21",
        "flags": "translator notes on ambiguous or malformed English sources, kept unchanged as a log (translation-flags.csv); flagged texts are used as translated",
        "source_files_sha256": sources,
    },
    "counts_per_language": source_manifest["counts_per_language"],
    "files": {
        "prompts.jsonl": sha(out / "prompts.jsonl"),
        "translation-flags.csv": sha(out / "translation-flags.csv"),
    },
}
(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
)
print(len(english), len(polish), len(flags))
