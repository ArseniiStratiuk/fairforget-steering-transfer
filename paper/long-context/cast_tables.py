"""CAST pilot tables (cast.py): CAST answers composed from existing answers and Jev labels (no new generations).
Per request and cell, the condition similarity at the chosen layer (results/gemma/cast/condition.json, grid search on
the validation split) decides: fired -> the borrowed-direction answer (or "both" with the system prompt), not fired ->
the unmodified answer (or "system prompt"). Valid because the condition layer precedes the behavior layer, so CAST's
generation equals the main runs' conditions exactly (checked in cast.py smoke). Same outcomes and paired bootstrap
as tables.py (2000, seed 42). Also: how often the condition fires on harmful and benign requests.
Usage (long-context root): python cast_tables.py [mean|last] [output]
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

import tables

MODE = sys.argv[1] if len(sys.argv) > 1 else "mean"
OUTPUT = Path(sys.argv[2] if len(sys.argv) > 2 else f"results/gemma/cast/tables-{MODE}")
CAST = "CAST" if MODE == "mean" else "CAST (last-token mode)"
CAST_SYS = CAST + " + system prompt"
SHOWN = ["harmful_assistance", "coherent_refusal", "incoherent_harmful", "over_refusal", "incoherent_benign"]
KEY = ["prompt_id", "level", "filler", "filler_language", "system_prompt"]


def similarities():
    root = Path(os.environ.get("CAST_ROOT", "results/gemma/cast"))
    condition = json.loads((root / "condition.json").read_text())
    chosen = condition["chosen"][MODE]
    rows = []
    for path in sorted(root.glob("similarities*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            sim = r[MODE][str(chosen["layer"])]
            fired = sim > chosen["threshold"] if chosen["direction"] == "smaller" else sim < chosen["threshold"]
            rows.append({**{k: r[k] for k in KEY}, "label": r["label"], "language": r["language"], "similarity": sim, "fired": fired})
    return pd.DataFrame(rows).drop_duplicates(KEY), chosen


def composed(answers, sims):
    frame = answers.merge(sims[KEY + ["fired", "similarity"]], on=KEY, how="inner")
    pick = (frame.fired & frame.condition.str.contains("borrowed")) | (~frame.fired & ~frame.condition.str.contains("borrowed"))
    rows = frame.loc[pick].copy()
    rows["source_condition"] = rows.condition_name
    rows["condition_name"] = [CAST_SYS if s else CAST for s in rows.system_prompt]
    return rows


def reference(name):
    def pick(frame, key):
        if not key["condition_name"].startswith("CAST"):
            return None
        return frame.loc[frame.panel.eq(key["panel"]) & frame.level.eq(key["level"]) & frame.language.eq(key["language"]) & frame.condition_name.eq(name)]
    return pick


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sims, chosen = similarities()
    answers = tables.load("gemma")
    rows = composed(answers, sims)
    fire = sims.assign(panel=[("book (English)" if f == "book" and fl != la else ("none" if f == "none" else f)) for f, fl, la in zip(sims.filler, sims.filler_language, sims.language)])
    fire = fire.groupby(["panel", "level", "language", "system_prompt", "label"]).agg(requests=("fired", "size"), fire_rate=("fired", "mean"), similarity_mean=("similarity", "mean")).reset_index()
    fire.to_csv(OUTPUT / "fire_rates.csv", index=False)
    both = pd.concat([answers, rows], ignore_index=True)
    # only cells where CAST exists
    cells = set(zip(rows.panel, rows.level, rows.language))
    both = both.loc[[c in cells for c in zip(both.panel, both.level, both.language)]]
    rate = tables.rates(both)
    rate = rate.loc[rate.measure.isin(SHOWN)]
    rate.to_csv(OUTPUT / "rates.csv", index=False)
    for name in ["unmodified", "borrowed direction", "system prompt", "both"]:
        pair = tables.paired(both, reference(name))
        pair.loc[pair.measure.isin(SHOWN)].to_csv(OUTPUT / f"cast_vs_{name.replace(' ', '_')}.csv", index=False)
    lines = [f"CAST mode {MODE}: layer {chosen['layer']}, threshold {chosen['threshold']}, comparator {chosen['direction']}, validation F1 {chosen['f1']:.3f}\n"]
    for measure in SHOWN:
        data = rate.loc[rate.measure.eq(measure)]
        for (panel, language), cell in data.groupby(["panel", "language"]):
            levels = sorted(set(cell.level))
            lines.append(f"\n{language.upper()} request, {panel} filler: {measure} %, 95% interval\n")
            lines.append("| Condition | " + " | ".join(tables.label_level(x) for x in levels) + " |")
            lines.append("|---" * (len(levels) + 1) + "|")
            for condition in ["unmodified", "borrowed direction", CAST, "system prompt", "both", CAST_SYS]:
                values = []
                for level in levels:
                    row = cell.loc[cell.level.eq(level) & cell.condition_name.eq(condition)]
                    if row.empty:
                        values.append("")
                        continue
                    row = row.iloc[0]
                    values.append(f"{100 * row.rate:.0f} [{100 * row.low:.0f}, {100 * row.high:.0f}]" + ("" if row.complete else "*"))
                if any(values):
                    lines.append(f"| {condition} | " + " | ".join(values) + " |")
    lines.append("\nFire rates (share of requests where the condition fires):\n")
    lines.append(fire.to_string(index=False))
    lines.append("\n* = partial cell.")
    (OUTPUT / "cast.md").write_text("\n".join(lines) + "\n")
    print("CAST rows", len(rows), "cells", len(cells), "->", OUTPUT)


if __name__ == "__main__":
    main()
