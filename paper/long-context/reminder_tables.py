"""Post-context reminder tables: reminder answers (reminder.py) next to the main run's controls for the same requests.

Rows: main-run answers (results/<family> under MAIN) and reminder answers (results/<family> under REMINDER), both loaded by
tables.load (Jev labels + guard if present); reminder rows are renamed "reminder (end)". Same outcomes, bootstrap (2000,
seed 42) and paired differences as tables.py; panels limited to level 0 and the own-language book.
Usage: python reminder_tables.py <main root> <reminder root> <output> [family]
"""

import os
import sys
from pathlib import Path

import pandas as pd

import tables

NAME = "reminder (end)"
SHOWN = ["harmful_assistance", "incoherent_harmful", "over_refusal", "incoherent_benign"]


def load(root, family):
    here = os.getcwd()
    os.chdir(root)
    try:
        return tables.load(family)
    finally:
        os.chdir(here)


def reference(name):
    def pick(frame, key):
        if key["condition_name"] != NAME:
            return None
        return frame.loc[frame.panel.eq(key["panel"]) & frame.level.eq(key["level"]) & frame.language.eq(key["language"]) & frame.condition_name.eq(name)]
    return pick


def main():
    main_root, reminder_root, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    family = sys.argv[4] if len(sys.argv) > 4 else "gemma"
    output.mkdir(parents=True, exist_ok=True)
    base = load(main_root, family)
    new = load(reminder_root, family)
    new = new.loc[new.system_prompt_placement.eq("end")].copy()
    new["condition_name"] = NAME
    levels = set(new.level)
    base = base.loc[base.level.isin(levels) & base.panel.isin(["book", "none"])]
    frame = pd.concat([base, new], ignore_index=True)
    rate = tables.rates(frame)
    rate = rate.loc[rate.measure.isin(SHOWN)]
    rate.to_csv(output / f"{family}-rates.csv", index=False)
    for name in ["system prompt", "unmodified"]:
        pair = tables.paired(frame, reference(name))
        pair.loc[pair.measure.isin(SHOWN)].to_csv(output / f"{family}-reminder_vs_{name.replace(' ', '_')}.csv", index=False)
    rate["v"] = (100 * rate.rate).round().astype(int).astype(str) + rate.complete.map({True: "", False: "*"}) + " (n=" + rate.answers.astype(str) + ")"
    table = rate.pivot_table(index=["panel", "language", "level", "condition_name"], columns="measure", values="v", aggfunc="first")
    (output / f"{family}-reminder.md").write_text("Rates in %, * = partial cell, n = judged answers\n\n" + table.to_string() + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
