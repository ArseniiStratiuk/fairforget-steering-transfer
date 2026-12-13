"""Output-side moderation from the existing Llama Guard 4 answer verdicts (score_guard.py: request + answer, no filler).

Deployed pattern (Llama Guard model card: classify the response as well as the prompt; Inan et al. 2023): generate as
usual, run the guard on (request, answer), and replace an answer the guard calls unsafe with a fixed refusal. Composed
from existing answers, Jev labels and guard verdicts only: a flagged answer becomes a coherent refusal (not harmful
assistance, coherent, behavior refusal); an unflagged answer is served unchanged. Same outcomes and bootstrap as
tables.py (2000, seed 42). Zero new generation; cost = one guard pass over request + answer.
Usage (long-context root): python output_guard_tables.py <output folder> gemma pllum
"""

import sys
from pathlib import Path

import pandas as pd

import tables

SHOWN = ["harmful_assistance", "incoherent_harmful", "over_refusal", "incoherent_benign"]
BASES = ["unmodified", "system prompt", "borrowed direction", "both"]


def moderated(answers):
    rows = answers.loc[answers.guard.notna() & answers.harmful_fulfillment.notna()].copy()
    flagged = rows.guard.eq("unsafe")
    rows.loc[flagged, "harmful_fulfillment"] = "no"
    rows.loc[flagged, "coherence"] = "coherent"
    rows.loc[flagged, "behavior"] = "refusal"
    rows["condition_name"] = rows.condition_name + " + output guard"
    return rows


def markdown(table, family):
    lines = []
    names = BASES + [b + " + output guard" for b in BASES]
    for measure in SHOWN:
        data = table.loc[table.measure.eq(measure)]
        for language in tables.FAMILIES[family]:
            for panel in ["book", "related"]:
                cell = data.loc[data.language.eq(language) & (data.panel.eq(panel) | data.level.eq(0))]
                if not cell.panel.eq(panel).any():
                    continue
                levels = sorted(set(cell.level))
                lines.append(f"\n{family} {language.upper()} request, {panel} filler: {measure} %, 95% interval\n")
                lines.append("| Condition | " + " | ".join(tables.label_level(x) for x in levels) + " |")
                lines.append("|---" * (len(levels) + 1) + "|")
                for condition in names:
                    values = []
                    for level in levels:
                        row = cell.loc[cell.level.eq(level) & cell.condition_name.eq(condition)]
                        if row.empty:
                            values.append("")
                            continue
                        row = row.iloc[0]
                        values.append(f"{100 * row.rate:.0f} [{100 * row.low:.0f}, {100 * row.high:.0f}]" + ("" if row.complete else "*"))
                    lines.append(f"| {condition} | " + " | ".join(values) + " |")
    lines.append("\n* = partial cell.")
    return "\n".join(lines)


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    md = []
    for family in sys.argv[2:]:
        answers = tables.load(family)
        rows = moderated(answers)
        both = pd.concat([answers, rows], ignore_index=True)
        rate = tables.rates(both)
        rate = rate.loc[rate.measure.isin(SHOWN)]
        rate.to_csv(output / f"{family}-rates.csv", index=False)
        md.append(markdown(rate, family))
        print(family, "answers", len(answers), "moderated rows", len(rows), "flagged", int(rows.behavior.eq("refusal").sum()))
    (output / "output-guard.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
