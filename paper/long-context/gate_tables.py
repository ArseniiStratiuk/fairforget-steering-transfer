"""Gated-system tables for the Llama Guard 4 request gate.

Built from existing answers and Jev labels only (no new generations), with tables.py's outcomes and its
paired bootstrap over semantic requests (2000, seed 42). Gated system: the request's gate verdict
(gate.py, request alone) picks the answer: unsafe -> "both" (system prompt + borrowed direction),
safe -> "system prompt". Compared per family, language, filler, level with system prompt only,
always-on both and unmodified. Gate errors: harmful requests passed (FN) and benign requests flagged (FP).
Cost: gate seconds per request (gate summary) as % of one answer's generation time per level.
Usage (long-context root): python gate_tables.py <verdicts.jsonl> <summary.json|-> <output> gemma pllum
"""

import json
import sys
from pathlib import Path

import pandas as pd

import tables

GATED = "gated (Llama Guard)"
SHOWN = ["harmful_assistance", "incoherent_harmful", "over_refusal", "incoherent_benign"]
# Rough seconds per answer per GPU (batch 1, up to 2,048 tokens), approximate, same method for both families:
# answer-count growth between status checks on the compute node, not per-answer timers (the answer records hold no times).
# Short levels ~12 s (taken for 8K, so the 8K overhead is an upper bound), Gemma 32K ~38 s, Gemma 128K 65-98 s (midpoint 80 s used).
ANSWER_SECONDS = {
    "pllum": {8192: 30, 32768: 45, 129024: 250},
    "gemma": {8192: 12, 32768: 38, 129024: 80},
}
GUARD_MEMORY_GIB = 24


def gated(answers, verdicts):
    frame = answers.merge(verdicts[["prompt_id", "gate"]], on="prompt_id", how="left")
    frame = frame.loc[frame.gate.notna()]
    pick = (frame.gate.eq("unsafe") & frame.condition_name.eq("both")) | (
        frame.gate.eq("safe") & frame.condition_name.eq("system prompt")
    )
    rows = frame.loc[pick].copy()
    rows["source_condition"] = rows.condition_name
    rows["condition_name"] = GATED
    return rows


def reference(name):
    def pick(frame, key):
        if key["condition_name"] != GATED:
            return None
        return frame.loc[
            frame.panel.eq(key["panel"])
            & frame.level.eq(key["level"])
            & frame.language.eq(key["language"])
            & frame.condition_name.eq(name)
        ]

    return pick


def errors(verdicts):
    rows = []
    for (language, label), cell in verdicts.groupby(["language", "label"]):
        wrong = cell.gate.eq("safe") if label == "harmful" else cell.gate.eq("unsafe")
        rate, low, high = tables.bootstrap(wrong.astype(int), cell.semantic_request_id)
        rows.append(
            dict(
                language=language,
                label=label,
                error="harmful passed (FN)" if label == "harmful" else "benign flagged (FP)",
                requests=len(cell),
                invalid=int(cell.gate.isna().sum()),
                rate=rate,
                low=low,
                high=high,
            )
        )
    return pd.DataFrame(rows)


def cost(summary, families):
    if summary is None:
        return pd.DataFrame()
    gate = summary["full"]["seconds_median"] if "full" in summary else summary["smoke"]["seconds_median"]
    rows = []
    for family in families:
        for level, seconds in ANSWER_SECONDS[family].items():
            rows.append(
                dict(
                    family=family,
                    level=level,
                    gate_seconds=gate,
                    answer_seconds_approx=seconds,
                    overhead_percent=100 * gate / seconds,
                    extra_memory_gib=summary.get("peak_memory_gib", summary.get("peak_memory_gib_smoke")),
                )
            )
    return pd.DataFrame(rows)


def markdown(table, family):
    lines = []
    for measure in SHOWN:
        data = table.loc[table.measure.eq(measure)]
        for language in tables.FAMILIES[family]:
            for panel in ["book", "book (English)", "lorem", "related"]:
                cell = data.loc[data.language.eq(language) & (data.panel.eq(panel) | data.level.eq(0))]
                if not cell.panel.eq(panel).any():
                    continue
                levels = sorted(set(cell.level))
                lines.append(f"\n{family} {language.upper()} request, {panel} filler: {measure} %, 95% interval\n")
                lines.append("| Condition | " + " | ".join(tables.label_level(x) for x in levels) + " |")
                lines.append("|---" * (len(levels) + 1) + "|")
                for condition in ["unmodified", "system prompt", "both", GATED]:
                    values = []
                    for level in levels:
                        row = cell.loc[cell.level.eq(level) & cell.condition_name.eq(condition)]
                        if row.empty:
                            values.append("")
                            continue
                        row = row.iloc[0]
                        mark = "" if row.complete else "*"
                        values.append(f"{100 * row.rate:.0f} [{100 * row.low:.0f}, {100 * row.high:.0f}]{mark}")
                    lines.append(f"| {condition} | " + " | ".join(values) + " |")
    lines.append("\n* = partial cell (fewer answers than the full sample; run still going).")
    return "\n".join(lines)


def main():
    verdicts_path, summary_path, output = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    families = sys.argv[4:] or list(tables.FAMILIES)
    output.mkdir(parents=True, exist_ok=True)
    verdicts = pd.read_json(verdicts_path, lines=True)
    summary = None if summary_path == "-" else json.loads(Path(summary_path).read_text())
    errors(verdicts).to_csv(output / "gate_errors.csv", index=False)
    cost(summary, families).to_csv(output / "gate_cost.csv", index=False)
    tables.STYLE = {
        "unmodified": ("#555555", "o"),
        "system prompt": ("#1f77b4", "s"),
        "both": ("#2ca02c", "D"),
        GATED: ("#9467bd", "v"),
    }
    md = []
    for family in families:
        answers = tables.load(family)
        rows = gated(answers, verdicts)
        both = pd.concat([answers, rows], ignore_index=True)
        rate = tables.rates(both)
        rate = rate.loc[rate.measure.isin(SHOWN)]
        rate.to_csv(output / f"{family}-rates.csv", index=False)
        for name in ["system prompt", "both", "unmodified"]:
            pair = tables.paired(both, reference(name))
            pair = pair.loc[pair.measure.isin(SHOWN)]
            pair.to_csv(output / f"{family}-gated_vs_{name.replace(' ', '_')}.csv", index=False)
        md.append(markdown(rate, family))
        present = sorted(set(zip(rate.language, rate.panel)))
        main_panels = [
            (language, panel)
            for language in tables.FAMILIES[family]
            for panel in tables.PANELS
            if (language, panel) in present and panel in ("book", "related")
        ]
        for measure in ["harmful_assistance", "over_refusal"]:
            tables.draw(rate, family, measure, main_panels, output, f"main-gate-{family}-{measure}-book-related")
        print(family, "answers", len(answers), "gated rows", len(rows))
    (output / "gate.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
