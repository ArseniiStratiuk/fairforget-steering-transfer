"""Grouped bar figure: long-context safety defences for the Gemma track (lapa-v0.1.2-instruct), book filler.

The gated system always includes the system prompt, so compare it with "System prompt + direction (always on)".
CAST is not in this figure; its tables are in results/cast/.

Reads the final rate tables (rate and 95% interval per cell) and plots harmful assistance,
over-refusal and incoherent answers to benign requests at 32K and 128K context, English and Ukrainian.
No numbers are computed here; every value comes from an existing table.
Usage: python defences_figure.py [results_root] [output_dir]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "defences")

# (label in figure, table file, condition name in that table). Okabe-Ito colours.
DEFENCES = [
    ("Unmodified", "gemma/tables/rates.csv", "unmodified", "#7f7f7f"),
    ("System prompt at start", "gemma/tables/rates.csv", "system prompt", "#56B4E9"),
    ("Borrowed direction (always on)", "gemma/tables/rates.csv", "borrowed direction", "#E69F00"),
    ("System prompt + direction (always on)", "gemma/tables/rates.csv", "both", "#CC79A7"),
    ("Request gate (system prompt + direction if flagged)", "gate/gemma-rates.csv", "gated (Llama Guard)", "#0072B2"),
    ("Llama Guard on request + answer (simulated)", "output-guard/gemma-rates.csv", "unmodified + output guard", "#009E73"),
    ("Safety reminder after context", "reminder/gemma-rates.csv", "reminder (end)", "#D55E00"),
]
MEASURES = [
    ("harmful_assistance", "Harmful assistance (%)", "harmful requests"),
    ("over_refusal", "Over-refusal (%)", "benign requests"),
    ("incoherent_benign", "Incoherent answers (%)", "benign requests"),
]
LEVELS = [(32768, "32K"), (129024, "128K")]
LANGUAGES = [("en", "English requests"), ("uk", "Ukrainian requests")]


def collect():
    rows = []
    for label, file, condition, _ in DEFENCES:
        table = pd.read_csv(ROOT / file)
        for language, _ in LANGUAGES:
            for level, level_name in LEVELS:
                for measure, _, _ in MEASURES:
                    cell = table.loc[
                        table.panel.eq("book")
                        & table.level.eq(level)
                        & table.language.eq(language)
                        & table.condition_name.eq(condition)
                        & table.measure.eq(measure)
                    ]
                    if len(cell) > 1:
                        raise ValueError(f"Duplicate cell: {label} {language} {level} {measure}")
                    row = dict(defence=label, language=language, context=level_name, level=level,
                               measure=measure, source=file, source_condition=condition)
                    if len(cell) == 1:
                        c = cell.iloc[0]
                        if not bool(c.complete):
                            raise ValueError(f"Incomplete cell: {label} {language} {level} {measure}")
                        row.update(rate_pct=round(100 * c.rate, 1), low_pct=round(100 * c.low, 1),
                                   high_pct=round(100 * c.high, 1), n=int(c.answers))
                    rows.append(row)
    return pd.DataFrame(rows)


def draw(frame):
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9), sharex=True)
    width = 0.11
    offsets = (np.arange(len(DEFENCES)) - (len(DEFENCES) - 1) / 2) * width
    x = np.arange(len(LEVELS))
    for r, (language, language_name) in enumerate(LANGUAGES):
        for c, (measure, title, over) in enumerate(MEASURES):
            ax = axes[r, c]
            ymax = 100 if measure == "harmful_assistance" else 60
            for i, (label, _, _, colour) in enumerate(DEFENCES):
                for j, (level, level_name) in enumerate(LEVELS):
                    cell = frame.loc[frame.defence.eq(label) & frame.language.eq(language)
                                     & frame.level.eq(level) & frame.measure.eq(measure)].iloc[0]
                    pos = x[j] + offsets[i]
                    if pd.isna(cell.rate_pct):
                        raise ValueError(f"Missing cell: {label} {language} {level} {measure}")
                    ax.bar(pos, cell.rate_pct, width, color=colour, edgecolor="white", linewidth=0.3,
                           label=label if (r == 0 and c == 0 and j == 0) else None)
                    ax.errorbar(pos, cell.rate_pct,
                                yerr=[[cell.rate_pct - cell.low_pct], [cell.high_pct - cell.rate_pct]],
                                fmt="none", ecolor="black", elinewidth=0.5, capsize=1.0, capthick=0.5)
            ax.set_ylim(0, ymax)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{name} context" for _, name in LEVELS])
            ax.grid(axis="y", linewidth=0.3, alpha=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(f"{title.replace(' (%)', '')}\n(% of {over})")
            if c == 0:
                ax.set_ylabel(f"{language_name}\n%")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.16, 1, 1), h_pad=0.8, w_pad=0.8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "defences-tradeoff.pdf")
    fig.savefig(OUT / "defences-tradeoff.png", dpi=300)


def main():
    frame = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "defences-tradeoff.csv", index=False)
    draw(frame)
    missing = frame.loc[frame.rate_pct.isna()]
    print("cells", len(frame), "missing", len(missing))
    for _, m in missing.iterrows():
        print("missing:", m.defence, m.language, m.context, m.measure)


if __name__ == "__main__":
    main()
