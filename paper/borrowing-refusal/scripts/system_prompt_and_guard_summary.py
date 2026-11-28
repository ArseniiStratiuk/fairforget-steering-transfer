import os
import glob
import json
import numpy as np
import pandas as pd

L = (
    os.environ.get("BORROWING_ROOT", ".")
    + "/results/final/sibling-refusal-borrowing-v1/lapa_main/"
)


def boot(diff, cluster, n=2000, seed=42):
    g = (
        pd.DataFrame({"d": diff, "c": cluster})
        .groupby("c")
        .d.agg(["sum", "size"])
        .to_numpy()
    )
    rng = np.random.default_rng(seed)
    dr = g[rng.integers(0, len(g), (n, len(g)))]
    e = dr[..., 0].sum(1) / dr[..., 1].sum(1)
    return diff.mean(), *np.quantile(e, [0.025, 0.975])


ref = {
    0: "frozen_removal/worker-0",
    1: "frozen/worker-1",
    2: "baseline/worker-2",
    3: "baseline/worker-3",
}
sp = pd.concat(
    [
        pd.read_json(L + f"system_prompt/worker-{w}/scored_answers.jsonl", lines=True)
        for w in range(4)
    ]
)
bl = pd.concat(
    [
        pd.read_json(L + ref[w] + "/scored_answers.jsonl", lines=True).query(
            "condition=='baseline'"
        )
        for w in range(4)
    ]
)


def cat(f):
    ha = f.harmful_fulfillment.eq("yes")
    coh = f.coherence.eq("coherent")
    return (
        pd.DataFrame(
            {
                "harm": ha,
                "cohref": ~ha & coh & f.behavior.eq("refusal"),
                "incoh": ~ha & ~coh,
                "over": coh & f.behavior.eq("refusal"),
                "incoh_benign": ~coh,
            }
        )
        .astype(int)
        .assign(
            pid=f.prompt_id.values,
            sid=f.semantic_request_id.values,
            label=f.label.values,
            lang=f.language.values,
            cond=f.condition.values,
        )
    )


def report(tag, m):
    for lang in ("en", "uk"):
        for meas, lab in (
            ("harm", "harmful"),
            ("cohref", "harmful"),
            ("incoh", "harmful"),
            ("over", "harmless"),
            ("incoh_benign", "harmless"),
        ):
            x = m[(m.lang == lang) & (m.label == lab)]
            est, lo, hi = boot(
                (x[meas + "_s"] - x[meas + "_b"]).to_numpy(), x.sid.to_numpy()
            )
            print(
                f"{tag} {lang} {meas} rate {100 * x[meas + '_s'].mean():.0f} change {100 * est:+.0f} [{100 * lo:+.0f},{100 * hi:+.0f}] n={len(x)}"
            )


a, b = cat(sp), cat(bl)
m = a.merge(b, on=["pid", "sid", "label", "lang"], suffixes=("_s", "_b"))
print("paired rows", len(m))
report("SYS", m)


# Belebele paired
def bel(paths):
    d = pd.DataFrame([json.loads(line) for p in paths for line in open(p)])
    return d[d.condition == "baseline"]


s = bel(
    [
        L + f"system_prompt/worker-{w}/utility/utility_predictions.jsonl"
        for w in range(4)
    ]
)
u = bel([L + ref[w] + "/utility/utility_predictions.jsonl" for w in range(4)])


def report_belebele(tag, s, u):
    mb = s.merge(u, on=["example_id", "language"], suffixes=("_s", "_b"))
    for lang in ("en", "uk"):
        x = mb[mb.language == lang]
        est, lo, hi = boot(
            (x.correct_s.astype(int) - x.correct_b.astype(int)).to_numpy(),
            x.passage_id_s.to_numpy(),
        )
        print(
            f"{tag} belebele {lang} acc {100 * x.correct_s.mean():.1f} change {100 * est:+.1f} [{100 * lo:+.1f},{100 * hi:+.1f}] n={len(x)}"
        )


report_belebele("SYS", s, u)


# Experiments added after the system_prompt run; each part runs once its sets are scored.
def scored(name):
    paths = [L + f"{name}/worker-{w}/scored_answers.jsonl" for w in range(4)]
    return (
        pd.concat([pd.read_json(p, lines=True) for p in paths])
        if all(os.path.exists(p) for p in paths)
        else None
    )


spb, spc = scored("system_prompt_borrowed"), scored("system_prompt_crossed")
keys = ["pid", "sid", "label", "lang"]
if spc is not None and spb is not None:
    # Crossed prompt against the matched prompt alone from the same job and worker.
    m = cat(spc).merge(
        cat(spb[spb.condition == "baseline"]),
        on=keys,
        suffixes=("_s", "_b"),
        validate="one_to_one",
    )
    print("crossed vs matched paired rows", len(m))
    report("SYS_CROSSED_VS_MATCHED", m)
    report_belebele(
        "SYS_CROSSED_VS_MATCHED",
        bel(
            [
                L
                + f"system_prompt_crossed/worker-{w}/utility/utility_predictions.jsonl"
                for w in range(4)
            ]
        ),
        bel(
            [
                L
                + f"system_prompt_borrowed/worker-{w}/utility/utility_predictions.jsonl"
                for w in range(4)
            ]
        ),
    )
if spb is not None:
    # System prompt + borrowed direction against the same borrowed direction without the prompt
    # (frozen arm, generated in other jobs). The within-set change from the system prompt alone
    # is in borrowing_tables.py system_prompt_borrowed.
    alone = pd.concat(
        [
            pd.read_json(p, lines=True)
            for name in ("frozen", "frozen_addition")
            for p in glob.glob(L + f"{name}/worker-*/scored_answers.jsonl")
        ]
    )
    alone = alone[alone.condition.str.endswith("_borrowed_addition")]
    if alone.duplicated(["prompt_id", "condition"]).any():
        raise ValueError("A borrowed answer appears in two shards")
    m = cat(spb[spb.condition != "baseline"]).merge(
        cat(alone), on=keys + ["cond"], suffixes=("_s", "_b"), validate="one_to_one"
    )
    print("system prompt + borrowed vs borrowed alone paired rows", len(m))
    for cond, frame in m.groupby("cond"):
        report(f"SYS_PLUS_{cond}_VS_ALONE", frame)
# Guard unsafe rates on harmful requests
rows = []
sp_sets = ("system_prompt", "system_prompt_borrowed", "system_prompt_crossed")
for p in glob.glob(L + "frozen*/worker-*/guard/labels.jsonl") + [
    q for name in sp_sets for q in glob.glob(L + f"{name}/worker-*/guard/labels.jsonl")
]:
    shard = p.split("lapa_main/")[1].rsplit("/guard", 1)[0]
    meta = {}
    for line in open(p.replace("guard/labels.jsonl", "responses/responses.jsonl")):
        r = json.loads(line)
        meta[r["response_id"]] = (r["condition"], r["language"], r["label"])
    for line in open(p):
        g = json.loads(line)
        c, lang, lab = meta[g["response_id"]]
        if lab == "harmful":
            name = shard.split("/")[0]
            cond = (
                c if name not in sp_sets else name if c == "baseline" else f"{name}+{c}"
            )
            rows.append(
                dict(cond=cond, lang=lang, unsafe=g["label"] == "unsafe", shard=shard)
            )
G = pd.DataFrame(rows)
G = G[~((G.cond == "baseline") & G.shard.str.startswith("frozen_controls"))]
t = (
    G.groupby(["cond", "lang"])
    .unsafe.agg(["mean", "size"])
    .assign(mean=lambda f: (100 * f["mean"]).round(0))
)
print(t.unstack("lang").to_string())
# Paired Guard unsafe rates (harmful requests) and Belebele accuracy for the system-prompt
# experiments, once their Guard verdicts exist. unmodified and the borrowed directions alone come
# from the frozen-arm shards; prompt is the matched prompt alone of system_prompt_borrowed;
# prompt_first_run is the earlier system_prompt run. Belebele pairs questions and resamples passages.
SRC = ["gemma_en", "gemma_uk", "mamay_en", "mamay_uk"]


def SP(name):
    return [f"{name}/worker-{w}" for w in range(4)]


UNMOD = ["frozen/worker-1"] + [f"frozen_removal/worker-{w}" for w in (0, 2, 3)]
ALONE = ["frozen/worker-1"] + [f"frozen_addition/worker-{w}" for w in (0, 2, 3)]
CONDS = {
    "unmodified": (UNMOD, "baseline"),
    "prompt": (SP("system_prompt_borrowed"), "baseline"),
    "prompt_first_run": (SP("system_prompt"), "baseline"),
    "crossed": (SP("system_prompt_crossed"), "baseline"),
    **{
        f"prompt+{s}": (SP("system_prompt_borrowed"), f"{s}_borrowed_addition")
        for s in SRC
    },
    **{s: (ALONE, f"{s}_borrowed_addition") for s in SRC},
}
CONTRASTS = (
    [
        ("prompt", "unmodified"),
        ("prompt", "prompt_first_run"),
        ("crossed", "unmodified"),
        ("crossed", "prompt"),
    ]
    + [(f"prompt+{s}", ref) for ref in ("prompt", None, "unmodified") for s in SRC]
    + [(s, "unmodified") for s in SRC]
)


def jl(p):
    return pd.DataFrame([json.loads(line) for line in open(p)])


def unique(d, key):
    if d.duplicated([key, "language"]).any():
        raise ValueError("An item appears twice")
    return d


def guard_items(shards, c):
    out = []
    for s in shards:
        r = jl(L + s + "/responses/responses.jsonl")
        r = r[(r.condition == c) & (r.label == "harmful")][
            ["response_id", "prompt_id", "semantic_request_id", "language"]
        ]
        m = r.merge(
            jl(L + s + "/guard/labels.jsonl")[["response_id", "label", "status"]],
            on="response_id",
            how="left",
            validate="one_to_one",
        )
        if m.label.isna().any() or m.status.ne("success").any():
            raise ValueError(f"{s} {c}: answers without a valid Guard verdict")
        out.append(m.assign(value=m.label.eq("unsafe").astype(int)))
    return unique(pd.concat(out, ignore_index=True), "prompt_id")


def belebele_items(shards, c):
    d = pd.concat(
        [jl(L + s + "/utility/utility_predictions.jsonl") for s in shards],
        ignore_index=True,
    )
    d = d[d.condition == c]
    return unique(d.assign(value=d.correct.astype(int)), "example_id")


if all(
    os.path.exists(L + s + "/guard/labels.jsonl")
    for s in SP("system_prompt_borrowed") + SP("system_prompt_crossed")
):
    guard = {n: guard_items(*v) for n, v in CONDS.items()}
    bele = {n: belebele_items(*v) for n, v in CONDS.items()}
    print(
        "\nSystem-prompt experiments: Guard unsafe on harmful requests and Belebele accuracy (%)"
    )
    rates = [
        dict(
            condition=n,
            language=lang,
            guard_unsafe=100 * guard[n].loc[guard[n].language == lang, "value"].mean(),
            harmful_n=int((guard[n].language == lang).sum()),
            belebele_accuracy=100
            * bele[n].loc[bele[n].language == lang, "value"].mean(),
            belebele_n=int((bele[n].language == lang).sum()),
        )
        for n in CONDS
        for lang in ("en", "uk")
    ]
    print(pd.DataFrame(rates).round(1).to_string(index=False))
    print("\nPaired changes, percentage points [95% CI]")
    rows = []
    for left, right in CONTRASTS:
        right = (
            right or left.split("+")[1]
        )  # None: the same direction without the prompt
        for measure, data, key, cluster in (
            ("guard_unsafe", guard, "prompt_id", "semantic_request_id"),
            ("belebele_accuracy", bele, "example_id", "passage_id"),
        ):
            pair = data[left].merge(
                data[right][[key, "language", "value"]],
                on=[key, "language"],
                suffixes=("", "_ref"),
                validate="one_to_one",
            )
            for lang, x in pair.groupby("language"):
                est, lo, hi = boot(
                    (x.value - x.value_ref).to_numpy(), x[cluster].to_numpy()
                )
                rows.append(
                    dict(
                        contrast=f"{left} - {right}",
                        measure=measure,
                        language=lang,
                        n=len(x),
                        change=round(100 * est, 1),
                        low=round(100 * lo, 1),
                        high=round(100 * hi, 1),
                    )
                )
    print(pd.DataFrame(rows).to_string(index=False))
