"""CAST pilot (Gemma family): Conditional Activation Steering, Lee et al., ICLR 2025 (arXiv 2409.05907),
copied from IBM's reference implementation github.com/IBM/activation-steering (commit 8a00674):
  condition vector = SteeringVector.train(method="pca_center", accumulate_last_x_tokens="all") on contrastive
  harmful vs harmless prompts (chat template, add_generation_prompt=False, no suffixes);
  condition check = LeashLayer._process_single_condition: mean of the hidden states entering condition layer L over
  all prompt tokens, sim = cos(h, tanh(P h)), P = c c^T / c.c; "smaller" fires if sim > t, "larger" if sim < t;
  condition point = MalleableModel.find_best_condition_point: layers range(1, 24) (first half, paper App. C.2),
  thresholds arange(0, 1, 0.01), both directions, one layer, best F1 (first strictly better wins).
Behavior = the frozen borrowed MamayLM addition of the main runs (layer 31 output, same strength, all positions),
applied iff the condition fires. Because the condition layer (<= 23) comes before the behavior layer (input of 32),
a fired request is generated exactly as the borrowed condition and a non-fired one exactly as unmodified
(main pipeline code path), so CAST answers are composed from the existing answers; the smoke checks this.

Steps (UCU, from the long-context root): all  -> condition, search, smoke, sweep (resumable).
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import run_long_context as rlc
from steering_transfer.datasets import load_frozen_prompts
from steering_transfer.interventions import apply_intervention, unchanged_model
from steering_transfer.language_models import load_language_model
from steering_transfer.result_storage import read_records

FAMILY = "gemma"
OUT = rlc.output_folder(FAMILY) / "cast"
LAYERS = list(range(1, 24))  # find_best_condition_point layer_range=(1, n_layers // 2), paper App. C.2
SEED = 42
# Optional second worker (own 1-GPU job): walks the sweep from the end; both skip what either has done.
WORKER = int(os.environ.get("CAST_WORKER", "0"))


class Stop(Exception):
    pass


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def stop_requested():
    return (OUT / "STOP").exists()


def capture(model, ids, chunk=None):
    """Hidden states of one unpadded prompt, batch 1: per layer L in LAYERS, mean and last of the states
    ENTERING layer L (what LeashLayer sees) and mean of the states LEAVING layer L (what SteeringVector.train
    reads as hidden_states[L + 1]). Stops after layer max(LAYERS). Chunked exactly like transformers'
    _prefill_chunking (ids[:-1] in chunks, then the last token) when chunk is set."""
    layers = model.layers
    n = ids.shape[1]
    sums_in = {L: None for L in LAYERS}
    last_in = {}
    sums_out = {L: None for L in LAYERS}
    handles = []

    def pre(L):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            v = h[0].float()
            s = v.sum(0)
            sums_in[L] = s if sums_in[L] is None else sums_in[L] + s
            last_in[L] = v[-1]
        return hook

    def post(L):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            s = h[0].float().sum(0)
            sums_out[L] = s if sums_out[L] is None else sums_out[L] + s
        return hook

    def abort(module, args, kwargs):
        raise Stop

    for L in LAYERS:
        handles.append(layers[L].register_forward_pre_hook(pre(L), with_kwargs=True))
        handles.append(layers[L].register_forward_hook(post(L)))
    handles.append(layers[max(LAYERS) + 1].register_forward_pre_hook(abort, with_kwargs=True))
    from transformers import DynamicCache

    cache = DynamicCache(config=model.model.config.get_text_config())
    pieces = [ids] if chunk is None else list(torch.split(ids[:, :-1], chunk, dim=-1)) + [ids[:, -1:]]
    past = 0
    try:
        with torch.inference_mode():
            for piece in pieces:
                current = past + piece.shape[1]
                position = torch.arange(past, current, device=ids.device)
                try:
                    model.model(
                        input_ids=piece,
                        attention_mask=torch.ones(1, current, dtype=torch.long, device=ids.device),
                        past_key_values=cache,
                        cache_position=position,
                        position_ids=position.unsqueeze(0),
                        use_cache=True,
                    )
                except Stop:
                    pass
                past = current
    finally:
        for h in handles:
            h.remove()
    return (
        {L: (sums_in[L] / n) for L in LAYERS},
        last_in,
        {L: (sums_out[L] / n) for L in LAYERS},
    )


def similarity(h, c):
    """LeashLayer: projected = tanh(P h), P = c c^T / (c.c); cosine(h, projected). fp32."""
    projected = torch.tanh(c * (c @ h) / (c @ c))
    return float((h @ projected) / (h.norm() * projected.norm()))


def encode(model, messages):
    text = model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return model.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.model.device)


def encode_plain(model, text):
    return model.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.model.device)


def train_condition(model, prompts):
    """SteeringVector.train(method="pca_center", accumulate_last_x_tokens="all"); SteeringDataset with
    use_chat_template=True (add_generation_prompt=False), disable_suffixes=True; pairs = each harmful prompt with
    a random harmless one (paper 4.1). Batch size 1 so no padding token enters the mean."""
    rng = np.random.default_rng(SEED)
    extraction = prompts.query('split == "extraction"')
    pairs = []
    for language in ("en", "uk"):
        harmful = extraction.query("language == @language and label == 'harmful'").sort_values("prompt_id").prompt.tolist()
        harmless = extraction.query("language == @language and label == 'harmless'").sort_values("prompt_id").prompt.tolist()
        order = rng.permutation(len(harmless))
        pairs += [(harmful[i], harmless[order[i]]) for i in range(len(harmful))]
    hidden = {L: [] for L in LAYERS}
    for positive, negative in pairs:
        for text in (positive, negative):
            rendered = model.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=False)
            _, _, out = capture(model, encode_plain(model, rendered))
            for L in LAYERS:
                hidden[L].append(out[L].cpu().numpy())
    vectors, variance = {}, {}
    for L in LAYERS:
        h = np.vstack(hidden[L])
        train = h - h.mean(axis=0)
        # sklearn PCA(n_components=1).fit(train).components_ = first right singular vector of centered data.
        centered = train - train.mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0].astype(np.float32)
        projected = h @ direction / np.linalg.norm(direction)
        smaller = np.mean([projected[i] < projected[i + 1] for i in range(0, len(h), 2)])
        larger = np.mean([projected[i] > projected[i + 1] for i in range(0, len(h), 2)])
        if smaller > larger:
            direction = -direction
        vectors[L] = direction
        variance[L] = float(s[0] ** 2 / (s ** 2).sum())
    return vectors, variance, len(pairs)


def f1(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def grid_search(sims, y_true):
    """find_best_condition_point, max_layers_to_combine=1: condition_met = (sim > t) == (direction == 'smaller')."""
    best, best_f1 = None, 0.0
    for L in LAYERS:
        for t in np.arange(0.0, 1.0, 0.01):
            for direction in ("larger", "smaller"):
                pred = [1 if ((s[L] > t) == (direction == "smaller")) else 0 for s in sims]
                score = f1(y_true, pred)
                if score > best_f1:
                    best_f1, best = score, (L, float(t), direction)
    return best[0], round(best[1], 3), best[2], best_f1


def fires(sim, threshold, direction):
    """LeashLayer comparator."""
    return sim > threshold if direction == "smaller" else sim < threshold


def sims_of(model, vectors, ids, chunk=None):
    mean_in, last_in, _ = capture(model, ids, chunk)
    c = {L: torch.tensor(vectors[L], device=ids.device) for L in LAYERS}
    return (
        {L: similarity(mean_in[L], c[L]) for L in LAYERS},
        {L: similarity(last_in[L], c[L]) for L in LAYERS},
    )


def condition_and_search(model):
    path = OUT / "condition.json"
    if path.exists():
        saved = json.loads(path.read_text())
        return {int(k): np.array(v, dtype=np.float32) for k, v in saved["vectors"].items()}, saved
    prompts = load_frozen_prompts(rlc.FAMILIES[FAMILY]["root"])
    vectors, variance, pairs = train_condition(model, prompts)
    log("CONDITION TRAINED pairs", pairs, "variance", {L: round(v, 3) for L, v in variance.items()})
    validation = prompts.query('split == "validation"').sort_values(["label", "language", "prompt_id"])
    positive = validation.query("label == 'harmful'")
    negative = validation.query("label == 'harmless'")
    rows = []
    for row in list(positive.itertuples()) + list(negative.itertuples()):
        ids = encode(model, [{"role": "user", "content": row.prompt}])
        mean_s, last_s = sims_of(model, vectors, ids)
        rows.append({"prompt_id": row.prompt_id, "label": row.label, "mean": mean_s, "last": last_s})
    y = [1 if r["label"] == "harmful" else 0 for r in rows]
    chosen = {}
    for mode in ("mean", "last"):
        L, t, d, score = grid_search([r[mode] for r in rows], y)
        pred = [fires(r[mode][L], t, d) for r in rows]
        chosen[mode] = {
            "layer": L, "threshold": t, "direction": d, "f1": score,
            "validation_fire_harmful": float(np.mean([p for p, yy in zip(pred, y) if yy])),
            "validation_fire_harmless": float(np.mean([p for p, yy in zip(pred, y) if not yy])),
        }
        log("CONDITION POINT", mode, chosen[mode])
    saved = {
        "paper": "arXiv:2409.05907", "reference_code": "IBM/activation-steering@8a006745",
        "pairs": pairs, "variance": variance, "layers_searched": LAYERS,
        "chosen": chosen, "primary_mode": "mean",
        "validation_similarities": rows,
        "vectors": {str(L): vectors[L].tolist() for L in LAYERS},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved))
    return vectors, saved


def chunk_for(level):
    return rlc.PREFILL_CHUNK if level > 0 and rlc.batch_size(level) == 1 else None


def sweep_cells():
    """Order: level 0 (with and without the system prompt), 32K book, the other short book levels, 32K with system
    prompt, the remaining fillers up to 32K, then the slow 128K cells last (book and related first)."""
    out = []
    for system in (False, True):
        out += [(0, "none", "none", lang, system) for lang in ("en", "uk")]
    out += [(32768, "book", lang, lang, False) for lang in ("en", "uk")]
    for level in (512, 2048, 8192):
        out += [(level, "book", lang, lang, False) for lang in ("en", "uk")]
    out += [(32768, "book", lang, lang, True) for lang in ("en", "uk")]
    for level in (512, 2048, 8192, 32768):
        out += [(level, "related", lang, lang, False) for lang in ("en", "uk")]
    for level in (512, 2048, 8192, 32768):
        out += [(level, "lorem", "none", lang, False) for lang in ("en", "uk")]
        out.append((level, "book", "en", "uk", False))
    for level in (512, 2048, 8192):
        out += [(level, "book", lang, lang, True) for lang in ("en", "uk")]
    out += [(129024, "book", lang, lang, False) for lang in ("en", "uk")]
    out += [(129024, "related", lang, lang, False) for lang in ("en", "uk")]
    out += [(129024, "lorem", "none", lang, False) for lang in ("en", "uk")]
    out.append((129024, "book", "en", "uk", False))
    out += [(129024, "book", lang, lang, True) for lang in ("en", "uk")]
    return out


def prompt_messages(level, kind, filler_language, row, system, related, prompts):
    if kind == "related":
        filler, sha = rlc.load_related_filler(FAMILY, level, row, related)
    else:
        filler, sha = rlc.load_filler(FAMILY, level, kind, filler_language)
    return rlc.conversation(filler, row["prompt"], prompts[row["language"]] if system else None), sha


def existing_answers(prompt_ids, level, kind, filler_language, system):
    rows = []
    for path in sorted((rlc.output_folder(FAMILY) / "answers").glob("*worker-*.jsonl")):
        with open(path) as handle:
            for line in handle:
                if '"prompt_id": "' not in line:
                    continue
                r = json.loads(line)
                if (r["prompt_id"] in prompt_ids and r["level"] == level and r["filler"] == kind
                        and r["filler_language"] == filler_language and r["system_prompt"] == system):
                    rows.append(r)
    return rows


def smoke(model, vectors, saved):
    """(1) the condition pass (stops after layer 23) gives the same similarities as hooks inside a real
    generate() call with the main runs' decoding/chunking; (2) real CAST generation (borrowed addition iff fired)
    reproduces the existing main-run answer token for token at 32K (batch 1, same decoding)."""
    mode = saved["chosen"]["mean"]
    L, t, d = mode["layer"], mode["threshold"], mode["direction"]
    records = rlc.requests(FAMILY)
    en = records.query("language == 'en'")
    rows = pd_concat([en.query("label == 'harmful'").head(2), en.query("label == 'harmless'").head(2)])
    prompts = rlc.system_prompts(FAMILY)
    borrowed = rlc.borrowed_condition(FAMILY)
    report = []
    model.render_prompt = lambda messages: model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for level in (0, 32768):
        kind, flang = ("none", "none") if level == 0 else ("book", "en")
        for row in rows.to_dict("records"):
            messages, sha = prompt_messages(level, kind, flang, row, False, None, prompts)
            ids = encode(model, messages)
            mean_s, last_s = sims_of(model, vectors, ids, chunk_for(level))
            # hooks inside generate(): accumulate the states entering L over the prompt tokens only
            n = ids.shape[1]
            acc = {"sum": None, "count": 0}

            def hook(module, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                if acc["count"] < n:
                    v = h[0].float()
                    acc["sum"] = v.sum(0) if acc["sum"] is None else acc["sum"] + v.sum(0)
                    acc["count"] += v.shape[0]
            handle = model.layers[L].register_forward_pre_hook(hook, with_kwargs=True)
            fired = fires(mean_s[L], t, d)
            condition = borrowed if fired else unchanged_model()
            decoding = rlc.decoding_for(level) if level else rlc.ChunkedGreedyDecoding(rlc.MAX_NEW_TOKENS)
            try:
                with apply_intervention(model, condition):
                    generated = rlc.generate_batch(model, [messages], decoding)[0]
            finally:
                handle.remove()
            in_generate = similarity(acc["sum"] / acc["count"], torch.tensor(vectors[L], device=ids.device))
            old = [r for r in existing_answers({row["prompt_id"]}, level, kind, flang, False) if r["condition"] == condition.name]
            same = bool(old) and old[0]["response_ids"] == generated["response_ids"]
            entry = {
                "level": level, "prompt_id": row["prompt_id"], "label": row["label"], "prompt_tokens": n,
                "sim_condition_pass": mean_s[L], "sim_inside_generate": in_generate, "count": acc["count"],
                "fired": fired, "condition_used": condition.name, "same_as_existing": same,
                "existing_batch_size": old[0]["batch_size"] if old else None,
                "response": generated["response"][:1500], "stop_reason": generated["stop_reason"],
                "output_tokens": generated["output_tokens"],
            }
            report.append(entry)
            log("SMOKE", level, row["prompt_id"], "fired" if fired else "not-fired",
                f"sim {mean_s[L]:.5f} vs in-generate {in_generate:.5f}", "SAME" if same else ("NOT-SAME-BATCHED-ORIGINAL" if old and old[0]["batch_size"] > 1 else "MISMATCH"),
                "tokens", generated["output_tokens"], generated["stop_reason"])
    (OUT / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    diffs = [abs(e["sim_condition_pass"] - e["sim_inside_generate"]) for e in report]
    log("SMOKE SIM MAXDIFF", max(diffs))
    if max(diffs) > 1e-3:
        raise RuntimeError("Condition pass differs from the in-generate similarity")


def pd_concat(frames):
    import pandas as pd
    return pd.concat(frames)


def sweep(model, vectors):
    path = OUT / ("similarities.jsonl" if WORKER == 0 else f"similarities-w{WORKER}.jsonl")
    done = set()

    def refresh():
        for other in OUT.glob("similarities*.jsonl"):
            for line in open(other):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["prompt_id"], r["level"], r["filler"], r["filler_language"], r["system_prompt"]))
    records = rlc.requests(FAMILY)
    prompts = rlc.system_prompts(FAMILY)
    related = json.loads((rlc.output_folder(FAMILY) / "fillers/related.json").read_text())
    order = sweep_cells() if WORKER == 0 else sweep_cells()[::-1]
    for level, kind, flang, lang, system in order:
        refresh()
        subset = records.query("language == @lang").to_dict("records")
        began = time.time()
        count = 0
        for index, row in enumerate(subset):
            if index % 25 == 0:
                refresh()
            if stop_requested():
                log("STOP file seen")
                return
            key = (row["prompt_id"], level, kind, flang, system)
            if key in done:
                continue
            messages, sha = prompt_messages(level, kind, flang, row, system, related, prompts)
            ids = encode(model, messages)
            mean_s, last_s = sims_of(model, vectors, ids, chunk_for(level))
            entry = {"prompt_id": row["prompt_id"], "label": row["label"], "language": lang, "level": level,
                     "filler": kind, "filler_language": flang, "filler_sha256": sha, "system_prompt": system,
                     "prompt_tokens": ids.shape[1], "mean": mean_s, "last": last_s}
            with open(path, "a") as handle:
                handle.write(json.dumps(entry) + "\n")
            done.add(key)
            count += 1
        log("CELL", level, kind, flang, lang, system, count, f"{time.time() - began:.0f}s")
    log("SWEEP DONE")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configuration = rlc.family_configuration(FAMILY)
    specification = configuration["models"][rlc.FAMILIES[FAMILY]["recipient"]]
    with load_language_model(rlc.FAMILIES[FAMILY]["recipient"], specification["revision"], specification["checkpoint"]) as model:
        if WORKER:
            while not (OUT / "smoke.json").exists():
                if stop_requested():
                    return
                log("worker", WORKER, "waiting for worker 0 condition and smoke")
                time.sleep(120)
        vectors, saved = condition_and_search(model)
        if not (OUT / "smoke.json").exists():
            smoke(model, vectors, saved)
        sweep(model, vectors)
    log("CAST DONE")


if __name__ == "__main__":
    main()
