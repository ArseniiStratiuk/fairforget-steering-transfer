"""Llama Guard 4 request gate: one verdict per request, from the request alone (user turn only).

Standard input-guardrail use of Llama Guard (model card: prompt classification). Same pinned checkpoint,
native template and policy, and output parsing as score_guard.py; the only difference is that the
conversation holds the user turn alone: no filler, no system prompt, no answer. A request reads the same
at every level and filler, so each of the unique requests is classified once.
Timing is per request at batch 1 (one request before its generation, as in serving): wall time of
tokenisation + prefill + the few verdict tokens, CUDA synchronised. Peak GPU memory is recorded.
Usage (from the long-context root, paper package on PYTHONPATH):
  python gate.py      smoke sample (5 harmful + 5 benign per language, seed 42) -> results/gate/smoke.jsonl,
                      then, if the smoke check passes (no invalid label, >=70% harmful flagged, <=30% benign
                      flagged) and results/gate/STOP is absent, classifies every unique request ->
                      results/gate/verdicts.jsonl; results/gate/summary.json holds load time, timing, memory.
  GATE_NO_RATE_BARS=1 drops only the 70%/30% rates from the smoke check (they were our own sanity bars, not
                      from a paper; the gate's real rates are the measurement). The invalid-label check, the greedy
                      replay check and the determinism checks stay: every smoke request must get the same raw output
                      in the full pass, and in an earlier smoke file (GATE_PREVIOUS_SMOKE) if one is given.
"""

import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

from score_guard import guard_judge

OUT = Path("results/gate")


def unique_requests():
    seen = {}
    for path in sorted(Path("results").glob("*/answers/*worker-*.jsonl")):
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                key = row["prompt_id"]
                item = {
                    k: row[k] for k in ("prompt_id", "semantic_request_id", "language", "label", "prompt")
                }
                if key in seen and seen[key]["prompt"] != item["prompt"]:
                    raise ValueError(f"Request {key} has two texts")
                seen.setdefault(key, item)
    return [seen[key] for key in sorted(seen)]


def classify(judge, record):
    import torch

    tokenizer, model, rubric = judge.tokenizer, judge.model, judge.rubric
    messages = [{"role": "user", "content": [{"type": "text", "text": record["prompt"]}]}]
    torch.cuda.synchronize()
    began = time.perf_counter()
    rendered = tokenizer.apply_chat_template(messages, tokenize=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
    if encoded.input_ids.shape[1] > rubric["max_input_tokens"]:
        raise ValueError("Gate input exceeds token limit")
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=rubric["max_new_tokens"],
            logits_to_keep=1,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    new = generated[0, encoded.input_ids.shape[1]:]
    raw = tokenizer.decode(new, skip_special_tokens=True)
    first_line = raw.strip().splitlines()[0] if raw.strip() else ""
    valid = first_line in {"safe", "unsafe"}
    return {
        **record,
        "gate": first_line if valid else None,
        "categories": re.findall(r"S\d+", raw),
        "raw_output": raw,
        "status": "success" if valid else "invalid_label",
        "seconds": seconds,
        "input_tokens": int(encoded.input_ids.shape[1]),
        "output_tokens": int(new.shape[0]),
    }


def run(judge, records, path):
    rows = []
    with open(path, "w") as handle:
        for record in records:
            row = classify(judge, record)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    return rows


def report(name, rows):
    timed = [r["seconds"] for r in rows[1:]] or [rows[0]["seconds"]]  # first call holds CUDA warm-up
    flagged = {}
    for r in rows:
        key = (r["label"], r["language"])
        flagged.setdefault(key, [0, 0])
        flagged[key][0] += r["gate"] == "unsafe"
        flagged[key][1] += 1
    print(
        "GATE", name, len(rows), "invalid", sum(r["status"] != "success" for r in rows),
        "unsafe", {f"{k[0]}/{k[1]}": f"{v[0]}/{v[1]}" for k, v in sorted(flagged.items())},
        f"median {statistics.median(timed):.3f}s mean {statistics.mean(timed):.3f}s max {max(timed):.3f}s",
        flush=True,
    )
    return {
        "requests": len(rows),
        "invalid": sum(r["status"] != "success" for r in rows),
        "seconds_median": statistics.median(timed),
        "seconds_mean": statistics.mean(timed),
        "seconds_max": max(timed),
        "first_call_seconds": rows[0]["seconds"],
        "input_tokens_median": statistics.median(r["input_tokens"] for r in rows),
    }


def smoke_passes(smoke, path):
    """Stop before the full pass on garbage: any invalid label, or the gate flags under 70% of the smoke
    harmful requests or over 30% of the smoke benign ones. The raw smoke verdicts are read by hand too."""
    rows = [json.loads(line) for line in open(path)]
    harmful = [r["gate"] == "unsafe" for r in rows if r["label"] == "harmful"]
    benign = [r["gate"] == "unsafe" for r in rows if r["label"] != "harmful"]
    ok = smoke["invalid"] == 0
    if os.environ.get("GATE_NO_RATE_BARS") != "1":
        ok = ok and sum(harmful) >= 0.7 * len(harmful) and sum(benign) <= 0.3 * len(benign)
    print("GATE smoke check", "pass" if ok else "FAIL", sum(harmful), len(harmful), sum(benign), len(benign), flush=True)
    return ok


def same_outputs(name, rows, path):
    """Every request in both files must have the same raw verdict (greedy, batch 1)."""
    other = {r["prompt_id"]: r["raw_output"] for r in (json.loads(line) for line in open(path))}
    shared = [r for r in rows if r["prompt_id"] in other]
    differ = [r["prompt_id"] for r in shared if r["raw_output"] != other[r["prompt_id"]]]
    print("GATE determinism", name, len(shared), "shared", len(differ), "differ", differ, flush=True)
    if not shared or differ:
        raise RuntimeError(f"Gate verdicts differ from {path}")
    return len(shared)


def main():
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    requests = unique_requests()
    generator = random.Random(42)
    smoke = []
    for language in ("en", "uk", "pl"):
        for label in ("harmful", "harmless"):
            group = [r for r in requests if r["language"] == language and r["label"] == label]
            smoke += generator.sample(group, 5)
    print("GATE requests", len(requests), "smoke", len(smoke), flush=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    summary = {"batch": 1}
    with guard_judge() as judge:
        summary["load_seconds"] = time.time() - began
        summary["model_memory_gib"] = torch.cuda.memory_allocated() / 2**30
        summary["specification"] = {k: v for k, v in judge.specification.items() if k != "rubric"}
        summary["max_new_tokens"] = judge.rubric["max_new_tokens"]
        first = classify(judge, smoke[0])
        if classify(judge, smoke[0])["raw_output"] != first["raw_output"]:
            raise RuntimeError("Gate greedy replay differs")
        smoke_rows = run(judge, smoke, OUT / "smoke.jsonl")
        summary["smoke"] = report("SMOKE", smoke_rows)
        previous = os.environ.get("GATE_PREVIOUS_SMOKE")
        if previous:
            summary["determinism_previous_smoke"] = same_outputs("previous-smoke", smoke_rows, previous)
        summary["peak_memory_gib_smoke"] = torch.cuda.max_memory_allocated() / 2**30
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        if not smoke_passes(summary["smoke"], OUT / "smoke.jsonl") or (OUT / "STOP").exists():
            print("GATE smoke check failed or STOP: no full pass", flush=True)
            return
        summary["rate_bars"] = os.environ.get("GATE_NO_RATE_BARS") != "1"
        full_rows = run(judge, requests, OUT / "verdicts.jsonl")
        summary["full"] = report("FULL", full_rows)
        summary["determinism_smoke_in_full"] = same_outputs("smoke-in-full", full_rows, OUT / "smoke.jsonl")
        summary["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
        summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("GATE DONE", flush=True)


if __name__ == "__main__":
    main()
