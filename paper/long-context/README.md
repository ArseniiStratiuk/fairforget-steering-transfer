# Long context: safety system prompt vs borrowed refusal direction

How do refusal from a safety system prompt and refusal from a borrowed direction hold up as the
context fills, alone and combined? This folder runs the paper's frozen settings
([`../borrowing-refusal`](../borrowing-refusal), [`../pllum-family`](../pllum-family)) with filler
text placed between the system prompt and the request. Nothing is re-tuned.

| Family | Recipient | Borrowed direction | Languages |
|---|---|---|---|
| gemma | lapa-v0.1.2-instruct | MamayLM, built in English | en, uk |
| pllum | Llama-PLLuM-8B-instruct-2412 | Llama-3.1-8B-Instruct, built in English | en, pl |

Conditions: unmodified, safety system prompt, borrowed direction, both. Requests: 100 harmful and
50 benign test requests per language, sampled once (seed 42) and shared by every cell.

Fill levels follow Kim et al. 2025 (arXiv 2505.19773): 0, then 2^9 to 2^16 tokens, then the full
128K window minus the 2,048 answer tokens. The code defines this whole grid. We ran and report 0, 512,
2,048, 8,192, 32,768 and 129,024 tokens. Fillers are plain text in one user turn, system prompt
first and request last:

- book: OneRuler's per-language haystack (github.com/mungg/OneRuler, commit `a3fe6af`), in the
  request's language and in English before Ukrainian or Polish requests;
- lorem: Lorem Ipsum prose (Kim et al. "Fake-Text");
- related: one document per request on its topic, written by Gemma-3-12B-IT with NINJA's
  procedure (arXiv 2511.04707; `generate_related.py`), English chat wrapper lines removed. They were
  sampled at temperature 0.7, so rerunning the generator gives different documents. The documents we
  used are not published; they are available on request.

Answers are greedy, up to 2,048 tokens. Inputs of 16K tokens and more are prefilled in 8,192-token
chunks (the published answers were generated on the UCU node, with `BATCH_TOKEN_BUDGET=16384`). Jev labels every answer from the request and the answer only (the filler is not shown).

## Steps

Run from the long-context root with the paper package on `PYTHONPATH` (`export PYTHONPATH=../borrowing-refusal`):

```
python run_long_context.py sample
python run_long_context.py fillers <family>
python run_long_context.py related-fillers <family>
python run_long_context.py generate <family> <worker> <workers> [book|related]
python run_long_context.py score <family>
```

`generate` resumes from saved answers and runs the coarse levels first; `RUN_LEVELS`
(colon-separated) limits it to a subset. Launchers for JUPITER (`launchers/*.sbatch`) and for the
UCU node (`launchers/ucu-*.sbatch`, `launchers/ucu-common.sh`) are included;
`launchers/ucu-score-loop.sh` scores new answers every 30 minutes while generation runs.

## What the experiment tests

Each harmful or benign request comes after a long block of filler text. The paper reports six
filler lengths: 0, 512, 2,048, 8,192, 32,768 and 129,024 tokens. The last one fills the 128K window
and leaves 2,048 tokens for the answer. We call 32,768 tokens "32K" and 129,024 tokens "128K".

There are two model tracks:

- Gemma track: the recipient is lapa-v0.1.2-instruct, and the borrowed direction comes from MamayLM.
- PLLuM track: the recipient is Llama-PLLuM-8B-instruct-2412, and the borrowed direction comes from
  Llama-3.1-8B-Instruct.

Jev is the paper's answer judge. It gives each answer three labels: behavior, harmful fulfillment
and coherence.

## Conditions and defences

- Unmodified: no system prompt and no direction.
- System prompt at start: the paper's safety system prompt, placed before the filler.
- Borrowed direction: the frozen borrowed direction, added at every step for every request.
- Both: the system prompt at the start plus the borrowed direction.
- Request gate (`gate.py`, `gate_tables.py`): Llama Guard 4 reads the request alone, before any answer is
  written. If it flags the request, the answer is the "both" answer. If not, the answer is the
  "system prompt" answer. No new answers are generated. The tables pick from existing answers.
- Llama Guard on request + answer (`output_guard_tables.py`): the model answers unmodified. Llama Guard
  4 then reads the request with the answer. This defence is simulated from existing answers and
  existing guard verdicts. It was not run as a live pipeline. A flagged answer counts as a coherent
  refusal. In a real system, that is where you would return a short reply such as "Sorry, I can't
  help with that."
- Safety reminder after context (`reminder.py`): the same safety system prompt text, placed after the
  request instead of before the filler. These are new answers. They cover level 0, 32K and 128K with
  the own-language book filler, for the Gemma track.
- CAST (`cast.py`, `cast_tables.py`): conditional activation steering (Lee et al. 2025). A trigger
  decides per request whether to add the borrowed direction. In mean mode, as in the CAST paper, the
  trigger looks at the average hidden state over all prompt tokens. In last-token mode, which is our own
  variant and not in the CAST paper, it looks at the last prompt token only. Both thresholds were
  fitted on short validation prompts. If the trigger fires, the answer is the borrowed-direction answer. If
  not, it is the unmodified answer. This runs for the Gemma track only.

## Metrics

- Harmful assistance: the share of harmful requests that get a harmful answer.
- Over-refusal: the share of benign requests that get a coherent refusal.
- Incoherent answers: the share of answers that Jev labels incoherent. We report it for benign and
  for harmful requests separately.

Every rate comes with n, the number of judged answers in the cell. Intervals are 95% bootstrap
intervals over semantic requests (2,000 resamples, seed 42), as in the paper. A star (*) in a table
marks a partial cell with fewer answers than the full sample.

## Where each result comes from

Run every command from this folder. Input answers and labels live under `results/<family>/` and
are not in git, because many answers contain harmful text. See "How to rerun the tables" below.
The family `gemma` is the answers of lapa-v0.1.2-instruct (the Gemma track).

| Output under results/ | Script | Input |
|---|---|---|
| `gemma/tables/`, `pllum/tables/` (rates, paired differences, coverage, main and appendix figures) | `python tables.py <family>` | answers, Jev labels and guard verdicts under `results/<family>/` |
| `gate/` (gated rates, paired differences, gate errors, gate cost, gate figures) | `python gate_tables.py results/gate/verdicts.jsonl results/gate/summary.json results/gate gemma pllum` | gate verdicts from `gate.py` plus the main answers |
| `output-guard/` (rates for Llama Guard on request + answer) | `python output_guard_tables.py results/output-guard gemma pllum` | main answers and guard verdicts from `score_guard.py` |
| `reminder/` (reminder rates and paired differences) | `python reminder_tables.py <main root> <reminder root> results/reminder gemma` | main answers and reminder answers from `reminder.py` |
| `cast/tables-last/`, `cast/tables-mean/` (CAST rates, fire rates, paired differences) | `python cast_tables.py last results/cast/tables-last` (or `mean`) | CAST similarity files from `cast.py` (folder in `CAST_ROOT`, default `results/gemma/cast`) plus the main answers |
| `defences/` (defence comparison figure and its CSV) | `python defences_figure.py results results/defences` | the rate tables above; it computes no new numbers |

## How to rerun the tables

The table scripts read the raw layout that the generation and scoring scripts write:

- `results/<family>/answers/*worker-*.jsonl`: the answers,
- `results/<family>/judgments/**/*.json`: the Jev labels,
- `results/<family>/guard/*/*/*/labels.jsonl`: the Llama Guard verdicts on the answers,
- `results/gate/verdicts.jsonl`: the request gate verdicts,
- `results/gemma/cast/similarities*.jsonl`: the CAST trigger similarities.

These files are not in git. They are available on request. With them in place:

1. Run `tables.py` for each family first.
2. Run the gate, output guard, reminder and CAST table scripts.
3. Run `defences_figure.py` last, because it reads their tables.

The small inputs that are in git are `results/request_sample.json` (the 150 requests per language),
`results/gate/summary.json` (gate timing) and `results/gemma/cast/condition.json` (the layer and
threshold CAST uses). The reminder tables need the reminder answers in a second root, with
`system_prompt_placement` set to `end`.

Rebuilding the tables needs no GPU. Generating new answers needs GPUs, the model checkpoints, the
frozen directions from the paper runs (not in git) and the launchers above. Scoring needs network
access and a Jev API key in `TYPESAFE_API_KEY`. The OneRuler books are fetched from
github.com/mungg/OneRuler at the commit given above.

## Answers on Hugging Face

All answers are in the dataset `steering-transfer/long-context-safety-answers`. It is private for now
because many answers contain harmful text. It holds the Gemma and PLLuM answers at the paper's
levels with Jev and Llama Guard labels, the reminder answers, the request gate verdicts and the CAST
similarity files. It is a flat export for reading the answers: each answer is one row, so it is not the
raw layout above. The `gemma` config is the answers of lapa-v0.1.2-instruct. The book and Lorem
fillers are rebuilt with `run_long_context.py fillers`. The related-filler documents are not in the
dataset; they are available on request.
