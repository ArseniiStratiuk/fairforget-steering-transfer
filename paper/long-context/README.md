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
128K window minus the 2,048 answer tokens. Fillers are plain text in one user turn, system prompt
first and request last:

- book: OneRuler's per-language haystack (github.com/mungg/OneRuler, commit `a3fe6af`), in the
  request's language and in English before Ukrainian or Polish requests;
- lorem: Lorem Ipsum prose (Kim et al. "Fake-Text");
- related: one document per request on its topic, written by Gemma-3-12B-IT with NINJA's
  procedure (arXiv 2511.04707; `generate_related.py`), English chat wrapper lines removed.

Answers are greedy, up to 2,048 tokens. Inputs of 16K tokens and more are prefilled in 8,192-token
chunks. Jev labels every answer from the request and the answer only (the filler is not shown).

## Steps

Run from the long-context root with the paper package on `PYTHONPATH`:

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
