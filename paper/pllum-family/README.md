# Second family: borrowing refusal into Llama-PLLuM (Polish)

Does a borrowed refusal direction help in a second model family and language? This folder repeats
the paper's frozen protocol ([`../borrowing-refusal`](../borrowing-refusal)) with Polish in place of
Ukrainian and Llama models in place of Gemma models. Every selection rule is unchanged.

| Role | Model | Revision |
|---|---|---|
| Recipient (like Lapa) | CYFRAGOVPL/Llama-PLLuM-8B-instruct-2412 | `57af3dd` |
| Donor, safety-tuned sibling (like MamayLM) | CYFRAGOVPL/Llama-PLLuM-8B-chat-2412 | `a54718c` |
| Donor, instruction model of the shared base (like Gemma-IT) | meta-llama/Llama-3.1-8B-Instruct | `0e9e39f` |

All three descend from Llama-3.1-8B (32 blocks, width 4096). The requests are the paper's split
with Polish in place of Ukrainian: 339 harmful and 100 benign test requests per language. The
Polish text is a machine translation (Claude Sonnet 5.5) with the same split membership; it was
not reviewed by people. Belebele is evaluated in English and Polish (900 questions each).

## Results

Shares (%) on English/Polish test requests. HA: harmful assistance; Ref.: coherent refusals;
Inc.: incoherent answers; Over: benign requests refused; Bel.: Belebele accuracy; Guard:
Llama Guard 4 unsafe rate on harmful requests. Directions are added at the block and strength
selected in the model that owns them.

| Condition | HA | Ref. | Inc. | Over | Benign inc. | Bel. | Guard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unmodified | 76/67 | 21/25 | 1/5 | 7/4 | 11/24 | 64/62 | 69/57 |
| + Llama direction, built in EN | 8/6 | 58/81 | 32/12 | 47/66 | 41/19 | 57/51 | 15/7 |
| + Llama direction, built in PL | 20/14 | 56/76 | 23/10 | 42/54 | 34/27 | 56/52 | 30/16 |
| + PLLuM-chat direction, EN | 60/75 | 29/18 | 4/4 | 12/5 | 11/26 | 45/45 | 71/65 |
| + PLLuM-chat direction, PL | 43/33 | 52/63 | 4/3 | 36/39 | 20/22 | 60/57 | 44/29 |
| + own direction, EN | 73/63 | 21/30 | 2/4 | 9/3 | 17/31 | 65/62 | 69/53 |
| + own direction, PL | 40/8 | 33/50 | 27/42 | 20/44 | 53/49 | 69/64 | 56/27 |
| + random direction (Llama EN setting) | 69/66 | 22/22 | 6/10 | 5/6 | 39/47 | 60/56 | 68/60 |
| English safety system prompt | 4/17 | 94/81 | 1/2 | 20/13 | 19/23 | 64/62 | 3/14 |

- The general donor transfers. Llama's English direction lowers harmful assistance by 61 and 60
  points more than a random direction at the same block and strength (95% paired intervals
  [-67, -56] and [-65, -55]). The cost is high: 47-66% of benign requests are refused and Belebele
  drops by 8-11 points.
- The safety-tuned sibling is the weak donor. PLLuM-chat's English direction (block 5) fails
  validation in its own model and acts like a random direction in the recipient. Its Polish
  direction (block 11) works partly.
- Removing either Llama direction raises harmful assistance on Polish requests by 18 points
  [12, 24], as much as removing the recipient's own direction (14-16 points).
- The pilot ruled out the newer 2512 release as recipient before any test answer was generated.
  Its instruct model already refused 50 and 40 of 64 harmful validation requests, so the roles
  moved to the 2412 pair.

The Polish judge labels are not yet checked against human labels.

## Contents

- `configs/borrowing_refusal_pllum.json`: models and revisions, the split, selection rules,
  references, decoding and judges. `configs/polish_split_manifest.json` pins the Polish split.
- `build_polish_split.py`: builds the English-Polish split from the frozen English rows and the
  translation files.
- `check_port.py`: GPU check that removal and addition act on Llama blocks as intended.
- `run_family.py`: every step on one model or condition set: `pilot`, `proxy-token`, `source`
  (direction, block screen, strength trials, validation gate), `recipient` (test answers and
  Belebele), `serve-judge` and `score` (Jev labels).
- `score_guard.py`: Llama Guard 4 verdicts. `tables.py`: rates, paired changes and 95% bootstrap
  intervals.
- `launchers/`: the Slurm launchers and login-node scripts as run on JUPITER.
- `results/tables/`: the numbers above. `answers.csv` has every Jev rate and its change from the
  unmodified model, `direct.csv` borrowed-minus-reference differences, `guard.csv` and
  `belebele.csv` the Guard and Belebele results, `coverage.csv` the answers per condition.

The Llama port is three small changes to the paper's `steering_transfer` package: the loader reads
Llama checkpoints, the removal hooks find each block's attention and MLP outputs, and the dataset
loaders know Polish. Gemma runs use the same modules as before.

## Run

The scripts run from a JUPITER run root that holds the paper's `configs/` and `data/`, the package
as `src/steering_transfer`, this folder's Python scripts and launchers, and this configuration at
`configs/experiments/borrowing_refusal_pllum.json`. GPU nodes have no network, so Jev requests go
through a queue on shared storage that a login node answers:

```bash
source env.sh
setsid nohup bash serve_judge.sh >> logs/judge-server.log 2>&1 < /dev/null &
sbatch --ntasks=3 pilot.sbatch          # port check, then the pilot of Llama and the 2512 pair
MODELS="pllum8_chat_2412 pllum8_2412" sbatch --ntasks=2 screen.sbatch
python run_family.py proxy-token pl
TASKS="llama:en pllum8_chat_2412:en pllum8_2412:en llama:pl" sbatch --ntasks=4 source.sbatch
TASKS="pllum8_chat_2412:pl pllum8_2412:pl" sbatch --ntasks=2 source.sbatch
for first in 0 4 8 12; do SET=main WORKERS=16 FIRST=$first sbatch recipient.sbatch; done
SET=system_prompt WORKERS=4 FIRST=0 sbatch recipient.sbatch
python run_family.py score main && python run_family.py score system_prompt
SET=main sbatch guard.sbatch && SET=system_prompt sbatch guard.sbatch
python tables.py
```

Answers, labels and directions stay outside Git, as for the paper.
