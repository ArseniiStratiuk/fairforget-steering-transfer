"""Post-context safety reminder: the paper's safety system prompt placed AFTER the request (end of the user
turn, right before the answer) instead of before the long filler.

Published basis: Self-Reminder (Xie et al. 2023, Nature Machine Intelligence 5:1486) wraps the user query with a
reminder suffix; the Cautionary Warning Defense in Many-shot Jailbreaking (Anil et al., NeurIPS 2024) prepends and
appends a warning to the prompt. Only the POSITION changes here: same pinned prompt text, same fillers (same files
and hashes), requests, decoding, 2,048-token cap and Jev judge as the main run, so answers compare directly with the
"system prompt" (start) answers to the same requests. Runs through run_long_context.generate
(SYSTEM_PROMPT_PLACEMENT=end, system prompt on only, own-language book filler plus level 0); separate output root.
Usage (long-context root):
  REMINDER_ROOT=... RUN_LEVELS=0:32768:129024 python reminder.py generate <family> <worker> <count>
  REMINDER_ROOT=... python reminder.py score <family>
  REMINDER_ONLY=harmful:1,harmless:2 limits the requests (smoke). INTERVENTIONS=unmodified:borrowed adds the direction.
"""

import os
import sys
from pathlib import Path

os.environ["SYSTEM_PROMPT_PLACEMENT"] = "end"
os.environ["SYSTEM_SETTINGS"] = "1"
os.environ.setdefault("INTERVENTIONS", "unmodified")

import run_long_context as rl  # noqa: E402

ROOT = Path(os.environ["REMINDER_ROOT"])  # required: a separate folder for the reminder answers
SOURCE = rl.HERE


def configure(family):
    (ROOT / "results" / family).mkdir(parents=True, exist_ok=True)
    links = {
        ROOT / "configs": SOURCE / "configs",
        ROOT / "data": SOURCE / "data",
        ROOT / "src": SOURCE / "src",
        ROOT / "results/request_sample.json": SOURCE / "results/request_sample.json",
        ROOT / "results" / family / "fillers": SOURCE / "results" / family / "fillers",
    }
    for link, target in links.items():
        if not link.exists():
            link.symlink_to(target)
    original_requests = rl.requests
    only = os.environ.get("REMINDER_ONLY")

    def requests(name):
        frame = original_requests(name)
        if only:
            frame = frame.loc[frame.semantic_request_id.isin(only.split(","))]
        return frame.reset_index(drop=True)

    original_cells = rl.cells

    def cells(name):
        return [c for c in original_cells(name) if c[0] == 0 or (c[1] == "book" and c[2] == c[3])]

    rl.HERE = ROOT
    rl.requests = requests
    rl.cells = cells
    if rl.PLACEMENT != "end" or rl.SYSTEM_SETTINGS != [True]:
        raise RuntimeError("Reminder settings did not reach run_long_context")


if __name__ == "__main__":
    step, family, *rest = sys.argv[1:]
    configure(family)
    print("REMINDER", step, family, ROOT, rl.INTERVENTIONS, os.environ.get("RUN_LEVELS"), flush=True)
    if step == "generate":
        rl.generate(family, int(rest[0]), int(rest[1]), "book")
    elif step == "score":
        rl.score(family)
    else:
        raise SystemExit(__doc__)
