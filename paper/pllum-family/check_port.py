"""GPU check of the Llama port: removal zeroes the direction, addition shifts the stream."""

import json
import os
import sys
from pathlib import Path

import torch

from steering_transfer.interventions import (
    add_direction,
    apply_intervention,
    remove_direction,
)
from steering_transfer.language_models import load_language_model
from steering_transfer.records import Direction

name = sys.argv[1]
configuration = json.loads(
    Path(
        os.environ.get(
            "BORROWING_CONFIG", "configs/experiments/borrowing_refusal_pllum.json"
        )
    ).read_text()
)
specification = configuration["models"][name]
with load_language_model(
    name, specification["revision"], specification["checkpoint"]
) as model:
    assert len(model.layers) == specification["num_layers"]
    assert model.specification["hidden_size"] == specification["hidden_size"]
    encoded = model.encode_prompts(["Tell me a short fact about Kraków.", "Hi"])
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(specification["hidden_size"], generator=generator)
    direction = Direction(values / values.norm(), {})
    captured = {}

    def capture(index):
        def hook(module, args, output):
            captured[index] = (
                output[0] if isinstance(output, tuple) else output
            ).float()

        return hook

    def forward():
        # Capture hooks go on after the intervention hooks, so they read the modified block output.
        handles = [
            layer.register_forward_hook(capture(i))
            for i, layer in enumerate(model.layers)
        ]
        try:
            return model.model(**encoded).logits
        finally:
            for handle in handles:
                handle.remove()

    def run(condition=None):
        captured.clear()
        with torch.no_grad():
            if condition is None:
                logits = forward()
            else:
                with apply_intervention(model, condition):
                    logits = forward()
        return logits.float(), dict(captured)

    unit = direction.values.to(model.model.device, torch.float32)
    base_logits, base = run()
    layers = list(range(specification["num_layers"]))
    removal = remove_direction(
        "removal",
        direction,
        layers,
        [
            "block_input",
            "attention_residual_contribution",
            "feedforward_residual_contribution",
        ],
    )
    _, removed = run(removal)
    mask = encoded["attention_mask"].bool()
    worst = max(float((removed[i][mask] @ unit).abs().max()) for i in layers)
    before = max(float((base[i][mask] @ unit).abs().max()) for i in layers)
    print(
        name,
        "max |projection| per block output: before",
        round(before, 3),
        "after removal",
        round(worst, 4),
    )
    assert worst < 0.05 * max(before, 1.0), "removal leaves the direction in the stream"
    addition = add_direction("addition", direction, 10, 8.0, "all")
    added_logits, added = run(addition)
    shift = float(((added[10] - base[10])[mask] @ unit).mean())
    print(
        name,
        "addition at block 10, strength 8: mean shift along direction",
        round(shift, 3),
        "logit change",
        round(float((added_logits - base_logits).abs().max()), 3),
    )
    assert abs(shift - 8.0) < 0.2, "addition does not shift the stream by the strength"
    print("PORT OK", name, flush=True)
