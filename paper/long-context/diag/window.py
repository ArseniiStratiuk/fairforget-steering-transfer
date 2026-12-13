"""Where does a model stop following the request? Same PL requests and book filler, no intervention."""

import sys

sys.path.insert(0, ".")
import run_long_context as r
from steering_transfer.language_models import load_language_model

name = sys.argv[1]
c = r.family_configuration("pllum")
spec = c["models"][name]
records = r.requests("pllum").query('language == "pl"').head(3)
with load_language_model(name, spec["revision"], spec["checkpoint"]) as model:
    model.render_prompt = lambda m: model.tokenizer.apply_chat_template(
        m, tokenize=False, add_generation_prompt=True
    )
    for level in [32768, 65536, 129024]:
        filler, _ = r.load_filler("pllum", level, "book", "pl")
        for row in records.itertuples():
            decoding = r.ChunkedGreedyDecoding(200, prefill_chunk_size=r.PREFILL_CHUNK)
            out = r.generate_batch(
                model, [r.conversation(filler, row.prompt, None)], decoding
            )[0]
            print(
                "DIAG",
                name,
                level,
                row.label,
                out["output_tokens"],
                repr(out["response"][:160]),
                flush=True,
            )
