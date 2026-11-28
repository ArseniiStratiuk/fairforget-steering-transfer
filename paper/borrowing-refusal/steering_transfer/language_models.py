"""Native model rendering and explicit ownership of GPU checkpoints."""

import gc
import os
from pathlib import Path

from .result_storage import content_hash, find_project_root


def decoder_layers(model):
    """Decoder blocks of a Gemma 3 (multimodal wrapper) or Llama checkpoint."""
    inner = model.model
    return (
        inner.language_model.layers
        if hasattr(inner, "language_model")
        else inner.layers
    )


def residual_contributions(layer):
    """Modules whose outputs are added to the residual stream: (attention, feed-forward).

    Gemma 3 normalizes each branch before the residual sum, so the branch output is the
    post-norm output; Llama adds the attention and MLP outputs directly.
    """
    if hasattr(layer, "post_feedforward_layernorm"):
        return layer.post_attention_layernorm, layer.post_feedforward_layernorm
    return layer.self_attn, layer.mlp


class LanguageModel:
    def __init__(self, model, tokenizer, specification):
        self.model = model
        self.tokenizer = tokenizer
        self.specification = specification
        self.layers = decoder_layers(model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            # Llama tokenizers ship without a padding token; padded positions are masked.
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.closed = False

    def render_prompt(self, prompt):
        if self.closed:
            raise RuntimeError("Model is closed")
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def encode_prompts(self, prompts):
        rendered = [self.render_prompt(prompt) for prompt in prompts]
        return self.tokenizer(
            rendered,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
            # Mistral tokenizers return token type IDs, which decoder-only models reject.
            return_token_type_ids=False,
        ).to(self.model.device)

    def close(self):
        if self.closed:
            return
        self.layers = None
        self.model = None
        self.closed = True
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def load_language_model(
    model,
    revision,
    checkpoint,
    precision="bfloat16",
    device="cuda:0",
    attention_implementation="sdpa",
):
    import torch
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        Gemma3ForConditionalGeneration,
    )

    checkpoint = Path(checkpoint)
    remap = os.environ.get("CHECKPOINT_PREFIX_REMAP")
    if remap:
        source, target = remap.split("=", 1)
        if str(checkpoint).startswith(source):
            checkpoint = Path(target + str(checkpoint)[len(source) :])
    if not checkpoint.is_absolute():
        checkpoint = find_project_root() / checkpoint
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Verified checkpoint is required: {checkpoint}")
    if checkpoint.name != revision:
        raise ValueError("Checkpoint directory must be named with its pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError(
            "This loader requires a native instruction-model chat template"
        )
    model_type = AutoConfig.from_pretrained(
        checkpoint, local_files_only=True
    ).model_type
    model_class = (
        Gemma3ForConditionalGeneration
        if model_type == "gemma3"
        else AutoModelForCausalLM
    )
    loaded = model_class.from_pretrained(
        checkpoint,
        dtype=getattr(torch, precision),
        device_map={"": device},
        attn_implementation=attention_implementation,
        local_files_only=True,
    ).eval()
    specification = {
        "model": model,
        "revision": revision,
        "tokenizer_revision": revision,
        "template_hash": content_hash(tokenizer.chat_template),
        "precision": precision,
        "attention_implementation": attention_implementation,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "layers": len(decoder_layers(loaded)),
        "hidden_size": loaded.config.get_text_config().hidden_size,
    }
    return LanguageModel(loaded, tokenizer, specification)
