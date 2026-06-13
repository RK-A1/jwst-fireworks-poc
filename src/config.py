"""
Shared configuration for the JWST × Fireworks bake-off: canonical labels, the
classification prompt + JSON schema, and the model registry (IDs + serverless
prices used for the cost column).

Prompt and labels are ported from the upstream JWST-langfuse pipeline
(include/vlm_classify.py) so the comparison is apples-to-apples with the
ResNet baseline that was trained on the same label set.
"""

from __future__ import annotations

# The 13 canonical categories. Ported verbatim from JWST-langfuse so predictions
# line up 1:1 with the ground-truth canonical_label in data/manifest.csv.
LABELS: list[str] = [
    "galaxy", "galaxy cluster", "nebula", "star", "star cluster",
    "solar system", "exoplanet", "protostellar disk", "deep field",
    "cosmology", "black hole", "observatory / engineering", "unclassified",
]

SYSTEM_PROMPT = (
    "You are an expert astrophysicist classifying images from the James Webb "
    "Space Telescope. Classify the image into exactly ONE of the canonical "
    "categories.\n\n"
    "Use 'observatory / engineering' for images of the telescope itself, "
    "mirrors, launch hardware, or NASA personnel. Use 'unclassified' only if "
    "you truly cannot determine the subject (e.g. a diagram, a logo, or a "
    "photo of people holding a model).\n\n"
    "Respond ONLY with the JSON object the schema requires — no preamble, no "
    "explanation outside the JSON."
)

USER_PROMPT = "Classify this JWST image."

# JSON schema for response_format. Fireworks enforces this during generation
# (confirmed working on kimi-k2p5). Mirrors the tool schema from the Ollama
# version, minus the tool-call envelope.
RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "jwst_classification",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": LABELS},
                "confidence": {
                    "type": "number",
                    "description": "Calibrated 0-1 confidence in the label.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "One concise sentence on why this label fits.",
                },
            },
            "required": ["label", "confidence", "reasoning"],
        },
    },
}

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"


class ModelSpec:
    """A model in the bake-off and how to price it.

    price_per_1m: USD per 1M tokens. Fireworks bills input==output for the
    size-tiered serverless models, so a single number is exact. Kimi VL sits in
    the >16B tier at $0.90/1M.
    max_tokens: reasoning models emit a long chain-of-thought before the
    structured answer; too small a budget truncates them mid-thought (no JSON
    ever appears), so they need generous headroom. See NOTES.md #4.
    """

    def __init__(self, slug: str, model_id: str, price_per_1m: float,
                 max_tokens: int = 1024):
        self.slug = slug
        self.model_id = model_id
        self.price_per_1m = price_per_1m
        self.max_tokens = max_tokens


# The vision models that are actually deployable serverless today (probed live
# 2026-06-13). Kimi VL is the only family on the shared serverless endpoint —
# every Qwen-VL / Llama-Vision id returns 404 "not deployed". See NOTES.md #1.
MODELS: dict[str, ModelSpec] = {
    "kimi-k2p5": ModelSpec(
        "kimi-k2p5", "accounts/fireworks/models/kimi-k2p5", price_per_1m=0.90,
    ),
    "kimi-k2p6": ModelSpec(
        "kimi-k2p6", "accounts/fireworks/models/kimi-k2p6", price_per_1m=0.90,
        max_tokens=8192,  # reasoning-heavy; needs the headroom
    ),
}

# Baselines for the scatter plot (not run through Fireworks; from JWST-langfuse).
# ResNet50 fine-tune: real number from training_runs (2026-04-15).
# Gemma: the old local Ollama VLM baseline. Cost ~$0 (local) but plotted at a
# nominal tiny x so it appears on the log axis.
BASELINES = {
    "resnet50-finetune": {"accuracy": 0.824, "f1": 0.822, "cost_per_1k": 0.0,
                          "kind": "baseline", "label": "ResNet50 (fine-tuned)"},
    "gemma-local": {"accuracy": 0.286, "f1": None, "cost_per_1k": 0.0,
                    "kind": "baseline", "label": "Gemma (local, old)"},
}
