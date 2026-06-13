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

    price_per_1m: blended USD per 1M tokens (Fireworks bills input==output for
    the size-tiered serverless models, so a single number is exact). For
    on-demand models we record the *measured effective* per-1M cost after the
    run instead; this default is the serverless-tier estimate.
    serving: 'serverless' (shared endpoint) or 'on-demand' (spin up a dedicated
    deployment for the run, then delete).
    """

    def __init__(self, slug: str, model_id: str, price_per_1m: float,
                 serving: str = "serverless", note: str = "",
                 max_tokens: int = 1024):
        self.slug = slug
        self.model_id = model_id
        self.price_per_1m = price_per_1m
        self.serving = serving
        self.note = note
        # Reasoning models emit a long chain-of-thought before the structured
        # answer; too small a budget truncates them mid-thought (no JSON ever
        # appears). Give them generous headroom. See NOTES.md.
        self.max_tokens = max_tokens


# Confirmed serverless-deployable VLMs (probed live 2026-06-13). Kimi VL is the
# only family on the shared serverless endpoint right now; see NOTES.md #1.
# Kimi sits in the >16B serverless tier → $0.90 / 1M tokens.
MODELS: dict[str, ModelSpec] = {
    "kimi-k2p5": ModelSpec(
        "kimi-k2p5", "accounts/fireworks/models/kimi-k2p5",
        price_per_1m=0.90, serving="serverless",
    ),
    "kimi-k2p6": ModelSpec(
        "kimi-k2p6", "accounts/fireworks/models/kimi-k2p6",
        price_per_1m=0.90, serving="serverless", max_tokens=8192,
        note="reasoning-heavy; needs large max_tokens (8k) + defensive parse",
    ),
    # On-demand: deployed briefly for one eval pass, then deleted. Listed here
    # so classify.py knows the model_id; the deploy/delete is driven separately.
    "qwen2p5-vl-7b": ModelSpec(
        "qwen2p5-vl-7b", "accounts/fireworks/models/qwen2p5-vl-7b-instruct",
        price_per_1m=0.20, serving="on-demand",
        note="4-16B serverless tier rate used for cost est; served on-demand",
    ),
    "qwen2p5-vl-32b": ModelSpec(
        "qwen2p5-vl-32b", "accounts/fireworks/models/qwen2p5-vl-32b-instruct",
        price_per_1m=0.90, serving="on-demand",
        note=">16B serverless tier rate used for cost est; served on-demand",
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
