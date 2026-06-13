# Can a hosted open VLM on Fireworks beat my image classifier?

A weekend proof-of-concept: I took an existing image classifier I'd trained for
James Webb Space Telescope photo categorization (a fine-tuned ResNet50 at
**82.4% accuracy**) and asked whether a hosted, serverless vision-language model
on [Fireworks AI](https://fireworks.ai) could beat it on **quality, cost, and
latency** — the way a Solutions Architect would scope and run a POC for a
customer.

> **TL;DR.** Off-the-shelf, a frontier VLM *doesn't* beat a small purpose-trained
> model on this domain task: the best serverless VLM scored **50%** vs the
> ResNet's **82.4%**, while reporting **95%+ confidence on every answer** —
> including the wrong half. The gap isn't visual capability; it's *domain label
> grounding*, which is exactly what fine-tuning addresses. The interesting SA
> question turned out not to be "does the VLM win?" but **"what does it take to
> make it win, and is that worth it versus the incumbent?"** This repo answers
> the first half end-to-end and scopes the second.
>
> Built in a weekend with [Claude Code](https://claude.com/claude-code) on
> Fireworks. Total inference spend: **under $1.** Iteration speed is part of the
> point.

---

## The problem

I run a small pipeline that ingests JWST photos from NASA's Flickr and labels
each into one of 13 categories (galaxy, nebula, star, *observatory /
engineering*, *unclassified*, …). My production classifier is a fine-tuned
ResNet50:

| Baseline | Accuracy | Weighted F1 |
|---|--:|--:|
| **ResNet50 (fine-tuned, IMAGENET1K_V2 → layer4 + head)** | **82.4%** | **82.2%** |

That model is cheap to run but a pain to maintain: it needs labeled data, a
training loop, a GPU, and it can't explain itself. A hosted VLM behind an API
would be far simpler operationally — *if* the quality holds. So the POC question:

> **Can a serverless VLM on Fireworks match 82.4% accuracy, and at what cost and
> latency per 1,000 images?**

### Success criteria (set before running)
- **Quality:** test-set accuracy and weighted F1 vs the 82.4% baseline.
- **Cost:** USD per 1,000 images, serverless per-token only — no hourly GPU.
- **Latency:** p50 / p95 per image.
- **Calibration:** does the model's stated confidence tell you when it's wrong?
  (You can't run an unattended pipeline if it's confidently wrong.)
- **Budget:** under $20, fully reproducible.

---

## Method

**Data.** A frozen, stratified **200-image test set** (seed 42), held out from the
979 labeled photos. Every model is judged on the *exact same* 200 images. The
dataset is fully reproducible from [`data/manifest.csv`](data/manifest.csv) —
public Flickr CDN URLs, no API key needed (see [Reproducing](#reproducing)).

**Models.** I probed the Fireworks library for vision models deployable
*serverless* (pay-per-token, no GPU to manage) and ran the two that qualified
today, against two reference points from the prior project:

| In the bake-off | Why |
|---|---|
| `kimi-k2p5` (Kimi VL, serverless) | general-purpose hosted VLM |
| `kimi-k2p6` (Kimi VL, serverless, reasoning) | newer, reasoning-heavy sibling |
| ResNet50 fine-tuned *(reference)* | the incumbent to beat |
| Gemma-3 local via Ollama *(reference)* | a prior local-VLM attempt |

**Harness.** Each image is downscaled to 1024px and sent to the Fireworks
OpenAI-compatible Chat Completions endpoint with a **JSON-schema structured
output** (`response_format`) forcing a clean `{label, confidence, reasoning}`.
Calls are async with bounded concurrency; results land in
[`results/*.jsonl`](results/); [`src/evaluate.py`](src/evaluate.py) scores them
against ground truth. The classification prompt is identical across models.
Tracing to [Langfuse](https://langfuse.com) is optional — it turns on if
`LANGFUSE_*` env vars are set and no-ops otherwise, so the repo reproduces with
just a Fireworks key.

---

## Results

![Quality vs cost per 1,000 images](results/scatter.png)

*One picture: accuracy (higher is better) against cost per 1,000 images (log
scale). The ResNet baseline sits top-left — high quality, effectively free to
run. Both serverless VLMs sit lower-right: real per-call cost, ~30 points of
accuracy behind.*

| Model | Serving | Accuracy | Weighted F1 | Mean confidence | Calibration error | p50 | p95 | $/1k images |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| `kimi-k2p6` | serverless | 50.0% | 49.8% | 97% | 47.3% | 11.1 s | 33.5 s | $2.37 |
| `kimi-k2p5` | serverless | 47.5% | 47.2% | 95% | 47.9% | 2.2 s | 4.9 s | $1.07 |
| **ResNet50** | local GPU | **82.4%** | **82.2%** | — | — | — | — | ~$0 |
| Gemma-3 (local) | local | 28.6% | — | — | — | — | — | ~$0 |

Three findings worth a customer's attention:

**1. Zero-shot, the VLM loses to the small trained model — by ~30 points.** This
isn't a capability failure in general; it's a *domain-convention* failure. The
VLM aces the photogenic classes (nebula **100%**, solar system **86%**) but
collapses where the labels encode project-specific rules it was never taught:

| True label | `kimi-k2p5` accuracy | What it does instead |
|---|--:|---|
| nebula | 100% | — |
| solar system | 86% | — |
| unclassified | 71% | — |
| galaxy cluster | 60% | — |
| galaxy | 48% | calls some "deep field" |
| exoplanet | 42% | calls some "unclassified" |
| **observatory / engineering** | **22%** | sees telescope hardware/people and says "galaxy"/"nebula" |
| **star** | **6%** | sees a diffraction-spike point source and says "unclassified" |

![Confusion matrix, kimi-k2p5](results/confusion_kimi-k2p5.png)

*Row-normalized confusion for `kimi-k2p5`. The damage is concentrated in
"observatory / engineering" and "star" — the two classes that depend on knowing
this project's labeling conventions, not on recognizing pretty astronomy.*

**2. The confidence score is unusable as-is.** Mean stated confidence is **95%**
whether the answer is right *or wrong* — a calibration error of ~48%. You cannot
build an unattended pipeline that routes low-confidence cases to review, because
the model is equally certain about its mistakes. This is precisely the failure
mode that trace-level evaluation (the optional Langfuse layer here) exists to
catch — you can't see it from the model's own confidence.

**3. The reasoning model isn't worth it for this task.** `kimi-k2p6` buys **+2.5
points of accuracy** for **2.2× the cost and ~5× the latency** (p95 33 s vs 5 s).
For a high-volume classification workload, that's the wrong trade — a clear
"don't pay for reasoning here" recommendation.

---

## Recommendation

**For *this* workload as-is: keep the ResNet.** A serverless VLM zero-shot is
~30 points less accurate, costs real money per call, and can't flag its own
errors. None of the success criteria are met out of the box.

**But that's the wrong place to stop**, because the gap is *learnable*. The VLM's
errors are systematic and domain-specific (observatory vs science image; when a
point source counts as a "star") — exactly what supervised fine-tuning fixes, and
exactly the case where an SA recommends **fine-tuning over prompt-engineering a
bigger model.** Fireworks fine-tunes the Qwen2.5-VL family with LoRA and serves
the result per-token. If a fine-tune closes even half the gap, the operational
simplicity of "an API instead of a training pipeline" becomes a real,
defensible win — and the explanations the VLM produces are a bonus the ResNet
can't offer.

So the honest readout is: **not a fit today, a likely fit after a fine-tune** —
and the next section scopes that with real numbers.

---

## Next steps (scoped, not hand-waved)

1. **LoRA SFT of Qwen2.5-VL-7B on the 779-image train split.** The dataset is
   already built and validated on Fireworks
   ([`src/build_ft_dataset.py`](src/build_ft_dataset.py) →
   `firectl dataset create`, 466 balanced examples, state `READY`). The one
   thing to budget for: **VLM training tokenizes images at ~50k tokens each**, so
   at `dataset_tokens × epochs × $0.50/1M` this dataset is **~$11.57/epoch** —
   the single biggest cost-scoping gotcha I hit (see [NOTES.md](NOTES.md) #5).
   Evaluate the tuned model on the same 200-image test set via a brief on-demand
   deployment ([`src/deploy.py`](src/deploy.py) deploys, evaluates, and
   guarantees teardown).
2. **Reinforcement fine-tuning (RFT) is the natural follow-on.** Fireworks'
   guidance suggests considering RFT when you have **under ~1,000 verifiable
   labels** — and this task has **exactly 979**, each with a checkable
   ground-truth label. Classification correctness is a clean reward signal.
3. **Fix calibration explicitly.** Train/prompt the model to spread its
   confidence so low-confidence images can be routed to human review — the thing
   that would make an unattended VLM pipeline trustworthy.

---

## Reproducing

```bash
pip install -r requirements.txt
cp .env.example .env        # add your FIREWORKS_API_KEY (Langfuse optional)

python scripts/download_images.py          # pulls the 200 test images (public URLs)
python -m src.classify --model kimi-k2p5    # classify the test set
python -m src.classify --model kimi-k2p6
python -m src.evaluate                      # -> results/leaderboard.{md,csv} + scatter.png
```

Everything is deterministic: frozen test split (seed 42), the same prompt per
model, pinned dependencies. The cost claim is auditable — sum the token columns
in `results/*.jsonl` × the serverless tier price; the full bake-off above cost
**$0.69**.

## What's here

| Path | What |
|---|---|
| [`data/manifest.csv`](data/manifest.csv) | 979 labeled photos; frozen test split. Source of truth. |
| [`src/classify.py`](src/classify.py) | Async Fireworks classifier; JSON-schema structured output; image downscale; resumable; optional Langfuse `@observe`. |
| [`src/evaluate.py`](src/evaluate.py) | Accuracy, weighted F1, calibration error, latency p50/p95, $/1k → leaderboard + scatter + confusion. |
| [`src/build_ft_dataset.py`](src/build_ft_dataset.py) | Exports the train split to Fireworks VLM fine-tuning JSONL (ready to run). |
| [`src/deploy.py`](src/deploy.py) | Cost-guarded on-demand deployment helper with guaranteed teardown. |
| [`NOTES.md`](NOTES.md) | Field notes — friction and product signal I hit building on the platform. |

---

## A note on how this was built

This was a weekend project, built with Claude Code driving the Fireworks CLI and
API directly. The parts that took real judgment weren't the code — they were the
*findings*: that the serverless catalog is narrower than the model library
suggests, that reasoning models silently truncate structured output without a big
token budget, and that VLM fine-tuning cost is image-token-dominated. Those are
in [NOTES.md](NOTES.md), written the way I'd hand them to a product team. Being
able to discover them, instrument around them, and write them up in a weekend is
the pitch.
