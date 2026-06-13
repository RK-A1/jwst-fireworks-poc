# Can a hosted AI model beat my custom image classifier?

**A weekend experiment, run the way a Solutions Architect scopes a customer proof-of-concept.**

I have a small system that sorts James Webb Space Telescope photos into categories
— *nebula*, *galaxy*, *star*, *telescope hardware*, and so on. Today that sorting
is done by a model I trained myself, which gets it right **82.4%** of the time.

Training and maintaining my own model is work: it needs labeled examples, a
training step, and a GPU. A *hosted* model — one I just call over the internet,
no training required — would be far simpler to run. So I asked a concrete
question, the kind a customer brings to [Fireworks AI](https://fireworks.ai):

> **Can a ready-made vision AI on Fireworks sort these photos as well as my own
> model — and what would it cost and how fast would it be?**

This repo is the answer, end to end, built in a weekend with
[Claude Code](https://claude.com/claude-code). Total cost to run the whole
experiment: **under $1.**

---

## The short version

**Out of the box, the hosted AI did *not* beat my model — it got about 50% right
versus my 82%.** But the *why* is the interesting part, and it points to a clear
next step.

The hosted model is excellent at recognizing obviously photogenic things (it
nailed every nebula). It falls apart on the categories that depend on *my
project's specific rules* — like telling a photo of the telescope *hardware*
apart from a photo *taken by* the telescope. It was never taught those rules.

And here's the part a customer needs to hear: **the model said it was ~95% sure
of every answer — including the ones it got wrong.** You can't safely automate a
process when the AI is just as confident about its mistakes as its correct
answers.

Below is the whole story: what I measured, what it means, and what I'd do next.

---

## What "good" looks like (set before I started)

| Question | How I measured it |
|---|---|
| **Quality** — is it accurate? | % of 200 test photos sorted correctly |
| **Cost** — what does it cost to run? | dollars per 1,000 photos |
| **Speed** — how fast per photo? | typical and worst-case response time |
| **Trust** — does it know when it's unsure? | does its confidence go *down* when it's wrong? |

I held out the same **200 photos** as a test set and judged every model on those
exact same photos, so the comparison is fair.

---

## Result 1 — Quality vs. cost, at a glance

![Accuracy versus cost per 1,000 images](results/scatter.png)

*Each dot is a model. Up = more accurate. Left = cheaper to run (note the cost
axis is compressed). My own model (**ResNet50**, the red star, top-left) is both
the most accurate **and** essentially free to run. The two hosted AI models
(blue/orange, lower-right) cost real money per call and are ~30 points less
accurate.*

| Model | What it is | Accuracy | Cost / 1,000 photos | Speed (typical / worst) |
|---|---|--:|--:|--:|
| `kimi-k2p6` | hosted AI, "reasoning" version | 50.0% | $2.37 | 11 s / 33 s |
| `kimi-k2p5` | hosted AI, standard version | 47.5% | $1.07 | 2 s / 5 s |
| **My ResNet50** | the model I trained | **82.4%** | ~$0 | instant |
| Gemma (older try) | a model I ran on my laptop before | 28.6% | ~$0 | — |

One immediate, useful finding: the fancier **"reasoning" version cost more than
twice as much and was ~5× slower, for only 2.5 points more accuracy.** For
sorting photos at scale, that trade isn't worth it — exactly the kind of call an
SA makes for a customer.

---

## Result 2 — *Where* it's strong and weak

![Per-category accuracy](results/per_class.png)

*The hosted AI is great at the visually distinctive categories (green) and poor
at the ones that need project-specific knowledge (red). "Observatory /
engineering" (photos of the telescope itself, people, hardware) and "star"
(which in these images look like faint dots) are where it breaks down — not
because it can't see, but because it doesn't know **my** labeling rules.*

This matters because it tells you the fix. The model isn't broken; it's
*untrained for this specific job*. That's precisely what "fine-tuning" — teaching
a hosted model your examples — is designed to solve.

---

## Result 3 — It's confidently wrong (the trust problem)

![Example predictions, right and wrong, all high-confidence](results/examples.png)

*Three real test photos. Left: a nebula it correctly identified (98% sure —
great). Middle: telescope-captured imagery it mislabeled as a "deep field" (98%
sure — wrong). Right: a knitted model of the telescope that it shrugged off as
"unclassified" (95% sure — also not what the label says).*

The model reports roughly the same sky-high confidence whether it's right or
wrong. So you can't use its confidence to decide which answers to trust or send
to a human — the single biggest blocker to automating a workflow with it. (In a
production setup, you'd catch this with evaluation tooling that scores answers
against known-correct labels — this repo supports streaming results to
[Langfuse](https://langfuse.com) for exactly that, optionally.)

---

## My recommendation

**For this job, as-is: keep my own model.** The hosted AI is ~30 points less
accurate, costs money per photo, and can't flag its own mistakes. None of the
four success criteria are met out of the box.

**But that's not the end of the story** — and this is the part I'd actually bring
back to a customer. The model's mistakes are *systematic and teachable*: it
keeps confusing the same project-specific categories. Fireworks lets you
**fine-tune** a hosted model on your own examples (and serve it without managing
a server). If fine-tuning closes even half the gap, then "just call an API"
beats "maintain your own training pipeline" — a real, defensible win, with the
bonus that the AI can *explain* its answers (mine can't).

So the honest readout: **not a fit today, a likely fit after fine-tuning.** I
scoped that next step with real numbers instead of hand-waving:

---

## What I'd do next (with real costs)

1. **Fine-tune a hosted model on my training photos.** I already built and
   uploaded the training set to Fireworks ([`src/build_ft_dataset.py`](src/build_ft_dataset.py)) —
   it's validated and ready. The one gotcha worth flagging: **training on images
   is billed by a token count that's ~40× higher than I first estimated**
   (images are "expensive" to the training system), so one training pass on this
   data costs about **$11.57**, not pennies. Knowing that *before* you commit
   budget is exactly the kind of thing an SA surfaces. (Details in
   [NOTES.md](NOTES.md).)
2. **Try "reinforcement fine-tuning" (RFT).** Fireworks suggests it when you have
   under ~1,000 clearly-labeled examples — and I have exactly **979**. Good fit.
3. **Fix the over-confidence**, so low-confidence photos can be routed to a human
   for review — what would make an automated pipeline trustworthy.

I stopped here deliberately: the comparison above is a complete, useful answer on
its own, and the fine-tune is a clear, costed follow-on rather than weekend
scope creep.

---

## Try it yourself

```bash
pip install -r requirements.txt
cp .env.example .env          # add your Fireworks API key

python scripts/download_images.py        # fetch the 200 test photos (public links)
python -m src.classify --model kimi-k2p5  # run the hosted AI on them
python -m src.evaluate                    # build the scorecard + charts
```

Everything is reproducible — the same 200-photo test set (fixed seed), the same
prompt for every model, pinned software versions. The cost claim is auditable:
the full experiment above cost **$0.69** of Fireworks usage.

<details>
<summary><b>What's in the repo</b> (for the technically curious)</summary>

| Path | What it does |
|---|---|
| [`data/manifest.csv`](data/manifest.csv) | 979 labeled photos + the frozen test split. The source of truth. |
| [`src/classify.py`](src/classify.py) | Sends each photo to Fireworks and records the prediction, confidence, latency, and token usage. Uses structured (JSON) output so answers are always clean. |
| [`src/evaluate.py`](src/evaluate.py) | Turns the raw predictions into the scorecard and the quality-vs-cost chart. |
| [`src/make_figures.py`](src/make_figures.py) | Builds the example-predictions and per-category charts above. |
| [`src/build_ft_dataset.py`](src/build_ft_dataset.py) | Prepares the training file for the fine-tuning next step (already run + uploaded). |
| [`NOTES.md`](NOTES.md) | Field notes — friction and surprises I hit on the platform, written the way I'd hand them to the product team. |

**Technical notes:** the models are accessed through Fireworks' OpenAI-compatible
API; images are downscaled to 1024px to bound cost; the reasoning model needs a
large output-token budget or it silently truncates (see NOTES.md). A row-normalized
confusion matrix is also generated for each model in `results/` if you want the
full per-class breakdown.

</details>

---

*Built in a weekend with Claude Code, driving the Fireworks API and CLI directly.
The hard part wasn't the code — it was the findings (in [NOTES.md](NOTES.md)):
the catalog of "serverless" models is narrower than it looks, reasoning models
silently fail at structured output, and image fine-tuning costs are
counter-intuitive. Discovering those, working around them, and writing them up in
two days is the point.*
