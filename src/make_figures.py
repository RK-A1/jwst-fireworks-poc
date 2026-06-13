"""
Build the two reader-friendly figures the README leans on:

    results/examples.png    a few real JWST images with the model's guess vs the
                            truth and its stated confidence — makes the
                            "confident even when wrong" story tangible.
    results/per_class.png   per-class accuracy bar chart for the cheaper model
                            (kimi-k2p5) — an at-a-glance "what it's good/bad at"
                            that's easier to read than a confusion matrix.

Usage:
    python -m src.make_figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

IMAGES_DIR = REPO_ROOT / "data" / "images"
RESULTS = REPO_ROOT / "results"
Image.MAX_IMAGE_PIXELS = None


def load(slug: str) -> dict[str, dict]:
    return {r["photo_id"]: r
            for r in map(json.loads, (RESULTS / f"{slug}.jsonl").open())}


def examples_panel(rows: dict[str, dict]) -> None:
    """Hand-picked: one correct, two confidently-wrong, to tell the story."""
    picks = [
        ("55119073511", "right"),    # nebula -> nebula, 98%
        ("52470999500", "wrong"),    # observatory -> deep field, 98%
        ("53560444080", "wrong"),    # star -> unclassified, 95%
    ]
    picks = [(pid, tag) for pid, tag in picks if pid in rows
             and (IMAGES_DIR / f"{pid}.jpg").exists()]

    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 4.8))
    if len(picks) == 1:
        axes = [axes]
    for ax, (pid, _) in zip(axes, picks):
        r = rows[pid]
        with Image.open(IMAGES_DIR / f"{pid}.jpg") as im:
            im = im.convert("RGB")
            im.thumbnail((480, 480))  # keep the README figure small
            ax.imshow(im)
        ax.axis("off")
        correct = r["label"] == r["canonical_label"]
        mark = "✓ correct" if correct else "✗ wrong"
        color = "#1a7f37" if correct else "#cf222e"
        ax.set_title(
            f"model: {r['label']}  ({r['confidence']:.0%} sure)\n"
            f"truth: {r['canonical_label']}\n{mark}",
            fontsize=11, color=color, pad=8,
        )
    fig.suptitle(
        "The model is ~95% confident either way — right or wrong",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "examples.png", dpi=85, bbox_inches="tight")
    print(f"wrote {RESULTS / 'examples.png'}")


def per_class_bars(rows: dict[str, dict]) -> None:
    by: dict[str, list[int]] = {}
    for r in rows.values():
        t = r["canonical_label"]
        by.setdefault(t, [0, 0])
        by[t][1] += 1
        if t == r["label"]:
            by[t][0] += 1
    items = sorted(by.items(), key=lambda kv: kv[1][0] / kv[1][1])
    labels = [f"{k}  (n={v[1]})" for k, v in items]
    accs = [v[0] / v[1] for _, v in items]
    colors = ["#cf222e" if a < 0.5 else "#bf8700" if a < 0.8 else "#1a7f37"
              for a in accs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, accs, color=colors)
    ax.axvline(0.824, ls="--", c="#555", lw=1)
    ax.text(0.824, len(labels) - 0.4, " ResNet 82%", fontsize=9, color="#555")
    for i, a in enumerate(accs):
        ax.text(a + 0.01, i, f"{a:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Accuracy")
    ax.set_title("Where the hosted VLM (kimi-k2p5) is strong vs weak, by category")
    fig.tight_layout()
    fig.savefig(RESULTS / "per_class.png", dpi=130)
    print(f"wrote {RESULTS / 'per_class.png'}")


def main() -> None:
    rows = load("kimi-k2p5")
    examples_panel(rows)
    per_class_bars(rows)


if __name__ == "__main__":
    main()
