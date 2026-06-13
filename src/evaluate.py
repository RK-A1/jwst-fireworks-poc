"""
Score every results/*.jsonl bake-off run against ground truth and emit the
headline artifacts:

    results/leaderboard.md    human-readable table (embedded in the README)
    results/leaderboard.csv   same data, machine-readable
    results/scatter.png       quality (accuracy) vs cost ($/1k images) — the POC
    results/confusion_<slug>.png   confusion matrix for the best model

Metrics per model: accuracy, weighted F1, mean stated confidence, confidence
calibration error (|mean_conf - accuracy|), latency p50/p95, total tokens, and
$ / 1,000 images (tokens × the model's serverless tier price). Baselines
(ResNet50, old Gemma) are folded in for the scatter.

Usage:
    python -m src.evaluate                 # score everything in results/
    python -m src.evaluate --slug kimi-k2p5
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.config import BASELINES, MODELS  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pctl(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def score_run(slug: str, rows: list[dict]) -> dict:
    y_true = [r["canonical_label"] for r in rows]
    y_pred = [r["label"] for r in rows]
    conf = [float(r.get("confidence", 0.0) or 0.0) for r in rows]
    lat = [r["latency_ms"] for r in rows if "latency_ms" in r]
    in_tok = sum(r.get("input_tokens", 0) for r in rows)
    out_tok = sum(r.get("output_tokens", 0) for r in rows)
    n = len(rows)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mean_conf = stats.fmean(conf) if conf else 0.0

    spec = MODELS.get(slug)
    price = spec.price_per_1m if spec else 0.0
    tokens_per_img = (in_tok + out_tok) / n if n else 0.0
    cost_per_1k = tokens_per_img * 1000 * price / 1_000_000

    return {
        "slug": slug,
        "kind": "fireworks",
        "serving": "serverless",  # all bake-off models run on the shared endpoint
        "n": n,
        "accuracy": acc,
        "f1": f1,
        "mean_confidence": mean_conf,
        "calibration_error": abs(mean_conf - acc),
        "latency_p50_ms": pctl([float(x) for x in lat], 0.50),
        "latency_p95_ms": pctl([float(x) for x in lat], 0.95),
        "total_tokens": in_tok + out_tok,
        "tokens_per_image": tokens_per_img,
        "price_per_1m": price,
        "cost_per_1k_images": cost_per_1k,
    }


def write_leaderboard(scored: list[dict]) -> None:
    # Order Fireworks runs by accuracy desc; baselines appended for context.
    fw = sorted([s for s in scored if s["kind"] == "fireworks"],
                key=lambda s: s["accuracy"], reverse=True)

    cols = ["model", "serving", "n", "accuracy", "weighted_f1", "mean_conf",
            "calib_err", "p50_ms", "p95_ms", "$/1k_imgs"]
    csv_path = RESULTS_DIR / "leaderboard.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for s in fw:
            w.writerow([s["slug"], s["serving"], s["n"],
                        f"{s['accuracy']:.3f}", f"{s['f1']:.3f}",
                        f"{s['mean_confidence']:.3f}", f"{s['calibration_error']:.3f}",
                        f"{s['latency_p50_ms']:.0f}", f"{s['latency_p95_ms']:.0f}",
                        f"{s['cost_per_1k_images']:.4f}"])

    # Markdown table, with the ResNet baseline as a reference row.
    base = BASELINES["resnet50-finetune"]
    lines = [
        "| Model | Serving | Acc | Wgt F1 | Mean conf | Calib err | p50 ms | p95 ms | $/1k imgs |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s in fw:
        beat = " 🏆" if s["accuracy"] >= base["accuracy"] else ""
        lines.append(
            f"| `{s['slug']}`{beat} | {s['serving']} | {s['accuracy']:.1%} | "
            f"{s['f1']:.1%} | {s['mean_confidence']:.0%} | {s['calibration_error']:.1%} | "
            f"{s['latency_p50_ms']:.0f} | {s['latency_p95_ms']:.0f} | "
            f"${s['cost_per_1k_images']:.3f} |"
        )
    lines.append(
        f"| **ResNet50 (baseline)** | local GPU | **{base['accuracy']:.1%}** | "
        f"{base['f1']:.1%} | — | — | — | — | $0.000 |"
    )
    md_path = RESULTS_DIR / "leaderboard.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {md_path}\nwrote {csv_path}\n")
    print("\n".join(lines))


def plot_scatter(scored: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5))
    base_acc = BASELINES["resnet50-finetune"]["accuracy"]
    ax.axhline(base_acc, ls="--", c="#888", lw=1)
    ax.text(0.011, base_acc + 0.01, f"ResNet50 baseline ({base_acc:.0%})",
            color="#666", fontsize=9)

    for s in sorted(scored, key=lambda s: s["cost_per_1k_images"]):
        x = max(s["cost_per_1k_images"], 0.01)  # floor for log axis
        ax.scatter(x, s["accuracy"], s=90, zorder=3)
        ax.annotate(s["slug"], (x, s["accuracy"]),
                    textcoords="offset points", xytext=(7, 4), fontsize=9)

    # baselines as distinct markers at nominal near-zero cost
    for key in ("resnet50-finetune", "gemma-local"):
        b = BASELINES[key]
        ax.scatter(0.011, b["accuracy"], marker="*", s=180, c="#d62728", zorder=4)
        ax.annotate(b["label"], (0.011, b["accuracy"]),
                    textcoords="offset points", xytext=(7, -10), fontsize=9,
                    color="#d62728")

    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1,000 images (USD, log scale)")
    ax.set_ylabel("Accuracy on 200-image held-out test set")
    ax.set_title("JWST classification: quality vs cost on Fireworks")
    ax.set_ylim(0, 1)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    out = RESULTS_DIR / "scatter.png"
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


def plot_confusion(slug: str, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    labels = sorted({r["canonical_label"] for r in rows} | {r["label"] for r in rows})
    y_true = [r["canonical_label"] for r in rows]
    y_pred = [r["label"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, normalize="true",
        xticks_rotation="vertical", values_format=".2f", ax=ax, colorbar=False,
    )
    ax.set_title(f"Row-normalized confusion — {slug}")
    fig.tight_layout()
    out = RESULTS_DIR / f"confusion_{slug}.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", help="score only this run (default: all)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    paths = ([RESULTS_DIR / f"{args.slug}.jsonl"] if args.slug
             else sorted(RESULTS_DIR.glob("*.jsonl")))
    paths = [p for p in paths if p.exists()]
    if not paths:
        sys.exit("no results/*.jsonl found — run src.classify first")

    scored, runs = [], {}
    for p in paths:
        rows = load_rows(p)
        if not rows:
            continue
        s = score_run(p.stem, rows)
        scored.append(s)
        runs[p.stem] = rows

    write_leaderboard(scored)
    if not args.no_plots:
        plot_scatter(scored)
        best = max(scored, key=lambda s: s["accuracy"])
        plot_confusion(best["slug"], runs[best["slug"]])


if __name__ == "__main__":
    main()
