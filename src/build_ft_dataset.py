"""
Build the supervised fine-tuning dataset for Qwen2.5-VL from the TRAIN split of
data/manifest.csv, in Fireworks' VLM JSONL format (OpenAI-compatible chat with
a base64 image in the user turn and the ground-truth label in the assistant
turn).

Crucially, the system + user turns are IDENTICAL to what src/classify.py sends
at inference time, and the assistant turn is the exact JSON the response schema
expects. So the model is trained on the same task shape it will be evaluated on
— the only new signal is the correct label.

    {"messages": [
       {"role": "system", "content": "<same SYSTEM_PROMPT>"},
       {"role": "user", "content": [
           {"type": "text", "text": "Classify this JWST image."},
           {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]},
       {"role": "assistant", "content": "{\"label\": \"galaxy\", \"confidence\": 1.0, ...}"}
    ]}

Usage:
    python -m src.build_ft_dataset                    # all train rows
    python -m src.build_ft_dataset --limit 50         # smoke (validate format)
    python -m src.build_ft_dataset --sample-per-class 60   # cap per-class for balance

Output: data/ft_train.jsonl  (gitignored; regenerable)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.classify import encode_image  # reuse the SAME downscale+encode  # noqa: E402
from src.config import SYSTEM_PROMPT, USER_PROMPT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("build_ft")

MANIFEST = REPO_ROOT / "data" / "manifest.csv"
IMAGES_DIR = REPO_ROOT / "data" / "images"
OUT = REPO_ROOT / "data" / "ft_train.jsonl"


def train_rows() -> list[dict]:
    with MANIFEST.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["is_test"] != "true"]
    rows.sort(key=lambda r: r["photo_id"])
    return rows


def assistant_target(label: str) -> str:
    # Train the model to emit exactly the inference schema, with full confidence
    # on the ground-truth label and a short canonical reasoning slot.
    return json.dumps({
        "label": label,
        "confidence": 1.0,
        "reasoning": f"This image is a {label}.",
    })


def make_example(row: dict) -> dict | None:
    img = IMAGES_DIR / f"{row['photo_id']}.jpg"
    if not img.exists():
        log.warning("missing image, skip: %s", row["photo_id"])
        return None
    b64 = encode_image(img)
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": USER_PROMPT},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]},
        {"role": "assistant", "content": assistant_target(row["canonical_label"])},
    ]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N train rows (smoke / format check)")
    ap.add_argument("--sample-per-class", type=int, default=None,
                    help="cap examples per canonical label (class balance / cost)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    rows = train_rows()

    if args.sample_per_class:
        by = defaultdict(list)
        for r in rows:
            by[r["canonical_label"]].append(r)
        rows = []
        for lbl, grp in by.items():
            rows.extend(grp[: args.sample_per_class])
        rows.sort(key=lambda r: r["photo_id"])

    if args.limit:
        rows = rows[: args.limit]

    n, skipped, bytes_out = 0, 0, 0
    with args.out.open("w") as fh:
        for r in rows:
            ex = make_example(r)
            if ex is None:
                skipped += 1
                continue
            line = json.dumps(ex)
            fh.write(line + "\n")
            bytes_out += len(line) + 1
            n += 1
            if n % 50 == 0:
                log.info("  wrote %d examples...", n)

    from collections import Counter
    dist = Counter(r["canonical_label"] for r in rows)
    log.info("wrote %d examples (%d skipped) -> %s  [%.1f MB]",
             n, skipped, args.out, bytes_out / 1e6)
    log.info("class distribution: %s", dict(dist.most_common()))
    if n < 3:
        log.error("Fireworks requires >= 3 examples; only %d written.", n)


if __name__ == "__main__":
    main()
