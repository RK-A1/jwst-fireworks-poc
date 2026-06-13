"""
Classify JWST test-set images with a Fireworks-hosted vision model and write
one JSONL row per image to results/{slug}.jsonl.

Reads ground truth from data/manifest.csv, images from data/images/. Uses the
OpenAI-compatible Fireworks endpoint with response_format=json_schema for
structured output. Async with bounded concurrency. Resumable: rows already in
the output file are skipped.

Tracing is OPTIONAL: if LANGFUSE_* env vars are set, every call is wrapped in
@observe; otherwise it's a no-op and only a FIREWORKS_API_KEY is needed.

Usage:
    python -m src.classify --model kimi-k2p5                 # full test set
    python -m src.classify --model kimi-k2p5 --limit 5       # smoke test
    python -m src.classify --model kimi-k2p6 --split test    # (default split)
    python -m src.classify --model-id accounts/fireworks/models/... --slug myrun

Requires: openai, python-dotenv, pillow  (langfuse optional)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.config import (  # noqa: E402
    FIREWORKS_BASE_URL, MODELS, RESPONSE_SCHEMA, SYSTEM_PROMPT, USER_PROMPT,
)

load_dotenv(REPO_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("classify")

MANIFEST = REPO_ROOT / "data" / "manifest.csv"
IMAGES_DIR = REPO_ROOT / "data" / "images"
RESULTS_DIR = REPO_ROOT / "results"

MAX_SIDE = 1024          # downscale longest side to bound input tokens/cost
JPEG_QUALITY = 90
DEFAULT_MAX_TOKENS = 1024  # non-reasoning default; reasoning models override (see config)
DEFAULT_CONCURRENCY = 6


# ---------------------------------------------------------------------------
# Optional Langfuse: real @observe if configured, otherwise a pass-through.
# ---------------------------------------------------------------------------
def _make_observe():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        def _noop(*_a, **_k):
            def deco(fn):
                return fn
            return deco
        return _noop, None
    try:
        from langfuse import observe, get_client
        return observe, get_client()
    except Exception as exc:  # pragma: no cover - import/version guard
        log.warning("Langfuse configured but unavailable (%s); tracing off.", exc)
        def _noop(*_a, **_k):
            def deco(fn):
                return fn
            return deco
        return _noop, None


observe, _lf_client = _make_observe()
TRACING = _lf_client is not None


# ---------------------------------------------------------------------------
# Image + parsing helpers
# ---------------------------------------------------------------------------
def encode_image(path: Path) -> str:
    """Downscale (longest side -> MAX_SIDE) and return a base64 JPEG string."""
    Image.MAX_IMAGE_PIXELS = None  # JWST images exceed the decompression-bomb cap
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = MAX_SIDE / max(w, h)
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode()


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_response(content: str) -> dict:
    """Extract {label, confidence, reasoning} from a model response.

    Tolerant of reasoning models that wrap or prefix the JSON (e.g. <think>...).
    Falls back to the first {...} block; raises if nothing parseable.
    """
    content = (content or "").strip()
    try:
        return json.loads(content)
    except Exception:
        pass
    # strip common reasoning wrappers, then grab the last {...} block
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    matches = _JSON_RE.findall(cleaned)
    for blob in reversed(matches):  # the answer is usually the last JSON object
        try:
            return json.loads(blob)
        except Exception:
            continue
    raise ValueError(f"no JSON object in response: {content[:200]!r}")


# ---------------------------------------------------------------------------
# Manifest / IO
# ---------------------------------------------------------------------------
def load_split(split: str, limit: int | None) -> list[dict]:
    import csv
    rows = []
    with MANIFEST.open(newline="") as fh:
        for r in csv.DictReader(fh):
            is_test = r["is_test"] == "true"
            if split == "test" and not is_test:
                continue
            if split == "train" and is_test:
                continue
            rows.append(r)
    rows.sort(key=lambda r: r["photo_id"])  # deterministic order
    return rows[:limit] if limit else rows


def already_done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open() as fh:
        for line in fh:
            try:
                done.add(json.loads(line)["photo_id"])
            except Exception:
                continue
    return done


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
@observe(as_type="generation", name="vlm-classify")
async def _call_model(client, model_id: str, photo_id: str, b64: str,
                      max_tokens: int) -> dict:
    t0 = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ],
        response_format=RESPONSE_SCHEMA,
        max_tokens=max_tokens,
        temperature=0,
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    content = resp.choices[0].message.content
    usage = resp.usage
    parsed = parse_response(content)
    out = {
        "label": parsed.get("label", "unclassified"),
        "confidence": float(parsed.get("confidence", 0.0) or 0.0),
        "reasoning": parsed.get("reasoning", ""),
        "latency_ms": latency_ms,
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
    }
    if TRACING:
        try:
            _lf_client.update_current_generation(
                input={"photo_id": photo_id, "prompt": USER_PROMPT},
                output={k: out[k] for k in ("label", "confidence", "reasoning")},
                model=model_id,
                usage_details={"input": out["input_tokens"],
                               "output": out["output_tokens"]},
                metadata={"photo_id": photo_id, "latency_ms": latency_ms},
            )
            out["langfuse_trace_id"] = _lf_client.get_current_trace_id()
        except Exception as exc:  # pragma: no cover
            log.debug("langfuse update failed: %s", exc)
    return out


async def _process(client, model_id, row, sem, max_tokens) -> dict | None:
    photo_id = row["photo_id"]
    img = IMAGES_DIR / f"{photo_id}.jpg"
    if not img.exists():
        log.warning("missing image, skipping: %s", photo_id)
        return None
    async with sem:
        for attempt in range(1, 4):
            try:
                b64 = encode_image(img)
                res = await _call_model(client, model_id, photo_id, b64, max_tokens)
                return {"photo_id": photo_id,
                        "canonical_label": row["canonical_label"], **res}
            except Exception as exc:
                if attempt == 3:
                    log.warning("FAILED %s after 3 tries: %s", photo_id, exc)
                    return None
                await asyncio.sleep(2.0 ** attempt)
    return None


async def run(model_id: str, slug: str, split: str, limit: int | None,
              concurrency: int, max_tokens: int) -> Path:
    from openai import AsyncOpenAI

    api_key = os.getenv("FIREWORKS_API_KEY")
    if not api_key:
        sys.exit("FIREWORKS_API_KEY not set (see .env / .env.example)")

    rows = load_split(split, limit)
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{slug}.jsonl"
    done = already_done(out_path)
    todo = [r for r in rows if r["photo_id"] not in done]

    log.info("model=%s  split=%s  total=%d  done=%d  todo=%d  tracing=%s",
             model_id, split, len(rows), len(done), len(todo), TRACING)
    if not todo:
        log.info("nothing to do; %s already complete", out_path.name)
        return out_path

    client = AsyncOpenAI(base_url=FIREWORKS_BASE_URL, api_key=api_key)
    sem = asyncio.Semaphore(concurrency)
    tasks = [_process(client, model_id, r, sem, max_tokens) for r in todo]

    n_ok = 0
    with out_path.open("a") as fh:
        for i, coro in enumerate(asyncio.as_completed(tasks), start=1):
            res = await coro
            if res is not None:
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                n_ok += 1
            if i % 10 == 0 or i == len(tasks):
                log.info("progress %d/%d (ok=%d)", i, len(tasks), n_ok)

    if TRACING:
        try:
            _lf_client.flush()
        except Exception:
            pass
    await client.close()
    log.info("wrote %d rows -> %s", n_ok, out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", choices=list(MODELS), help="registered model slug")
    g.add_argument("--model-id", help="raw Fireworks model id (use with --slug)")
    ap.add_argument("--slug", help="output filename stem (defaults to --model)")
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--limit", type=int, default=None, help="first N rows (smoke)")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="override per-model max_tokens")
    args = ap.parse_args()

    if args.model:
        spec = MODELS[args.model]
        model_id, slug = spec.model_id, args.slug or spec.slug
        max_tokens = args.max_tokens or spec.max_tokens
    else:
        if not args.slug:
            ap.error("--slug is required with --model-id")
        model_id, slug = args.model_id, args.slug
        max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS

    asyncio.run(run(model_id, slug, args.split, args.limit, args.concurrency,
                    max_tokens))


if __name__ == "__main__":
    main()
