"""
On-demand deployment helper for the bake-off's non-serverless models
(Qwen2.5-VL). Deploys a model to a dedicated GPU, waits until READY, yields the
model string to query, and **always deletes the deployment afterward** — even on
error or Ctrl-C — so a forgotten deployment can't keep billing.

Design priority is cost-safety:
  * the deployment is created and torn down inside a try/finally context manager
  * deletion is verified (re-listed) and loudly logged
  * a hard guard requires FIREWORKS_ALLOW_ONDEMAND=1 so this never runs by accident

Driven via the Fireworks REST control plane (no firectl dependency).

Typical use (from a runner script):
    with ondemand_deployment("accounts/fireworks/models/qwen2p5-vl-32b-instruct",
                             accelerator="NVIDIA_H100_80GB") as model_str:
        # hit api.fireworks.ai chat/completions with model=model_str
        ...
    # deployment is deleted here, guaranteed
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

log = logging.getLogger("deploy")

CONTROL_PLANE = "https://api.fireworks.ai/v1"
READY_TIMEOUT_S = 600          # give up waiting for READY after 10 min
POLL_INTERVAL_S = 10
DEFAULT_ACCELERATOR = "NVIDIA_H100_80GB"


def _account_id(key: str) -> str:
    r = requests.get(f"{CONTROL_PLANE}/accounts",
                     headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return r.json()["accounts"][0]["name"].split("/", 1)[1]


@contextlib.contextmanager
def ondemand_deployment(model_id: str, accelerator: str = DEFAULT_ACCELERATOR,
                        accelerator_count: int = 1):
    """Context manager: create an on-demand deployment, yield the model string
    to query, and delete the deployment on exit (guaranteed)."""
    if os.getenv("FIREWORKS_ALLOW_ONDEMAND") != "1":
        sys.exit(
            "Refusing to create an on-demand (paid, GPU-by-the-hour) deployment.\n"
            "Set FIREWORKS_ALLOW_ONDEMAND=1 to authorize. This deploys a dedicated\n"
            "GPU and bills until deleted; this helper always deletes on exit, but\n"
            "the guard prevents accidental spend."
        )
    key = os.environ["FIREWORKS_API_KEY"]
    acct = _account_id(key)
    hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    base = f"{CONTROL_PLANE}/accounts/{acct}"

    log.warning("Creating on-demand deployment for %s on %s x%d (BILLED until "
                "deleted)...", model_id, accelerator, accelerator_count)
    body = {
        "baseModel": model_id,
        "acceleratorType": accelerator,
        "acceleratorCount": accelerator_count,
        "minReplicaCount": 1,
        "maxReplicaCount": 1,
    }
    r = requests.post(f"{base}/deployments", headers=hdr, json=body, timeout=60)
    r.raise_for_status()
    dep = r.json()
    dep_name = dep["name"]                       # accounts/<acct>/deployments/<id>
    dep_id = dep_name.split("/")[-1]
    log.warning("Deployment created: %s", dep_name)

    try:
        # poll until READY
        deadline = time.time() + READY_TIMEOUT_S
        state = dep.get("state", "UNKNOWN")
        while state != "DEPLOYMENT_STATE_READY" and time.time() < deadline:
            time.sleep(POLL_INTERVAL_S)
            g = requests.get(f"{base}/deployments/{dep_id}", headers=hdr, timeout=30)
            g.raise_for_status()
            state = g.json().get("state", "UNKNOWN")
            log.info("  deployment %s state=%s", dep_id, state)
        if state != "DEPLOYMENT_STATE_READY":
            raise TimeoutError(f"deployment {dep_id} not READY after "
                               f"{READY_TIMEOUT_S}s (state={state})")
        # query string: base model id pinned to this deployment
        model_str = f"{model_id}#{dep_name}"
        log.warning("Deployment READY. Query model string: %s", model_str)
        yield model_str
    finally:
        log.warning("Deleting deployment %s ...", dep_id)
        ok = False
        for attempt in range(1, 6):
            try:
                d = requests.delete(f"{base}/deployments/{dep_id}",
                                    headers=hdr, timeout=60)
                if d.status_code in (200, 204, 404):
                    ok = True
                    break
                log.warning("  delete attempt %d returned %d: %s",
                            attempt, d.status_code, d.text[:200])
            except Exception as exc:
                log.warning("  delete attempt %d error: %s", attempt, exc)
            time.sleep(5)
        # verify it's gone
        try:
            lst = requests.get(f"{base}/deployments", headers=hdr, timeout=30).json()
            still = [x["name"] for x in lst.get("deployments", [])
                     if x["name"].endswith(dep_id)]
            if still:
                log.error("!!! DEPLOYMENT %s STILL EXISTS — DELETE MANUALLY: %s",
                          dep_id, dep_name)
            else:
                log.warning("Confirmed deleted: no deployment %s remains.", dep_id)
        except Exception as exc:
            log.error("Could not verify deletion of %s (%s) — CHECK MANUALLY.",
                      dep_id, exc)
        if not ok:
            log.error("Deletion of %s may have failed — verify in the console.", dep_id)


def list_deployments() -> list[dict]:
    """Utility: list current deployments (for a safety check / cleanup)."""
    key = os.environ["FIREWORKS_API_KEY"]
    acct = _account_id(key)
    r = requests.get(f"{CONTROL_PLANE}/accounts/{acct}/deployments",
                     headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return r.json().get("deployments", [])


if __name__ == "__main__":
    # `python -m src.deploy` → list current deployments (safety check, no spend).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    deps = list_deployments()
    if not deps:
        print("No active deployments. (Nothing billing.)")
    else:
        print(f"{len(deps)} active deployment(s):")
        for d in deps:
            print(f"  {d['name']}  state={d.get('state')}  "
                  f"model={d.get('baseModel')}")
