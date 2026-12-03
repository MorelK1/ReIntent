"""Runs a BATCH of eval/benchmark scenarios through the llm+greedy hybrid
pipeline (see run_sample.py:run) -- one real LLM call per scenario
(intent_grounding_node), so this needs the same rate-limit retry handling
as eval/baselines/run_batch.py / eval/run_batch_full_graph.py (copied
verbatim -- a pure OpenRouter/network concern, unrelated to which decision
mechanism runs afterward). Written incrementally, one JSONL line per
scenario, so a crash or rate-limit partway through doesn't lose what
already ran.

No metric is computed here -- a later, separate scoring script compares
each record's prediction against its ground_truth (already captured in
the record).

A `limit` well under the full 500 is a biased subset, not a representative
one (scenarios.json isn't shuffled).

Usage (from the project root):
    venv/bin/python3 eval/baselines/llm_greedy/run_batch.py \\
        [N] [--delay SECONDS] [--model MODEL] [--prompt-strategy STRATEGY]
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import openai  # noqa: E402

from run_sample import run  # noqa: E402

DEFAULT_N = 10
DEFAULT_DELAY_S = 5.0
MAX_RETRIES_ON_RATE_LIMIT = 3
DEFAULT_RETRY_WAIT_S = 120.0  # OpenRouter's own Retry-After hint, observed
RESULTS_DIR = Path(__file__).parent / "results"
SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "benchmark" / "scenarios.json"


def _retry_info(exc: Exception) -> tuple[str, float] | None:
    """Identical to eval/baselines/run_batch.py's own (see there for the
    full rationale behind each shape) -- copied verbatim, a pure
    OpenRouter/network concern, unrelated to which baseline is running."""
    if isinstance(exc, openai.APIConnectionError):
        return "connection_error", 15.0
    if not isinstance(exc, openai.APIStatusError):
        return None
    body = exc.body if isinstance(exc.body, dict) else {}
    metadata = body.get("error", {}).get("metadata", {})

    if exc.status_code == 402:
        if metadata.get("reason") != "in_flight_budget_exhausted":
            return None
        retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
        try:
            return "in_flight_budget_exhausted", float(retry_after)
        except (TypeError, ValueError):
            return "in_flight_budget_exhausted", DEFAULT_RETRY_WAIT_S

    if exc.status_code == 429:
        reset_ms = metadata.get("headers", {}).get("X-RateLimit-Reset")
        try:
            wait_s = max(0.0, float(reset_ms) / 1000 - time.time()) + 2.0
        except (TypeError, ValueError):
            wait_s = DEFAULT_RETRY_WAIT_S
        return "rate_limit_rpm", wait_s

    return None


def run_with_retry(scenario_id: str, **run_kwargs) -> dict | None:
    """Returns the full record on success, or None on a non-retryable/
    exhausted-retries failure (the caller logs an error record for it)."""
    for attempt in range(1, MAX_RETRIES_ON_RATE_LIMIT + 1):
        try:
            return run(scenario_id, verbose=True, **run_kwargs)
        except Exception as exc:  # noqa: BLE001 -- only a retryable rate-limit loops, anything else is fatal per-scenario
            info = _retry_info(exc)
            if info and attempt < MAX_RETRIES_ON_RATE_LIMIT:
                reason, wait_s = info
                print(f"{scenario_id}: rate-limited ({reason}), "
                      f"attempt {attempt}/{MAX_RETRIES_ON_RATE_LIMIT}, waiting {wait_s:.0f}s before retrying...")
                time.sleep(wait_s)
                continue
            if isinstance(exc, openai.APIStatusError) and exc.status_code == 402:
                body = exc.body if isinstance(exc.body, dict) else {}
                if body.get("error", {}).get("metadata", {}).get("reason") == "weight_exceeds_budget":
                    print(f"{scenario_id}: ERROR -- OpenRouter account out of credits "
                          f"(weight_exceeds_budget) -- not retrying, add credits to proceed.")
                    return None
            print(f"{scenario_id}: ERROR -- {exc}")
            return None


def main(limit: int, delay_s: float, model: str | None, prompt_strategy: str) -> None:
    with open(SCENARIOS_PATH) as f:
        all_scenarios = json.load(f)
    scenario_ids = [s["id"] for s in all_scenarios[:limit]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_tag = (model or "default").replace("/", "-")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"llm_greedy__{model_tag}__{prompt_strategy}__{timestamp}.jsonl"
    print(f"Writing results to {out_path}\n")

    n_ok = 0
    n_error = 0
    start = time.time()
    with open(out_path, "a") as out:
        for i, scenario_id in enumerate(scenario_ids, start=1):
            record = run_with_retry(scenario_id, model=model, prompt_strategy=prompt_strategy)
            if record is None:
                record = {
                    "run_config": {"extraction": "llm", "decision": "greedy", "model": model,
                                   "prompt_strategy": prompt_strategy},
                    "scenario_id": scenario_id, "error": "see console log above",
                }
                n_error += 1
            else:
                n_ok += 1
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            out.flush()
            print(f"[{i}/{len(scenario_ids)}] done ({time.time() - start:.0f}s elapsed)\n")
            if i < len(scenario_ids) and delay_s > 0:
                time.sleep(delay_s)

    print(f"=== {n_ok} ok, {n_error} errors, written to {out_path} ===")
    print("No metric computed here -- score later from the ground_truth field already in each record.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=DEFAULT_N)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S,
                         help="Seconds to wait between scenarios (default: %(default)s)")
    parser.add_argument("--model", default=None, help="Overrides OPENROUTER_MODEL")
    parser.add_argument("--prompt-strategy", default="zero_shot", choices=["zero_shot", "one_shot", "few_shot"])
    args = parser.parse_args()
    main(args.n, args.delay, args.model, args.prompt_strategy)
