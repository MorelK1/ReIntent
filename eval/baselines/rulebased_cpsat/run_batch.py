"""Runs a BATCH of eval/benchmark scenarios through the rule_based+CP-SAT
hybrid pipeline (see run_sample.py:run) -- fully deterministic, no LLM
call anywhere, so this runs all 500 scenarios locally in well under a
minute (same reasoning as eval/run_reference_decision.py). Written
incrementally, one JSONL line per scenario, for consistency with every
other batch runner in this repo -- a crash here just means re-running the
(fast, free) batch, not losing hours of LLM cost, but incremental writes
cost nothing to keep anyway.

No metric is computed here -- a later, separate scoring script compares
each record's prediction against its ground_truth (already captured in
the record).

Usage (from the project root):
    venv/bin/python3 eval/baselines/rulebased_cpsat/run_batch.py [N]
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sample import run  # noqa: E402

DEFAULT_N = 500
RESULTS_DIR = Path(__file__).parent / "results"
SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "benchmark" / "scenarios.json"


def main(limit: int) -> None:
    with open(SCENARIOS_PATH) as f:
        all_scenarios = json.load(f)
    scenario_ids = [s["id"] for s in all_scenarios[:limit]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"rulebased_cpsat__{timestamp}.jsonl"
    print(f"Writing results to {out_path}\n")

    n_ok = 0
    n_error = 0
    start = time.time()
    with open(out_path, "a") as out:
        for i, scenario_id in enumerate(scenario_ids, start=1):
            try:
                record = run(scenario_id, verbose=False)
                n_ok += 1
            except Exception as exc:  # noqa: BLE001 -- log and keep going, one bad scenario shouldn't kill the batch
                record = {
                    "run_config": {"extraction": "rule_based", "decision": "cpsat"},
                    "scenario_id": scenario_id, "error": str(exc),
                }
                n_error += 1
                print(f"{scenario_id}: ERROR -- {exc}")
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            out.flush()
            if i % 50 == 0 or i == len(scenario_ids):
                print(f"[{i}/{len(scenario_ids)}] done ({time.time() - start:.1f}s elapsed)")

    print(f"=== {n_ok} ok, {n_error} errors, written to {out_path} ===")
    print("No metric computed here -- score later from the ground_truth field already in each record.")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N
    main(limit)
