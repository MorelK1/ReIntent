"""Builds the LLM+Greedy baseline WITHOUT any LLM call: reuses the already
validated/normalized `extracted_requirements` from the reference ReIntent
pipeline run (Llama 3.3 70B, few-shot -- the same configuration used as
"Our approach" throughout scoring), and only swaps the decision stage,
CP-SAT -> greedy_decision/solver.py's solve_greedy.

This is deliberately NOT what run_sample.py/run_batch.py in this same
directory do (those make a real, live LLM call via intent_grounding_node,
which costs OpenRouter credits and introduces run-to-run variability).
Re-extracting here would be worse science, not better: it would let
extraction noise leak into what is supposed to be a solver-only ablation.
Reusing the exact same already-logged extraction means any accuracy gap
between "Our approach" (LLM+CP-SAT) and this baseline (LLM+Greedy) is
attributable ONLY to the solver -- the cleanest possible isolation of the
four pipeline combinations in this repo.

necessity_checker_node is deterministic (no LLM inside it), so it is
recomputed fresh from the reconstructed Requirement objects rather than
trusting the logged necessity_result's exact JSON shape -- same result,
one less assumption about serialization staying stable across runs.

Usage (from the project root):
    venv/bin/python3 eval/baselines/llm_greedy/run_from_log.py
"""
import glob
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "eval" / "system_model"))
sys.path.insert(0, str(_ROOT / "eval" / "baselines" / "greedy_decision"))

from agent.model.schemas import Requirement  # noqa: E402
from agent.nodes.necessity_checker import necessity_checker_node  # noqa: E402
from loader import load_flows, load_intent, load_links, load_nodes, load_scenario, load_services  # noqa: E402
from solver import solve_greedy  # noqa: E402

SOURCE_TAG = "meta-llama-llama-3.3-70b-instruct"
SOURCE_STRATEGY = "few_shot"
RESULTS_DIR = Path(__file__).parent / "results"


def source_file() -> Path:
    matches = sorted((_ROOT / "eval" / "results").glob(f"{SOURCE_TAG}__{SOURCE_STRATEGY}__*.jsonl"))
    if not matches:
        raise FileNotFoundError(f"no {SOURCE_TAG}__{SOURCE_STRATEGY} pipeline log found under eval/results/")
    return matches[-1]


def run_one(source_record: dict) -> dict:
    scenario_id = source_record["scenario_id"]
    scenario = load_scenario(scenario_id)
    intent_entry = load_intent(scenario_id)

    nodes = load_nodes()
    links = load_links()
    services = load_services(scenario)
    flows = load_flows(scenario)

    requirements = [Requirement(**r) for r in source_record["extracted_requirements"]]

    start = time.perf_counter()
    state = {
        "intent_text": source_record["intent"], "services": services, "nodes": nodes,
        "links": links, "flows": flows, "requirements": requirements,
    }
    necessity_result = necessity_checker_node(state)["necessity_result"]

    decision_result = None
    decision_elapsed_s = None
    if necessity_result.status == "reconfiguration_required":
        decision_start = time.perf_counter()
        decision_result = solve_greedy(services, nodes, links, flows, requirements)
        decision_elapsed_s = time.perf_counter() - decision_start
    total_elapsed_s = time.perf_counter() - start

    return {
        "run_config": {"extraction": f"llm:llama-3.3-70b:{SOURCE_STRATEGY} (from log, not re-run)", "decision": "greedy"},
        "scenario_id": scenario_id,
        "intent": source_record["intent"],
        "intent_metadata": {
            k: intent_entry.get(k) for k in ("plan", "mentions", "n_words", "review_status", "variant_id")
        },
        "extracted_requirements": source_record["extracted_requirements"],
        "extraction_raw": source_record["extraction_raw"],
        "extraction_rejected": source_record["extraction_rejected"],
        "extraction_elapsed_s": 0.0,  # reused from the logged LLM run, not re-incurred here
        "necessity_result": necessity_result.model_dump(),
        "decision_result": decision_result.model_dump() if decision_result else None,
        "decision_elapsed_s": decision_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "ground_truth": {
            "requirements": scenario["requirements"],
            "decision": scenario["decision"],
            "moved_components": scenario["moved_components"],
            "p1": scenario["p1"],
            "feasible_placements": scenario.get("feasible_placements"),
            "minimum_migrations": scenario.get("minimum_migrations"),
            "category": scenario.get("category"),
            "level": scenario.get("level"),
        },
    }


def main() -> None:
    src_path = source_file()
    print(f"Reusing extractions from: {src_path.relative_to(_ROOT)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"llm_greedy_from_log__{timestamp}.jsonl"
    print(f"Writing results to {out_path}\n")

    n_ok = 0
    n_error = 0
    start = time.time()
    with open(src_path) as src, open(out_path, "a") as out:
        lines = src.readlines()
        for i, line in enumerate(lines, start=1):
            source_record = json.loads(line)
            if "error" in source_record:
                record = {"run_config": {"extraction": "llm:llama-3.3-70b:few_shot (from log)", "decision": "greedy"},
                           "scenario_id": source_record.get("scenario_id"), "error": "source record had an error"}
                n_error += 1
            else:
                try:
                    record = run_one(source_record)
                    n_ok += 1
                except Exception as exc:  # noqa: BLE001 -- log and keep going, one bad scenario shouldn't kill the batch
                    record = {"run_config": {"extraction": "llm:llama-3.3-70b:few_shot (from log)", "decision": "greedy"},
                               "scenario_id": source_record.get("scenario_id"), "error": str(exc)}
                    n_error += 1
                    print(f"{source_record.get('scenario_id')}: ERROR -- {exc}")
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            out.flush()
            if i % 50 == 0 or i == len(lines):
                print(f"[{i}/{len(lines)}] done ({time.time() - start:.1f}s elapsed)")

    print(f"=== {n_ok} ok, {n_error} errors, written to {out_path} ===")


if __name__ == "__main__":
    main()
