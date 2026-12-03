"""Runs ONE eval/benchmark scenario through the HYBRID pipeline: the REAL
intent_grounding_node (LLM extraction, one real OpenRouter call) ->
necessity_checker_node (real, already no-LLM) ->
greedy_decision/solver.py's solve_greedy (the naive heuristic, NOT the
real CP-SAT decision_engine) if, and only if, necessity_checker_node
decides reconfiguration is required. No explanation step -- same scoping
as rulebased_cpsat/: stop right after the decision.

Isolates the DECISION mechanism's own effect while holding extraction
constant at "LLM" -- the complementary combination to
eval/baselines/rulebased_cpsat/, which holds extraction at "non-LLM" and
swaps the decision mechanism instead. Mirrors eval/run_sample_full_graph.py's
record shape (minus explanation-only fields).

Costs real OpenRouter credits (one call per scenario, same as the real
pipeline's own intent_grounding_node) -- run_batch.py's default n=10 is
intentionally small for a first local check before committing to 500.

Usage (from the project root):
    venv/bin/python3 eval/baselines/llm_greedy/run_sample.py ARVR-000001 \\
        [--model MODEL] [--prompt-strategy STRATEGY]
"""
import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "eval" / "system_model"))
sys.path.insert(0, str(_ROOT / "eval" / "baselines" / "greedy_decision"))

from agent.nodes.intent_grounding import intent_grounding_node  # noqa: E402
from agent.nodes.necessity_checker import necessity_checker_node  # noqa: E402
from loader import load_flows, load_intent, load_links, load_nodes, load_scenario, load_services  # noqa: E402
from solver import solve_greedy  # noqa: E402

DEFAULT_SCENARIO_ID = "ARVR-000001"


def run(
    scenario_id: str,
    model: str | None = None,
    prompt_strategy: str = "zero_shot",
    verbose: bool = False,
) -> dict:
    scenario = load_scenario(scenario_id)
    intent_entry = load_intent(scenario_id)
    intent_text = intent_entry["intent"]

    nodes = load_nodes()
    links = load_links()
    services = load_services(scenario)
    flows = load_flows(scenario)

    state = {
        "intent_text": intent_text, "services": services, "nodes": nodes,
        "links": links, "flows": flows,
    }

    start = time.perf_counter()
    extraction_result = intent_grounding_node(state, model=model, prompt_strategy=prompt_strategy)
    state["requirements"] = extraction_result["requirements"]

    necessity_result = necessity_checker_node(state)["necessity_result"]

    decision_result = None
    decision_elapsed_s = None
    if necessity_result.status == "reconfiguration_required":
        decision_start = time.perf_counter()
        decision_result = solve_greedy(services, nodes, links, flows, state["requirements"])
        decision_elapsed_s = time.perf_counter() - decision_start
    total_elapsed_s = time.perf_counter() - start

    record = {
        "run_config": {
            "extraction": "llm", "decision": "greedy", "model": model, "prompt_strategy": prompt_strategy,
        },
        "scenario_id": scenario_id,
        "intent": intent_text,
        "intent_metadata": {
            k: intent_entry.get(k) for k in ("plan", "mentions", "n_words", "review_status", "variant_id")
        },
        "extracted_requirements": [req.model_dump() for req in extraction_result["requirements"]],
        "extraction_raw": [req.model_dump() for req in extraction_result.get("extraction_raw", [])],
        "extraction_rejected": [r.model_dump() for r in extraction_result.get("extraction_rejected", [])],
        "extraction_model": extraction_result.get("extraction_model"),
        "extraction_elapsed_s": extraction_result.get("extraction_elapsed_s"),
        "extraction_token_usage": extraction_result.get("extraction_token_usage"),
        "extraction_parsing_error": extraction_result.get("extraction_parsing_error"),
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

    if verbose:
        print(f"=== {scenario_id} ({total_elapsed_s:.2f}s) ===")
        print(f"intent: {intent_text}")
        print(f"ground truth: decision={scenario['decision']} moved={scenario['moved_components']} p1={scenario['p1']}")
        print(f"extracted requirements: {record['extracted_requirements']}")
        if record["extraction_rejected"]:
            print(f"extraction_rejected: {record['extraction_rejected']}")
        print(f"necessity_result: {record['necessity_result']}")
        print(f"decision_result: {record['decision_result']}")

    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario_id", nargs="?", default=DEFAULT_SCENARIO_ID)
    parser.add_argument("--model", default=None, help="Overrides OPENROUTER_MODEL for intent_grounding_node")
    parser.add_argument("--prompt-strategy", default="zero_shot", choices=["zero_shot", "one_shot", "few_shot"])
    args = parser.parse_args()
    record = run(args.scenario_id, model=args.model, prompt_strategy=args.prompt_strategy, verbose=True)
    print("\n=== full record (JSON) ===")
    print(json.dumps(record, indent=2, ensure_ascii=False, default=str))
