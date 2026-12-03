"""Runs ONE eval/benchmark scenario through the HYBRID non-LLM pipeline:
rule_based/extractor.py's lexical extraction -> requirement_validation.
validate_and_normalize -> necessity_checker_node (real, already no-LLM) ->
decision_engine_node_cp_sat (the REAL CP-SAT solver) if, and only if,
necessity_checker_node decides reconfiguration is required. No explanation
step -- scoped (see this session's own design discussion) to stop right
after the decision, since explanation_node is the pipeline's only node
that makes an LLM call, and this combination's whole point is to need
none at all.

Isolates the DECISION mechanism's own effect while holding extraction
constant at "non-LLM" -- the complementary combination to
eval/baselines/llm_greedy/, which holds extraction at "LLM" and swaps the
decision mechanism instead. Mirrors eval/run_sample_full_graph.py's record
shape (minus the explanation-only fields), so a later scoring script can
read every "...full_graph"-shaped record the same way regardless of which
combination produced it.

Usage (from the project root):
    venv/bin/python3 eval/baselines/rulebased_cpsat/run_sample.py ARVR-000001
"""
import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "eval" / "system_model"))
sys.path.insert(0, str(_ROOT / "eval" / "baselines" / "rule_based"))

from agent.nodes.decision_engine_cp_sat import decision_engine_node_cp_sat  # noqa: E402
from agent.nodes.necessity_checker import necessity_checker_node  # noqa: E402
from agent.utils.requirement_validation import validate_and_normalize  # noqa: E402
from extractor import extract_requirements  # noqa: E402
from loader import load_flows, load_intent, load_links, load_nodes, load_scenario, load_services  # noqa: E402

DEFAULT_SCENARIO_ID = "ARVR-000001"


def run(scenario_id: str, verbose: bool = False) -> dict:
    scenario = load_scenario(scenario_id)
    intent_entry = load_intent(scenario_id)
    intent_text = intent_entry["intent"]

    nodes = load_nodes()
    links = load_links()
    services = load_services(scenario)
    flows = load_flows(scenario)

    start = time.perf_counter()
    extraction_start = time.perf_counter()
    raw_requirements = extract_requirements(intent_text)
    requirements, rejected = validate_and_normalize(raw_requirements, intent_text, services, flows)
    extraction_elapsed_s = time.perf_counter() - extraction_start

    state = {
        "intent_text": intent_text, "services": services, "nodes": nodes,
        "links": links, "flows": flows, "requirements": requirements,
    }
    necessity_result = necessity_checker_node(state)["necessity_result"]

    decision_result = None
    decision_elapsed_s = None
    if necessity_result.status == "reconfiguration_required":
        decision_start = time.perf_counter()
        decision_result = decision_engine_node_cp_sat(state)["decision_result"]
        decision_elapsed_s = time.perf_counter() - decision_start
    total_elapsed_s = time.perf_counter() - start

    record = {
        "run_config": {"extraction": "rule_based", "decision": "cpsat"},
        "scenario_id": scenario_id,
        "intent": intent_text,
        "intent_metadata": {
            k: intent_entry.get(k) for k in ("plan", "mentions", "n_words", "review_status", "variant_id")
        },
        "extracted_requirements": [req.model_dump() for req in requirements],
        # Raw extractor output before validate_and_normalize, and what it
        # rejected (with why) -- same split as intent_grounding_node's own
        # extraction_raw/extraction_rejected, so a per-level scoring script
        # (against intent_metadata.mentions) works identically either way.
        "extraction_raw": [req.model_dump() for req in raw_requirements],
        "extraction_rejected": [r.model_dump() for r in rejected],
        "extraction_elapsed_s": extraction_elapsed_s,
        "necessity_result": necessity_result.model_dump(),
        "decision_result": decision_result.model_dump() if decision_result else None,
        "decision_elapsed_s": decision_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        # Never fed to either stage -- captured here only so a later
        # scoring script can compare without re-running anything.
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
        print(f"=== {scenario_id} ({total_elapsed_s * 1000:.2f}ms) ===")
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
    args = parser.parse_args()
    record = run(args.scenario_id, verbose=True)
    print("\n=== full record (JSON) ===")
    print(json.dumps(record, indent=2, ensure_ascii=False, default=str))
