"""Samples 100 generated explanations from the reference ReIntent pipeline
run (Llama 3.3 70B, few-shot -- "Our approach" throughout scoring) for a
human evaluation of explanation quality (Correctness, Completeness,
Clarity, Groundedness), stratified proportionally by decision class (STAY
/ OFFLOAD / INFEASIBLE) so the rare INFEASIBLE case (65/500) isn't lost in
a plain random draw.

Each item also carries a compact "system context" block -- the real,
pre-change service demands, node capacities/usage, and the independent
verifier's feasibility verdict -- computed from the same loader and
check_candidate_placement used throughout scoring_nonllm.py. Without it,
annotators could only judge internal plausibility, not whether the
explanation's specific numeric claims are actually true; this is what
lets Groundedness/Correctness be checked against real facts instead of
just "does this sound right". Only services/flows/nodes relevant to THIS
scenario's own requirements are included, not the whole system model.

Writes eval/baselines/human_eval/sample.json. build_form_gs.py reads this
file's content (pasted in, see that file's header) to build the actual
Google Form.

Usage (from the project root):
    venv/bin/python3 eval/baselines/human_eval/sample_explanations.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval" / "baselines"))
import scoring_nonllm as sn  # noqa: E402 -- reuses NODES, LINKS, scenario_fixtures, check_candidate_placement

SOURCE_TAG = "meta-llama-llama-3.3-70b-instruct"
SOURCE_STRATEGY = "few_shot"
N_TOTAL = 50
SEED = 42


def source_file() -> Path:
    matches = sorted((ROOT / "eval" / "results").glob(f"{SOURCE_TAG}__{SOURCE_STRATEGY}__*.jsonl"))
    if not matches:
        raise FileNotFoundError(f"no {SOURCE_TAG}__{SOURCE_STRATEGY} pipeline log found under eval/results/")
    return matches[-1]


def decision_summary(necessity: dict, decision: dict | None) -> str:
    """Short, human-readable restatement of the decision the pipeline
    actually took (not an abstract ground truth) -- what the explanation
    being judged is supposed to be justifying."""
    if necessity["status"] == "reconfiguration_not_required" or decision is None:
        return "STAY -- no reconfiguration."
    if decision["outcome"] == "INFEASIBLE":
        return "INFEASIBLE -- no placement satisfies every requirement."
    if not decision["decision"]:
        return "STAY -- no reconfiguration."
    bp = necessity["current_placement"]
    new_cfg = decision["new_configuration"]
    moves = [f"{sid}: {bp[sid]} -> {new_cfg[sid]}" for sid in bp if new_cfg.get(sid) != bp[sid]]
    return "OFFLOAD -- migrate " + ", ".join(moves) if moves else "OFFLOAD -- reconfiguration applied."


def final_placement(necessity: dict, decision: dict | None, bp: dict) -> dict:
    if necessity["status"] == "reconfiguration_not_required" or decision is None or decision["outcome"] == "INFEASIBLE":
        return dict(bp)
    if not decision["decision"]:
        return dict(bp)
    return dict(decision["new_configuration"])


def node_usage(services: dict, placement: dict, node_id: str, field: str) -> float:
    return round(sum(s.requirements.get(field, 0.0) for sid, s in services.items() if placement.get(sid) == node_id), 2)


def system_context(record: dict) -> dict:
    scenario_id = record["scenario_id"]
    services, flows, gt_reqs, bp = sn.scenario_fixtures(scenario_id)
    scenario = sn.SCENARIOS_BY_ID[scenario_id]

    cfg = final_placement(record["necessity_result"], record["decision_result"], bp)
    valid, _ = sn.check_candidate_placement(cfg, services, sn.NODES, sn.LINKS, gt_reqs, flows)
    matches_ref = decision_class(record) == sn.REF_DECISION_LOOKUP[scenario_id]

    req_rows, flow_rows, touched_services = [], [], set()
    for r in scenario["requirements"]:
        if r["target_type"] == "service":
            sid = r["target_id"]
            touched_services.add(sid)
            req_rows.append({
                "service": f"{services[sid].name} ({sid})", "kpi": r["kpi_type"], "comparator": r["comparator"],
                "baseline_value": r["baseline_value"], "requested_value": r["new_value"], "unit": r["unit"],
            })
        else:
            path_ids = [f"C{c}" for c in r["path"]]
            touched_services.update(path_ids)
            flow_rows.append({
                "flow": r["flow_name"], "comparator": r["comparator"],
                "baseline_value": r["baseline_value"], "requested_value": r["new_value"], "unit": r["unit"],
                "services": path_ids,
            })

    placement_rows = []
    touched_nodes = set()
    for sid in sorted(touched_services):
        before, after = bp[sid], cfg.get(sid, bp[sid])
        placement_rows.append({"service": f"{services[sid].name} ({sid})", "before": before, "after": after})
        touched_nodes.update([before, after])

    node_rows = []
    for nid in sorted(touched_nodes):
        node = sn.NODES[nid]
        node_rows.append({
            "node": nid,
            "cpu_capacity": node.cpu_cores, "cpu_used_before": node_usage(services, bp, nid, "cpu_cores"),
            "ram_capacity": node.ram_gb, "ram_used_before": node_usage(services, bp, nid, "ram_gb"),
        })

    return {
        "requirements": req_rows, "flows": flow_rows, "placement": placement_rows, "nodes": node_rows,
        "verifier_valid": valid, "verifier_matches_reference": matches_ref,
    }


def decision_class(record: dict) -> str:
    necessity, decision = record["necessity_result"], record["decision_result"]
    if necessity["status"] == "reconfiguration_not_required" or decision is None:
        return "STAY"
    if decision["outcome"] == "INFEASIBLE":
        return "INFEASIBLE"
    return "OFFLOAD" if decision["decision"] else "STAY"


def main() -> None:
    path = source_file()
    print(f"Sampling from: {path.relative_to(ROOT)}")
    records = [json.loads(line) for line in open(path) if line.strip() and "error" not in json.loads(line)]

    by_class: dict[str, list[dict]] = {"STAY": [], "OFFLOAD": [], "INFEASIBLE": []}
    for r in records:
        by_class[r["ground_truth"]["decision"]].append(r)

    total = sum(len(v) for v in by_class.values())
    # Largest-remainder method (Hamilton apportionment): floor each class's
    # exact quota, then hand out the leftover seats one at a time to the
    # classes with the biggest fractional remainder, so the per-class sizes
    # sum to exactly N_TOTAL instead of drifting from it under plain
    # round()'s round-half-to-even behaviour (which gave 49, not 50, here).
    exact = {cls: N_TOTAL * len(pool) / total for cls, pool in by_class.items()}
    quotas = {cls: int(q) for cls, q in exact.items()}
    remainder = N_TOTAL - sum(quotas.values())
    order = sorted(by_class, key=lambda cls: (exact[cls] - quotas[cls], len(by_class[cls])), reverse=True)
    for cls in order[:remainder]:
        quotas[cls] += 1

    rng = random.Random(SEED)
    sample = []
    for cls, pool in by_class.items():
        sample.extend(rng.sample(pool, min(quotas[cls], len(pool))))
    rng.shuffle(sample)  # single fixed presentation order, same for both annotators

    items = []
    for r in sample:
        items.append({
            "id": r["scenario_id"],
            "intent": r["intent"],
            "decision": decision_summary(r["necessity_result"], r["decision_result"]),
            "explanation": r["explanation"],
            "context": system_context(r),
            "_gt_decision": r["ground_truth"]["decision"],  # audit only, not shown to annotators
        })

    out_path = Path(__file__).parent / "sample.json"
    with open(out_path, "w") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    counts = {cls: sum(1 for it in items if it["_gt_decision"] == cls) for cls in by_class}
    print(f"Sampled {len(items)} items: {counts}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
