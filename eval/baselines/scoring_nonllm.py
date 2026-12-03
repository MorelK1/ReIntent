"""Scores the two fully non-LLM, end-to-end pipelines (rulebased_cpsat/,
rulebased_greedy/) against the SAME ground truth and the SAME metric
definitions as eval/scoring.ipynb's Table 2 / Fig. 2 / Table 3 -- kept
DELIBERATELY SEPARATE from that notebook for now (see the conversation that
decided this): the notebook is built around a model x strategy sweep these
two single, deterministic runs don't have, and touching its shared helper
functions to add a fourth decision outcome (NOT_FOUND) risked silently
breaking an already-working scoring path for the real LLM pipeline.

Every formula below is COPIED, not reinvented, from eval/scoring.ipynb
(prf, match_requirements, gt_requirements[_from_mentions],
match_requirements_detailed, scenario_fixtures, full_placement,
pipeline_predicted_decision/pipeline_final_configuration's own logic) --
flagged at each copy so the two can be reconciled by hand if either is ever
edited. Once these numbers are validated, merging this into scoring.ipynb
for the paper's final tables is a separate, deliberate step, not done here.

The one genuine addition, not a copy: NOT_FOUND is its own, fourth decision
outcome, NEVER mapped to STAY or to INFEASIBLE (see the conversation this
session had about exactly this point) --
  - decision_accuracy: NOT_FOUND never matches any ground-truth label, so it
    always counts as a wrong decision -- a strict failure, not a guess.
  - compliance / reconfig_cost: evaluated on the ACTUAL resulting placement,
    which for NOT_FOUND is the unchanged current placement (no migration
    happened) -- a physical fact about the system, not a relabeling.
decision_engine_cp_sat's real "outcome" field (FEASIBLE/INFEASIBLE) is left
untouched for rulebased_cpsat -- only rulebased_greedy's reduction needed a
new function at all.

Usage (from the project root):
    venv/bin/python3 eval/baselines/scoring_nonllm.py
"""
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval" / "system_model"))

import pandas as pd  # noqa: E402

from agent.model.schemas import Requirement  # noqa: E402
from agent.utils.pipeline import check_candidate_placement, to_native_unit  # noqa: E402
from loader import load_flows, load_links, load_nodes, load_services  # noqa: E402

OUT_DIR = Path(__file__).parent / "eval_outputs_nonllm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# Copied verbatim from eval/scoring.ipynb cell 1/3 (see module docstring).
# ---------------------------------------------------------------------
KPI_REMAP = {"e2e_latency": "latency"}
VALUE_REL_TOL = 0.01
_UNIT_SYNONYMS = {"vCPUs": "vCPU", "virtual cores": "virtual CPUs", "gigabytes": "GB", "megabytes": "MB"}

with open(ROOT / "eval" / "benchmark" / "scenarios.json") as f:
    SCENARIOS_BY_ID = {s["id"]: s for s in json.load(f)}
NODES = load_nodes()
LINKS = load_links()
_fixtures_cache = {}


def scenario_fixtures(sid):
    if sid not in _fixtures_cache:
        scenario = SCENARIOS_BY_ID[sid]
        services = load_services(scenario)
        flows = load_flows(scenario)
        gt_reqs = []
        for i, req in enumerate(scenario["requirements"]):
            kpi = KPI_REMAP.get(req["kpi_type"], req["kpi_type"])
            gt_reqs.append(Requirement(
                kpi_type=kpi, comparator=req["comparator"], target_value=req["new_value"],
                unit=req["unit"], target_type=req["target_type"], target_id=req["target_id"],
                source_span="", requirement_id=f"gt-{i}",
            ))
        bp = {sid2: s.current_node for sid2, s in services.items()}
        _fixtures_cache[sid] = (services, flows, gt_reqs, bp)
    return _fixtures_cache[sid]


ref_rows = []
with open(ROOT / "eval" / "results_reference" / "reference_decisions.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        ref_rows.append({"scenario_id": r["scenario_id"], "n_moved_ref": len(r["ref_moved"]),
                          "ref_decision": r["ref_decision"]})
ref_df = pd.DataFrame(ref_rows).set_index("scenario_id")
REF_LOOKUP = ref_df["n_moved_ref"]
REF_DECISION_LOOKUP = ref_df["ref_decision"]


def gt_requirements(record):
    out = []
    for req in record["ground_truth"]["requirements"]:
        kpi = KPI_REMAP.get(req["kpi_type"], req["kpi_type"])
        out.append({"target_id": req["target_id"], "kpi_type": kpi,
                     "comparator": req["comparator"], "value": req["new_value"]})
    return out


def gt_requirements_from_mentions(record):
    out = []
    for m in record["intent_metadata"]["mentions"]:
        kpi = KPI_REMAP.get(m["kpi_type"], m["kpi_type"])
        unit = _UNIT_SYNONYMS.get(m["written_unit"], m["written_unit"])
        native = to_native_unit(float(m["written_value"]), unit, kpi)
        if native is None:
            continue
        out.append({"target_id": m["target_id"], "kpi_type": kpi, "comparator": m["comparator"],
                     "value": native, "level": m["level"]})
    return out


def match_requirements(gt_list, pred_list):
    matched_gt = set()
    tp = 0
    for p in pred_list:
        for i, g in enumerate(gt_list):
            if i in matched_gt:
                continue
            if (g["target_id"] == p["target_id"] and g["kpi_type"] == p["kpi_type"]
                    and g["comparator"] == p["comparator"]
                    and math.isclose(g["value"], p["value"], rel_tol=VALUE_REL_TOL, abs_tol=1e-6)):
                matched_gt.add(i)
                tp += 1
                break
    fp = len(pred_list) - tp
    fn = len(gt_list) - len(matched_gt)
    return tp, fp, fn


def match_requirements_detailed(gt_list, pred_list):
    matched_gt = set()
    for p in pred_list:
        for i, g in enumerate(gt_list):
            if i in matched_gt:
                continue
            if (g["target_id"] == p["target_id"] and g["kpi_type"] == p["kpi_type"]
                    and g["comparator"] == p["comparator"]
                    and math.isclose(g["value"], p["value"], rel_tol=VALUE_REL_TOL, abs_tol=1e-6)):
                matched_gt.add(i)
                break
    return matched_gt


def raw_to_canonical(req):
    native = to_native_unit(req["target_value"], req["unit"], req["kpi_type"])
    if native is None:
        return None
    return {"target_id": req["target_id"], "kpi_type": req["kpi_type"],
            "comparator": req["comparator"], "value": native}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * p * r / (p + r) if (p + r) else float("nan")
    return p, r, f1


def full_placement(predicted_placement, baseline_placement):
    if predicted_placement is None:
        return dict(baseline_placement)
    return {sid: predicted_placement.get(sid, node) for sid, node in baseline_placement.items()}


# ---------------------------------------------------------------------
# New (not a copy): decision-label and final-configuration reductions,
# split in two because rulebased_greedy's GreedyResult and
# decision_engine_cp_sat's DecisionResult use DIFFERENT vocabularies on
# purpose -- see module docstring.
# ---------------------------------------------------------------------
def predicted_decision_cpsat(record):
    necessity, decision = record["necessity_result"], record["decision_result"]
    if necessity["status"] == "reconfiguration_not_required" or decision is None:
        return "STAY"
    if decision["outcome"] == "INFEASIBLE":
        return "INFEASIBLE"
    return "STAY" if not decision["decision"] else "OFFLOAD"


def predicted_decision_greedy(record):
    necessity, decision = record["necessity_result"], record["decision_result"]
    if necessity["status"] == "reconfiguration_not_required" or decision is None:
        return "STAY"
    if decision["status"] == "NOT_FOUND":
        return "NOT_FOUND"
    return "STAY" if not decision["decision"] else "OFFLOAD"


def final_configuration_cpsat(record):
    if record["decision_result"] is not None:
        return record["decision_result"]["new_configuration"]
    return record["necessity_result"]["current_placement"]


def final_configuration_greedy(record):
    decision = record["decision_result"]
    if decision is not None and decision["status"] == "FEASIBLE":
        return decision["new_configuration"]
    # NOT_FOUND (or no decision step at all) -- nothing moved, the real,
    # physical placement is simply the one necessity_checker observed.
    return record["necessity_result"]["current_placement"]


# ---------------------------------------------------------------------
# Load the latest 500-scenario run of each baseline.
# ---------------------------------------------------------------------
def latest(pattern):
    matches = sorted(glob.glob(str(ROOT / "eval" / "baselines" / pattern)))
    if not matches:
        raise FileNotFoundError(f"no file matches {pattern}")
    return matches[-1]


def load_records(baseline_dir):
    path = latest(f"{baseline_dir}/results/*.jsonl")
    print(f"  reading {Path(path).relative_to(ROOT)}")
    return [json.loads(line) for line in open(path) if line.strip()]


def score(records, predicted_decision_fn, final_configuration_fn, label):
    extraction_rows, decision_rows = [], []
    for r in records:
        if "error" in r:
            continue
        services, flows, gt_reqs, bp = scenario_fixtures(r["scenario_id"])

        # --- extraction (Table 2 / Fig. 2 methodology: scored on
        # extraction_raw, i.e. BEFORE validate_and_normalize -- same as the
        # LLM pipeline's own extraction accuracy, so the comparison in
        # Table 2 is on equal footing) ---
        gt = gt_requirements(r)
        pred_raw = [x for x in (raw_to_canonical(x) for x in r["extraction_raw"]) if x is not None]
        tp, fp, fn = match_requirements(gt, pred_raw)

        gt_m = gt_requirements_from_mentions(r)
        matched = match_requirements_detailed(gt_m, pred_raw)
        for i, g in enumerate(gt_m):
            extraction_rows.append({"scenario_id": r["scenario_id"], "level": g["level"], "matched": i in matched})

        # --- decision ---
        pred_decision = predicted_decision_fn(r)
        cfg = final_configuration_fn(r)
        pred_moved = frozenset(sid for sid, node in cfg.items() if node != bp[sid])
        gt_decision = REF_DECISION_LOOKUP[r["scenario_id"]]
        valid, _ = check_candidate_placement(cfg, services, NODES, LINKS, gt_reqs, flows)

        decision_rows.append({
            "scenario_id": r["scenario_id"], "gt_decision": gt_decision,
            "pred_decision": pred_decision, "decision_correct": pred_decision == gt_decision,
            "n_moved_pred": len(pred_moved), "n_moved_ref": REF_LOOKUP[r["scenario_id"]],
            "real_valid": valid, "elapsed_s": r.get("total_elapsed_s"),
            "tp": tp, "fp": fp, "fn": fn,
            "exact_match": fp == 0 and fn == 0,
        })

    ext_df = pd.DataFrame(extraction_rows)
    dec_df = pd.DataFrame(decision_rows)
    dec_df["delta_m"] = dec_df["n_moved_pred"] - dec_df["n_moved_ref"]

    p, r_, f1 = prf(dec_df["tp"].sum(), dec_df["fp"].sum(), dec_df["fn"].sum())
    recall_by_level = ext_df.groupby("level")["matched"].mean()

    decision_accuracy = dec_df["decision_correct"].mean()
    compliance = dec_df[dec_df["gt_decision"] != "INFEASIBLE"]["real_valid"].mean()
    reconfig_cost = dec_df["n_moved_pred"].mean()
    feasible = dec_df[(dec_df["gt_decision"] == "OFFLOAD") & dec_df["real_valid"]]
    abs_gap = feasible["delta_m"].mean() if len(feasible) else float("nan")
    mean_time_s = dec_df["elapsed_s"].mean()

    print(f"\n=== {label} ===")
    print(f"Extraction (raw) -- precision={p:.4f} recall={r_:.4f} f1={f1:.4f} "
          f"exact_match={dec_df['exact_match'].mean():.4f}")
    print("Recall by explicitness level:", recall_by_level.round(4).to_dict())
    print(f"Decision accuracy={decision_accuracy:.4f}  compliance={compliance:.4f}  "
          f"reconfig_cost={reconfig_cost:.4f}  abs_gap_among_feasible_offload={abs_gap:.4f}  "
          f"mean_time_s={mean_time_s:.5f}")
    print("Predicted-decision label counts:", dec_df["pred_decision"].value_counts().to_dict())

    return ext_df, dec_df


def greedy_vs_cpsat(dec_greedy, dec_cpsat):
    """Dedicated comparison scoped to scenarios BOTH pipelines actually
    reached decision_engine on (gt_decision != STAY is not the right
    filter -- reaching decision_engine depends on THIS run's own extracted
    requirements, which can differ in which scenarios trigger it; use each
    baseline's own pred_decision != STAY as the scoping signal instead)."""
    g = dec_greedy[dec_greedy["pred_decision"].isin(["OFFLOAD", "NOT_FOUND"])]
    c = dec_cpsat.set_index("scenario_id").loc[g["scenario_id"]]
    found = g["pred_decision"] == "OFFLOAD"
    print("\n=== Greedy vs CP-SAT, scoped to scenarios where greedy's own necessity check "
          "required reconfiguration ===")
    print(f"n scenarios: {len(g)}")
    print(f"greedy found a feasible placement: {found.mean():.4f} ({found.sum()}/{len(g)})")
    print(f"mean migrations (greedy, when found): {g.loc[found, 'n_moved_pred'].mean():.4f}")
    print(f"mean migrations (CP-SAT, same scenarios): {c['n_moved_pred'].mean():.4f}")
    print(f"mean time (greedy): {g['elapsed_s'].mean():.6f}s   mean time (CP-SAT): {c['elapsed_s'].mean():.6f}s")


def main():
    print("Loading records...")
    records_cpsat = load_records("rulebased_cpsat")
    records_greedy = load_records("rulebased_greedy")

    _ext_cpsat, dec_cpsat = score(records_cpsat, predicted_decision_cpsat, final_configuration_cpsat,
                                   "rulebased_cpsat")
    _ext_greedy, dec_greedy = score(records_greedy, predicted_decision_greedy, final_configuration_greedy,
                                     "rulebased_greedy")

    greedy_vs_cpsat(dec_greedy, dec_cpsat)

    dec_cpsat.to_csv(OUT_DIR / "rulebased_cpsat_decisions.csv", index=False)
    dec_greedy.to_csv(OUT_DIR / "rulebased_greedy_decisions.csv", index=False)
    print(f"\nSaved per-scenario decision tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
