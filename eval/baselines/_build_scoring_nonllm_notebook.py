"""One-off builder: writes eval/baselines/scoring_nonllm.ipynb as real
nbformat JSON, then eval/baselines/make_notebook.sh executes it. Not meant
to be re-run itself once the notebook exists -- edit the .ipynb directly
(or edit this builder and re-run it, overwriting the .ipynb) after that.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Scoring — non-LLM baselines

Scores the two fully non-LLM, end-to-end pipelines (`rulebased_cpsat/`,
`rulebased_greedy/`) with the SAME metric definitions as `eval/scoring.ipynb`'s
Table 2 / Fig. 2 / Table 3, and combines them with that notebook's own
already-computed numbers (read live from `eval/eval_outputs/*.csv` -- never
hardcoded here, so re-running `eval/scoring.ipynb` and then this notebook
always reflects the latest LLM numbers too).

Kept as a SEPARATE notebook rather than merged into `eval/scoring.ipynb`
itself: that notebook is built around a model x strategy sweep these two
single, deterministic runs don't have, and `NOT_FOUND` (greedy's own,
non-`INFEASIBLE` failure state) needed new reduction functions that must
never be confused with that notebook's existing ones for the real
CP-SAT-backed pipeline.""")

code("""import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path.cwd().parents[1] if Path.cwd().name == "baselines" else Path.cwd().parents[0]
if not (ROOT / "eval").exists():
    ROOT = Path.cwd()  # fallback if run from the repo root directly
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval" / "system_model"))

import pandas as pd
import matplotlib.pyplot as plt

from agent.model.schemas import Requirement
from agent.utils.pipeline import check_candidate_placement, to_native_unit
from loader import load_flows, load_links, load_nodes, load_services

EVAL_OUTPUTS = ROOT / "eval" / "eval_outputs"           # eval/scoring.ipynb's own saved CSVs (read, never written here)
OUT_DIR = ROOT / "eval" / "baselines" / "eval_outputs_nonllm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KPI_REMAP = {"e2e_latency": "latency"}
VALUE_REL_TOL = 0.01
_UNIT_SYNONYMS = {"vCPUs": "vCPU", "virtual cores": "virtual CPUs", "gigabytes": "GB", "megabytes": "MB"}""")

md("## Shared fixtures and matching functions\n\nCopied from `eval/scoring.ipynb` (flagged there too) -- "
   "kept identical so a number computed here is directly comparable to one computed there.")

code("""with open(ROOT / "eval" / "benchmark" / "scenarios.json") as f:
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
REF_DECISION_LOOKUP = ref_df["ref_decision"]""")

code("""def gt_requirements(record):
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
    matched_gt, tp = set(), 0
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
    return tp, len(pred_list) - tp, len(gt_list) - len(matched_gt)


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
    return p, r, f1""")

md("## NOT_FOUND-aware decision reductions\n\n**Not a copy** -- the one genuine addition over "
   "`eval/scoring.ipynb`'s own `pipeline_predicted_decision`/`pipeline_final_configuration`. "
   "`NOT_FOUND` is its own, fourth decision outcome: never mapped to `STAY` (a confident, correct "
   "\"nothing needs to change\"), never mapped to `INFEASIBLE` (a PROVEN claim CP-SAT can make and "
   "greedy structurally cannot). `decision_accuracy` always counts it as wrong; `compliance`/"
   "`reconfig_cost` are evaluated on the real, unchanged placement (no migration happened).")

code("""def predicted_decision_cpsat(record):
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
    return record["necessity_result"]["current_placement"]""")

md("## Loading and scoring our two baselines (live, from their latest 500-scenario run)")

code("""def latest(pattern):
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

        gt = gt_requirements(r)
        pred_raw = [x for x in (raw_to_canonical(x) for x in r["extraction_raw"]) if x is not None]
        tp, fp, fn = match_requirements(gt, pred_raw)

        gt_m = gt_requirements_from_mentions(r)
        matched = match_requirements_detailed(gt_m, pred_raw)
        for i, g in enumerate(gt_m):
            extraction_rows.append({"scenario_id": r["scenario_id"], "level": g["level"], "matched": i in matched})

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
            "tp": tp, "fp": fp, "fn": fn, "exact_match": fp == 0 and fn == 0,
        })

    ext_df = pd.DataFrame(extraction_rows)
    dec_df = pd.DataFrame(decision_rows)
    dec_df["delta_m"] = dec_df["n_moved_pred"] - dec_df["n_moved_ref"]
    print(f"{label}: {len(dec_df)} scenarios, {len(ext_df)} ground-truth mentions")
    return ext_df, dec_df


print("Loading records...")
ext_cpsat, dec_cpsat = score(load_records("rulebased_cpsat"), predicted_decision_cpsat,
                              final_configuration_cpsat, "rulebased_cpsat")
ext_greedy, dec_greedy = score(load_records("rulebased_greedy"), predicted_decision_greedy,
                                final_configuration_greedy, "rulebased_greedy")""")

code("""def baseline_summary(ext_df, dec_df, label):
    p, r, f1 = prf(dec_df["tp"].sum(), dec_df["fp"].sum(), dec_df["fn"].sum())
    recall_by_level = ext_df.groupby("level")["matched"].mean()
    decision_accuracy = dec_df["decision_correct"].mean()
    compliance = dec_df[dec_df["gt_decision"] != "INFEASIBLE"]["real_valid"].mean()
    reconfig_cost = dec_df["n_moved_pred"].mean()
    feasible = dec_df[(dec_df["gt_decision"] == "OFFLOAD") & dec_df["real_valid"]]
    abs_gap = feasible["delta_m"].mean() if len(feasible) else float("nan")
    # FNR (== eval/scoring.ipynb cell 29's "under_trigger_rate"): among gt
    # OFFLOAD scenarios, how often NOTHING was migrated -- the metric that
    # exposes Cost's blind spot (a low Cost from giving up, not from
    # efficiency). Literature term (FNR) used in the thesis text; the
    # notebook var name matches scoring.ipynb's for traceability.
    offload_gt = dec_df[dec_df["gt_decision"] == "OFFLOAD"]
    fnr = (offload_gt["n_moved_pred"] == 0).mean() if len(offload_gt) else float("nan")
    return {
        "label": label, "precision": p, "recall": r, "f1": f1,
        "exact_match": dec_df["exact_match"].mean(), "recall_by_level": recall_by_level,
        "decision_accuracy": decision_accuracy, "compliance": compliance,
        "reconfig_cost": reconfig_cost, "abs_gap_among_feasible": abs_gap, "fnr": fnr,
        "time_s": dec_df["elapsed_s"].mean(),
        "label_counts": dec_df["pred_decision"].value_counts().to_dict(),
    }


summary_cpsat = baseline_summary(ext_cpsat, dec_cpsat, "rulebased_cpsat")
summary_greedy = baseline_summary(ext_greedy, dec_greedy, "rulebased_greedy")
for s in (summary_cpsat, summary_greedy):
    print(f"\\n=== {s['label']} ===")
    print(f"extraction (raw): precision={s['precision']:.4f} recall={s['recall']:.4f} "
          f"f1={s['f1']:.4f} exact_match={s['exact_match']:.4f}")
    print("recall by level:", s["recall_by_level"].round(4).to_dict())
    print(f"decision_accuracy={s['decision_accuracy']:.4f} compliance={s['compliance']:.4f} "
          f"reconfig_cost={s['reconfig_cost']:.4f} abs_gap={s['abs_gap_among_feasible']:.4f} "
          f"fnr={s['fnr']:.4f} time_s={s['time_s']:.5f}")
    print("label counts:", s["label_counts"])""")

code("""# Dedicated Greedy vs CP-SAT comparison, scoped to scenarios where greedy's
# OWN necessity check required reconfiguration (see scoring_nonllm.py's own
# note on why this scoping, not gt_decision, is the right filter here).
g = dec_greedy[dec_greedy["pred_decision"].isin(["OFFLOAD", "NOT_FOUND"])]
c = dec_cpsat.set_index("scenario_id").loc[g["scenario_id"]]
found = g["pred_decision"] == "OFFLOAD"
print(f"n scenarios reaching decision: {len(g)}")
print(f"greedy found a feasible placement: {found.mean():.4f} ({found.sum()}/{len(g)})")
print(f"mean migrations -- greedy (when found): {g.loc[found, 'n_moved_pred'].mean():.4f}   "
      f"CP-SAT (same scenarios): {c['n_moved_pred'].mean():.4f}")
print(f"mean time -- greedy: {g['elapsed_s'].mean():.6f}s   CP-SAT: {c['elapsed_s'].mean():.6f}s")""")

md("## Table 2 — extraction, combined with the LLMs' own numbers\n\nThe LLM rows are read LIVE "
   "from `eval/eval_outputs/extraction_performance.csv` (written by `eval/scoring.ipynb`'s own "
   "cell 12) -- re-run that notebook and this cell picks up the fresh numbers automatically, "
   "nothing here is a copied-by-hand value.")

code("""MODEL_LABELS = {
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gpt-oss-120b": "GPT-OSS-120B",
    "gpt-oss-20b": "GPT-OSS-20B", "llama-3.3-70b": "Llama 3.3 70B",
    "mistral-small-3.2-24b": "Mistral Small 3.2 24B",
}
STRATEGY_LABELS = {"zero_shot": "Zero-shot", "one_shot": "One-shot", "few_shot": "Few-shot"}

ext_perf = pd.read_csv(EVAL_OUTPUTS / "extraction_performance.csv")
BEST_STRATEGY = ext_perf.loc[ext_perf.groupby("model")["exact_match_raw"].idxmax()].set_index("model")

table2_rows = [{
    "Model": MODEL_LABELS[m], "Strategy": STRATEGY_LABELS[row["strategy"]],
    "Precision": row["precision_raw"], "Recall": row["recall_raw"],
    "F1": row["f1_raw"], "EM": row["exact_match_raw"],
} for m, row in BEST_STRATEGY.iterrows()]
table2_rows.append({
    "Model": "Rule-based (ours)", "Strategy": "--",
    "Precision": summary_cpsat["precision"], "Recall": summary_cpsat["recall"],
    "F1": summary_cpsat["f1"], "EM": summary_cpsat["exact_match"],
})
table2 = pd.DataFrame(table2_rows)
display(table2.round(4))
table2.round(4).to_csv(OUT_DIR / "table2_with_rulebased.csv", index=False)
with open(OUT_DIR / "table2_with_rulebased.md", "w") as f:
    f.write("| Model | Strategy | Precision | Recall | F1 | EM |\\n|---|---|---|---|---|---|\\n")
    for _, r in table2.iterrows():
        f.write(f"| {r['Model']} | {r['Strategy']} | {r['Precision']:.3f} | {r['Recall']:.3f} | "
                f"{r['F1']:.3f} | {r['EM']:.3f} |\\n")
print(f"Saved: {OUT_DIR}/table2_with_rulebased.csv, .md")""")

md("## Fig. 2 — recall by explicitness level, combined\n\nLLM values read LIVE from "
   "`eval/eval_outputs/recall_by_level_all_models.csv` (`eval/scoring.ipynb` cell 22's own data). "
   "Two variants, same reasoning as before: a floor of 0.85 (matching the original LLM-only chart) "
   "would clip the rule-based L3/L4 bars (0.69, 0.37) off-chart entirely.")

code("""MODEL_ORDER = ["gemini-2.5-flash-lite", "gpt-oss-120b", "gpt-oss-20b", "llama-3.3-70b", "mistral-small-3.2-24b"]
MODEL_COLORS = {
    "gemini-2.5-flash-lite": "#3569A8", "gpt-oss-120b": "#28A69A", "gpt-oss-20b": "#E99A43",
    "llama-3.3-70b": "#8D6A9F", "mistral-small-3.2-24b": "#B23A48", "rule_based": "#4D4D4D",
}
PLOT_LABELS = {**MODEL_LABELS, "rule_based": "Rule-based"}

recall_llms = pd.read_csv(EVAL_OUTPUTS / "recall_by_level_all_models.csv", index_col="model")
recall_llms.columns = [int(c) for c in recall_llms.columns]
recall_rule_based = summary_cpsat["recall_by_level"]  # identical for rulebased_greedy, same extractor


def plot_recall_by_level(model_order, ylim, yticks, filename):
    data = {m: recall_llms.loc[m].to_dict() for m in model_order if m != "rule_based"}
    if "rule_based" in model_order:
        data["rule_based"] = recall_rule_based.to_dict()
    df = pd.DataFrame(data).T.reindex(model_order)
    df.columns = [f"L{lvl}" for lvl in df.columns]
    plot_df = df.rename(index=PLOT_LABELS).T

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_df.plot.bar(ax=ax, color=[MODEL_COLORS[m] for m in model_order], width=0.82,
                      edgecolor="white", linewidth=0.5, legend=False)
    ax.set_xlabel("Explicitness level (L1 Explicit ... L4 Oblique)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Recall", fontsize=14, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.tick_params(axis="x", labelrotation=0, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5d5d5", linewidth=0.7)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in model_order]
    fig.legend(handles, [PLOT_LABELS[m] for m in model_order], loc="upper center",
               bbox_to_anchor=(0.5, 1.01), ncol=len(model_order), frameon=True, fontsize=8.8, columnspacing=1.0)
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved: {path}")


plot_recall_by_level(MODEL_ORDER + ["rule_based"], (0.3, 1.03), [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                      "recall_by_level_with_rulebased_full.png")
plot_recall_by_level(MODEL_ORDER, (0.85, 1.03), [0.85, 0.90, 0.95, 1.00],
                      "recall_by_level_llms_zoomed.png")""")

md("## Table 3 — end-to-end, paper layout\n\nMirrors the paper's actual Table 3, not a full "
   "model x approach grid: Direct/CoT single-shot baselines for the three models the paper shows "
   "(Llama 3.3 70B, GPT-OSS-120B, Mistral Small 3.2 24B), each at its own best-accuracy strategy "
   "(the strategy maximizing `decision_accuracy` for that model+approach -- Direct/CoT have no "
   "separate extraction step to optimize, unlike `BEST_STRATEGY` in Table 2/ReIntent, which picks "
   "by `exact_match_raw`), then the two non-LLM baselines, then \"Our approach\" / \"w/o Necessity "
   "Assessment\" -- both specifically the Llama 3.3 70B ReIntent pipeline/ablation (confirmed: "
   "\"Our approach\" in the paper IS the Llama 3.3 70B row, not an aggregate across models). All "
   "read LIVE from `eval/eval_outputs/e2e_summary.csv` and `trigger_rates.csv`.\n\n"
   "**FNR** (false negative rate, == `trigger_rates.csv`'s `under_trigger_rate`): among gt-OFFLOAD "
   "scenarios, the fraction where NOTHING was migrated. Needed alongside Cost -- a low Cost from "
   "giving up (greedy's NOT_FOUND, or a Direct/CoT parse failure) looks identical to a low Cost "
   "from genuine efficiency unless FNR is read at the same time.")

code("""e2e = pd.read_csv(EVAL_OUTPUTS / "e2e_summary.csv")
trigger = pd.read_csv(EVAL_OUTPUTS / "trigger_rates.csv")

DIRECT_COT_MODELS = ["llama-3.3-70b", "gpt-oss-120b", "mistral-small-3.2-24b"]
APPROACH_LABELS_T3 = {"direct": "Direct", "cot": "CoT"}

table3_rows = []
for m in DIRECT_COT_MODELS:
    for approach, approach_label in APPROACH_LABELS_T3.items():
        sub = e2e[(e2e["approach"] == approach) & (e2e["model"] == m)]
        # own best strategy by accuracy (no extraction step to pick on, unlike ReIntent's
        # BEST_STRATEGY); ties broken by parse_rate (higher reliability) -- only affects
        # Mistral CoT, where zero_shot and few_shot tie exactly at 256/500.
        row = sub.sort_values(["decision_accuracy", "parse_rate"], ascending=[False, False]).iloc[0]
        trig = trigger[(trigger["approach"] == approach) & (trigger["model"] == m) & (trigger["strategy"] == row["strategy"])]
        fnr = trig.iloc[0]["under_trigger_rate"] if not trig.empty else float("nan")
        table3_rows.append({
            "Method": f"{MODEL_LABELS[m]} {approach_label}", "Acc.": row["decision_accuracy"],
            "Comp.": row["compliance"], "Gap": row["abs_gap_among_feasible"],
            "Cost": row["reconfig_cost"], "FNR": fnr,
            "Time (s)": row["time_s"], "Tokens": row["tokens"], "bold": False,
        })

for s in (summary_cpsat, summary_greedy):
    table3_rows.append({
        "Method": s["label"], "Acc.": s["decision_accuracy"], "Comp.": s["compliance"],
        "Gap": s["abs_gap_among_feasible"], "Cost": s["reconfig_cost"], "FNR": s["fnr"],
        "Time (s)": s["time_s"], "Tokens": 0, "bold": False,
    })

ours_model = "llama-3.3-70b"
ours_strat = BEST_STRATEGY.loc[ours_model, "strategy"]
for approach, approach_label in [("pipeline", "Our approach"), ("ablation", "w/o Necessity Assessment")]:
    row = e2e[(e2e["approach"] == approach) & (e2e["model"] == ours_model) & (e2e["strategy"] == ours_strat)].iloc[0]
    trig = trigger[(trigger["approach"] == approach) & (trigger["model"] == ours_model) & (trigger["strategy"] == ours_strat)]
    fnr = trig.iloc[0]["under_trigger_rate"] if not trig.empty else float("nan")
    table3_rows.append({
        "Method": approach_label, "Acc.": row["decision_accuracy"], "Comp.": row["compliance"],
        "Gap": row["abs_gap_among_feasible"], "Cost": row["reconfig_cost"], "FNR": fnr,
        "Time (s)": row["time_s"], "Tokens": row["tokens"], "bold": True,
    })

table3 = pd.DataFrame(table3_rows)
display(table3.drop(columns="bold").round(4))
table3.drop(columns="bold").round(6).to_csv(OUT_DIR / "table3_with_nonllm_baselines.csv", index=False)

with open(OUT_DIR / "table3_with_nonllm_baselines.md", "w") as f:
    f.write("| Method | Acc. | Comp. | Gap | Cost | FNR | Time (s) | Tokens |\\n"
            "|---|---|---|---|---|---|---|---|\\n")
    for _, r in table3.iterrows():
        cells = [r["Method"], f"{r['Acc.']:.3f}", f"{r['Comp.']:.3f}", f"{r['Gap']:.4f}",
                 f"{r['Cost']:.3f}", f"{r['FNR']:.4f}", f"{r['Time (s)']:.2f}", f"{r['Tokens']:.0f}"]
        if r["bold"]:
            cells = [f"**{c}**" for c in cells]
        f.write("| " + " | ".join(cells) + " |\\n")
print(f"Saved: {OUT_DIR}/table3_with_nonllm_baselines.csv, .md")""")

md("""## Notes

- `NOT_FOUND` (greedy's own failure state) is never conflated with `STAY` or `INFEASIBLE` anywhere
  above -- see the dedicated reduction functions.
- Every LLM number in this notebook is read live from `eval/eval_outputs/*.csv`
  (produced by `eval/scoring.ipynb`) -- re-running that notebook and then this one keeps both in sync,
  nothing here is a value copied by hand.
- All outputs are written to `eval/baselines/eval_outputs_nonllm/`, never into `eval/eval_outputs/`
  (so this notebook's own results and `eval/scoring.ipynb`'s results never overwrite each other).""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

out_path = "/home/dkouhossounon/Bureau/LLM-based Offloading/eval/baselines/scoring_nonllm.ipynb"
with open(out_path, "w") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path} ({len(cells)} cells)")
