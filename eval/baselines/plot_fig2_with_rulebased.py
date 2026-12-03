"""Regenerates eval/scoring.ipynb cell 22's Fig. 2 (recall by explicitness
level, one bar group per method) WITH the rule-based baseline added as a
6th series -- kept as a SEPARATE figure/script rather than edited in place
in the notebook (same reasoning as scoring_nonllm.py: avoid touching the
notebook's already-working cells while this is still being validated).

Produces TWO images, not one:
  - recall_by_level_with_rulebased_full.png: y in [0, 1.03] -- the honest
    comparison, since the rule-based baseline's L3/L4 recall (0.69/0.36)
    sits far below the original chart's y=0.85 floor. Zooming to 0.85-1.00
    the way the original does would clip these bars off-chart entirely.
  - recall_by_level_llms_zoomed.png: the ORIGINAL 5-model chart, y in
    [0.85, 1.03], unchanged -- still the right view for comparing the
    LLMs against each other, where the fine differences actually matter.

Values for the 5 LLMs are hardcoded from the paper's own published Fig. 2
(not recomputed here -- this script only adds the rule-based series, it
doesn't re-run any LLM scoring). The rule-based values come from
eval/baselines/scoring_nonllm.py's own printed "Recall by explicitness
level" (identical for rulebased_cpsat and rulebased_greedy, since both
share the exact same extractor).

Usage (from the project root):
    venv/bin/python3 eval/baselines/plot_fig2_with_rulebased.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

OUT_DIR = Path(__file__).parent / "eval_outputs_nonllm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "gemini-2.5-flash-lite": "Gemini 2.5\nFlash-Lite", "gpt-oss-120b": "GPT-OSS\n120B",
    "gpt-oss-20b": "GPT-OSS\n20B", "llama-3.3-70b": "Llama 3.3\n70B",
    "mistral-small-3.2-24b": "Mistral Small\n24B", "rule_based": "Rule-based",
}
MODEL_ORDER = ["gemini-2.5-flash-lite", "gpt-oss-120b", "gpt-oss-20b", "llama-3.3-70b", "mistral-small-3.2-24b"]
MODEL_COLORS = {
    "gemini-2.5-flash-lite": "#3569A8", "gpt-oss-120b": "#28A69A", "gpt-oss-20b": "#E99A43",
    "llama-3.3-70b": "#8D6A9F", "mistral-small-3.2-24b": "#B23A48",
    "rule_based": "#4D4D4D",  # neutral gray -- the one non-LLM series, deliberately not a 6th "model hue"
}

# From the paper's published Fig. 2 (each model at its own best strategy).
RECALL_LLMS = {
    "gemini-2.5-flash-lite": {1: 1.000, 2: 0.981, 3: 0.996, 4: 0.901},
    "gpt-oss-120b":          {1: 1.000, 2: 0.998, 3: 0.991, 4: 0.887},
    "gpt-oss-20b":           {1: 0.990, 2: 0.981, 3: 0.987, 4: 0.858},
    "llama-3.3-70b":         {1: 1.000, 2: 1.000, 3: 0.996, 4: 0.929},
    "mistral-small-3.2-24b": {1: 1.000, 2: 0.983, 3: 1.000, 4: 0.900},
}
# From eval/baselines/scoring_nonllm.py's own output (rulebased_cpsat ==
# rulebased_greedy here, same extractor feeding both).
RECALL_RULE_BASED = {1: 0.9524, 2: 0.9238, 3: 0.6909, 4: 0.3649}


def _plot(model_order, model_colors, ylim, yticks, filename, title_suffix):
    data = {m: RECALL_LLMS[m] for m in model_order if m != "rule_based"}
    if "rule_based" in model_order:
        data["rule_based"] = RECALL_RULE_BASED
    df = pd.DataFrame(data).T.reindex(model_order)
    df.columns = [f"L{lvl}" for lvl in df.columns]
    plot_df = df.rename(index=MODEL_LABELS).T

    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_df.plot.bar(ax=ax, color=[model_colors[m] for m in model_order], width=0.82,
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
    handles = [plt.Rectangle((0, 0), 1, 1, color=model_colors[m]) for m in model_order]
    fig.legend(handles, [MODEL_LABELS[m].replace(chr(10), " ") for m in model_order], loc="upper center",
               bbox_to_anchor=(0.5, 1.01), ncol=len(model_order), frameon=True, fontsize=8.8, columnspacing=1.0)
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# Full comparison -- floor raised to 0.3, just below the global minimum
# (rule-based L4 = 0.365), NOT to 0.85 like the LLM-only chart: that would
# clip the rule-based L3/L4 bars off-chart entirely. This is as "zoomed" as
# the chart can get without losing any bar.
_plot(MODEL_ORDER + ["rule_based"], MODEL_COLORS, ylim=(0.3, 1.03), yticks=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
      filename="recall_by_level_with_rulebased_full.png", title_suffix=" -- all methods")

# Original 5-LLM-only view, unchanged scale -- still the right chart for
# comparing the LLMs against each other.
_plot(MODEL_ORDER, MODEL_COLORS, ylim=(0.85, 1.03), yticks=[0.85, 0.90, 0.95, 1.00],
      filename="recall_by_level_llms_zoomed.png", title_suffix=" -- LLMs only")
