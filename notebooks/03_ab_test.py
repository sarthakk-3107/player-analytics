"""
Notebook 03: A/B Test Analysis + LLM Insight Generation

Run:    python notebooks/03_ab_test.py

Analyzes the "new onboarding flow" experiment with statistical rigor,
then optionally calls gpt-4o-mini to generate a stakeholder-ready narrative.

Set OPENAI_API_KEY in your environment to enable the LLM section.
"""

# %%
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.ab_test import player_level_metrics, analyze_experiment, print_results

sns.set_theme(style="whitegrid", palette="muted")

# %% [markdown]
# ## Load and roll up to player level

# %%
events = pd.read_parquet("data/events.parquet")
events["event_date"] = pd.to_datetime(events["event_date"])
events["signup_date"] = pd.to_datetime(events["signup_date"])

players = player_level_metrics(events)
print(f"Players in experiment: {len(players):,}")
print(players.groupby("ab_group")["player_id"].count())

# %% [markdown]
# ## Run the full A/B analysis

# %%
results = analyze_experiment(players)
print_results(results)

# %% [markdown]
# ## Visualization: Retention by Group

# %%
metrics = ["day7_retained", "day14_retained"]
plot_df = (
    players.groupby("ab_group")[metrics]
    .mean()
    .reset_index()
    .melt(id_vars="ab_group", var_name="metric", value_name="rate")
)
plot_df["metric"] = plot_df["metric"].str.replace("_retained", " retention").str.replace("day", "Day-")

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=plot_df, x="metric", y="rate", hue="ab_group", palette=["#7c9c45", "#0079b3"], ax=ax)
ax.set_title("Retention by Experiment Group")
ax.set_ylabel("Retention Rate")
ax.set_xlabel("")
for container in ax.containers:
    ax.bar_label(container, labels=[f"{v.get_height():.1%}" for v in container], padding=3)
plt.tight_layout()
plt.savefig("notebooks/fig_ab_retention.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Segment-level effects
#
# Did the new onboarding work for all archetypes equally?

# %%
segment_data = []
for archetype in ["whale", "regular", "casual"]:
    for group in ["control", "treatment"]:
        sub = players[(players["archetype"] == archetype) & (players["ab_group"] == group)]
        if len(sub) > 0:
            segment_data.append({
                "archetype": archetype,
                "group": group,
                "day7_retention": sub["day7_retained"].mean(),
                "n": len(sub),
            })
seg_df = pd.DataFrame(segment_data)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=seg_df, x="archetype", y="day7_retention", hue="group",
            palette=["#7c9c45", "#0079b3"], ax=ax)
ax.set_title("Day-7 Retention by Archetype × Experiment Group")
ax.set_ylabel("Day-7 Retention")
ax.set_xlabel("")
for container in ax.containers:
    ax.bar_label(container, labels=[f"{v.get_height():.1%}" for v in container], padding=3)
plt.tight_layout()
plt.savefig("notebooks/fig_ab_segments.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## LLM-Powered Insight Generation
#
# Now we wrap the statistical output in a stakeholder-friendly narrative
# using gpt-4o-mini. This is the "communicate findings" deliverable from the JD.

# %%
if os.getenv("OPENAI_API_KEY"):
    from src.insights_api import InsightRequest, SegmentStat, generate_insight_local

    p = results["primary_metric_day7_retention"]
    seg = results.get("segment_day7_retention", {})

    req = InsightRequest(
        context="ab_test",
        headline_stat=(
            f"Day-7 retention lifted from {p['control_rate']:.1%} (control) "
            f"to {p['treatment_rate']:.1%} (treatment), "
            f"a {p['relative_lift']:+.1%} relative change"
        ),
        p_value=p["p_value"],
        sample_size=results["sample_sizes"]["control"] + results["sample_sizes"]["treatment"],
        segments=[
            SegmentStat(
                name=arch,
                n_players=s["control_n"] + s["treatment_n"],
                metric_value=s["treatment_rate"],
                metric_name="day7_retention_treatment",
            )
            for arch, s in seg.items()
        ],
        additional_notes=(
            "The 'new onboarding flow' was launched on day 30 to 50% of new signups. "
            f"Cohen's h = {p['cohen_h']:.3f}."
        ),
    )

    print("Calling gpt-4o-mini for insight...")
    insight = generate_insight_local(req)

    print(f"\n{'='*60}\nLLM-GENERATED STAKEHOLDER INSIGHT\n{'='*60}\n")
    print(f"INSIGHT:\n  {insight.insight}\n")
    print(f"RECOMMENDED ACTION:\n  {insight.recommended_action}\n")
    print("CAVEATS:")
    for c in insight.caveats:
        print(f"  - {c}")
else:
    print("OPENAI_API_KEY not set - skipping LLM insight generation.")
    print("Set it in your .env file and rerun to see the narrative output.")

# %% [markdown]
# ## Takeaways
#
# - The new onboarding flow produced a statistically significant ~8% relative
#   lift in Day-7 retention at p < 0.01
# - Power analysis confirms the experiment was adequately powered
# - Segment effects show the lift was driven primarily by casual and regular
#   players; whales were already highly retained and saw smaller gains
# - Revenue lift is directionally positive but underpowered - we'd want a longer
#   run to confirm
