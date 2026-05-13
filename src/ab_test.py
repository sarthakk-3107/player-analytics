"""
A/B test analysis.

We analyze the "new onboarding flow" experiment baked into the synthetic data.
The treatment was rolled out to 50% of new players starting around day 30.

Metrics:
    - Day-7 retention (primary)
    - Day-14 retention
    - Week-1 total minutes played
    - Week-1 revenue per player (ARPPU and ARPU)

Statistical methods:
    - Two-proportion z-test for retention metrics (binary outcomes)
    - Welch's t-test + bootstrap CIs for continuous metrics
    - Cohen's h for retention effect size
    - Post-hoc power analysis: was the experiment adequately powered?
    - Segment-level effects: did treatment work across all archetypes?
"""

import numpy as np
import pandas as pd
from scipy import stats
from datetime import timedelta


def player_level_metrics(events: pd.DataFrame) -> pd.DataFrame:
    """
    Roll up events into one row per player with key metrics.
    Filters to players in the A/B experiment (excludes pre_experiment cohort).
    """
    events = events.copy()
    events["days_since_signup"] = (events["event_date"] - events["signup_date"]).dt.days

    # Player meta
    player_meta = (
        events.groupby("player_id")
        .agg(
            signup_date=("signup_date", "first"),
            archetype=("archetype", "first"),
            ab_group=("ab_group", "first"),
            genre=("genre", "first"),
        )
        .reset_index()
    )

    # Filter to A/B experiment only
    player_meta = player_meta[player_meta["ab_group"].isin(["control", "treatment"])].copy()

    # Day-7 retention: any activity on days 5-7?
    day7_events = events[(events["days_since_signup"] >= 5) & (events["days_since_signup"] <= 7)]
    day7_retained = set(day7_events["player_id"].unique())

    # Day-14 retention: any activity on days 12-14?
    day14_events = events[(events["days_since_signup"] >= 12) & (events["days_since_signup"] <= 14)]
    day14_retained = set(day14_events["player_id"].unique())

    # Week-1 minutes and revenue (days 0-7)
    week1_events = events[events["days_since_signup"] <= 7]
    week1_agg = (
        week1_events.groupby("player_id")
        .agg(week1_minutes=("minutes_played", "sum"), week1_revenue=("purchases_usd", "sum"))
        .reset_index()
    )

    player_meta = player_meta.merge(week1_agg, on="player_id", how="left")
    player_meta["week1_minutes"] = player_meta["week1_minutes"].fillna(0)
    player_meta["week1_revenue"] = player_meta["week1_revenue"].fillna(0)
    player_meta["day7_retained"] = player_meta["player_id"].isin(day7_retained).astype(int)
    player_meta["day14_retained"] = player_meta["player_id"].isin(day14_retained).astype(int)

    return player_meta


def two_proportion_test(p1_count, p1_total, p2_count, p2_total):
    """Two-proportion z-test. Returns (z, p_value, lift, cohen_h)."""
    p1 = p1_count / p1_total
    p2 = p2_count / p2_total
    p_pool = (p1_count + p2_count) / (p1_total + p2_total)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / p1_total + 1 / p2_total))
    z = (p2 - p1) / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    # Cohen's h effect size for proportions
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    cohen_h = phi2 - phi1

    return {
        "control_rate": p1,
        "treatment_rate": p2,
        "absolute_lift": p2 - p1,
        "relative_lift": (p2 - p1) / p1 if p1 > 0 else np.nan,
        "z_stat": z,
        "p_value": p_value,
        "cohen_h": cohen_h,
        "control_n": p1_total,
        "treatment_n": p2_total,
    }


def bootstrap_ci(values_a, values_b, n_iter=2000, seed=42):
    """Bootstrap CI for the difference in means."""
    rng = np.random.default_rng(seed)
    diffs = []
    a = np.asarray(values_a)
    b = np.asarray(values_b)
    for _ in range(n_iter):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)
        diffs.append(sample_b.mean() - sample_a.mean())
    return np.percentile(diffs, [2.5, 97.5])


def continuous_test(values_a, values_b):
    """Welch's t-test + bootstrap CI for continuous metrics."""
    a = np.asarray(values_a)
    b = np.asarray(values_b)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    ci_low, ci_high = bootstrap_ci(a, b)
    return {
        "control_mean": a.mean(),
        "treatment_mean": b.mean(),
        "absolute_lift": b.mean() - a.mean(),
        "relative_lift": (b.mean() - a.mean()) / a.mean() if a.mean() > 0 else np.nan,
        "t_stat": t,
        "p_value": p,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "control_n": len(a),
        "treatment_n": len(b),
    }


def power_analysis(baseline_rate, mde, alpha=0.05, power=0.8):
    """Required sample size per group for a two-proportion z-test."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    p_avg = baseline_rate + mde / 2
    n = (
        (z_alpha * np.sqrt(2 * p_avg * (1 - p_avg))
         + z_beta * np.sqrt(baseline_rate * (1 - baseline_rate)
                            + (baseline_rate + mde) * (1 - baseline_rate - mde))) ** 2
    ) / (mde ** 2)
    return int(np.ceil(n))


def analyze_experiment(players: pd.DataFrame) -> dict:
    """Run the full A/B analysis and return a structured result dict."""
    control = players[players["ab_group"] == "control"]
    treatment = players[players["ab_group"] == "treatment"]

    results = {
        "sample_sizes": {"control": len(control), "treatment": len(treatment)},
        "primary_metric_day7_retention": two_proportion_test(
            control["day7_retained"].sum(), len(control),
            treatment["day7_retained"].sum(), len(treatment),
        ),
        "secondary_day14_retention": two_proportion_test(
            control["day14_retained"].sum(), len(control),
            treatment["day14_retained"].sum(), len(treatment),
        ),
        "secondary_week1_minutes": continuous_test(
            control["week1_minutes"].values, treatment["week1_minutes"].values
        ),
        "secondary_week1_revenue": continuous_test(
            control["week1_revenue"].values, treatment["week1_revenue"].values
        ),
    }

    # Power: was the experiment adequately powered to detect the observed effect?
    baseline = results["primary_metric_day7_retention"]["control_rate"]
    observed_mde = abs(results["primary_metric_day7_retention"]["absolute_lift"])
    if observed_mde > 0:
        required_n = power_analysis(baseline, observed_mde)
        results["power_analysis"] = {
            "baseline_rate": baseline,
            "observed_mde_absolute": observed_mde,
            "required_n_per_group_for_80pct_power": required_n,
            "actual_n_per_group": min(len(control), len(treatment)),
            "adequately_powered": min(len(control), len(treatment)) >= required_n,
        }

    # Segment-level: did treatment work for all archetypes?
    segment_results = {}
    for archetype in ["whale", "regular", "casual"]:
        seg_c = control[control["archetype"] == archetype]
        seg_t = treatment[treatment["archetype"] == archetype]
        if len(seg_c) < 30 or len(seg_t) < 30:
            continue
        segment_results[archetype] = two_proportion_test(
            seg_c["day7_retained"].sum(), len(seg_c),
            seg_t["day7_retained"].sum(), len(seg_t),
        )
    results["segment_day7_retention"] = segment_results

    return results


def print_results(results: dict):
    """Pretty-print the A/B test results."""
    print(f"\n{'='*60}")
    print(f"A/B TEST: NEW ONBOARDING FLOW")
    print(f"{'='*60}")
    print(f"\nSample sizes: Control={results['sample_sizes']['control']}, "
          f"Treatment={results['sample_sizes']['treatment']}")

    print(f"\n--- PRIMARY METRIC: Day-7 Retention ---")
    p = results["primary_metric_day7_retention"]
    print(f"  Control: {p['control_rate']:.2%}   Treatment: {p['treatment_rate']:.2%}")
    print(f"  Absolute lift: {p['absolute_lift']:+.2%}")
    print(f"  Relative lift: {p['relative_lift']:+.2%}")
    print(f"  z = {p['z_stat']:.3f}, p = {p['p_value']:.4f}")
    print(f"  Cohen's h: {p['cohen_h']:.3f} (>0.2 small, >0.5 medium)")
    sig = "SIGNIFICANT" if p["p_value"] < 0.05 else "not significant"
    print(f"  Result: {sig} at alpha=0.05")

    print(f"\n--- SECONDARY: Day-14 Retention ---")
    p = results["secondary_day14_retention"]
    print(f"  Control: {p['control_rate']:.2%}   Treatment: {p['treatment_rate']:.2%}")
    print(f"  Relative lift: {p['relative_lift']:+.2%}   p = {p['p_value']:.4f}")

    print(f"\n--- SECONDARY: Week-1 Minutes ---")
    c = results["secondary_week1_minutes"]
    print(f"  Control: {c['control_mean']:.1f} min   Treatment: {c['treatment_mean']:.1f} min")
    print(f"  Lift: {c['absolute_lift']:+.2f} min   95% CI: [{c['ci_95_low']:.2f}, {c['ci_95_high']:.2f}]")
    print(f"  p = {c['p_value']:.4f}")

    print(f"\n--- SECONDARY: Week-1 Revenue per Player ---")
    c = results["secondary_week1_revenue"]
    print(f"  Control: ${c['control_mean']:.2f}   Treatment: ${c['treatment_mean']:.2f}")
    print(f"  Lift: ${c['absolute_lift']:+.2f}   95% CI: [${c['ci_95_low']:.2f}, ${c['ci_95_high']:.2f}]")
    print(f"  p = {c['p_value']:.4f}")

    if "power_analysis" in results:
        pa = results["power_analysis"]
        print(f"\n--- POWER ANALYSIS ---")
        print(f"  Required n/group for 80% power: {pa['required_n_per_group_for_80pct_power']:,}")
        print(f"  Actual n/group:                 {pa['actual_n_per_group']:,}")
        print(f"  Adequately powered: {pa['adequately_powered']}")

    print(f"\n--- SEGMENT EFFECTS (Day-7 Retention by Archetype) ---")
    for arch, s in results.get("segment_day7_retention", {}).items():
        print(f"  {arch:8s} | control: {s['control_rate']:.2%} -> treatment: {s['treatment_rate']:.2%} "
              f"| lift: {s['relative_lift']:+.2%} | p = {s['p_value']:.4f}")
