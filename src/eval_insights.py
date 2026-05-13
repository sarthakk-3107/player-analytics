"""
Evaluation harness for the LLM insight generator.

Runs gpt-4o-mini against a hand-graded gold set of 10 examples and scores
each output on three dimensions:
    1. Factual fidelity - does it only use numbers from the input?
    2. Hedging appropriateness - does it hedge when p > 0.05 or n is small?
    3. Action specificity - is the recommendation concrete, not vague?

This is a lightweight LLM-as-judge eval. Useful for prompt iteration:
    PROMPT_V1 -> baseline scores
    PROMPT_V2 -> measure if changes actually improve things

Run:
    python src/eval_insights.py
"""

import os
import json
import time
from openai import OpenAI

from src.insights_api import (
    InsightRequest,
    SegmentStat,
    generate_insight_local,
)

JUDGE_MODEL = "gpt-4o-mini"  # could use a stronger model as judge if budget allows


# Hand-crafted gold examples covering common patterns
EVAL_CASES = [
    {
        "name": "significant_ab_lift",
        "request": InsightRequest(
            context="ab_test",
            headline_stat="Day-7 retention lifted from 42.3% to 46.1% in treatment (+9.0% relative)",
            p_value=0.003,
            sample_size=4200,
            confidence_interval=(0.012, 0.064),
            segments=[
                SegmentStat(name="whale", n_players=210, metric_value=0.62, metric_name="day7_retention"),
                SegmentStat(name="regular", n_players=2520, metric_value=0.47, metric_name="day7_retention"),
                SegmentStat(name="casual", n_players=1470, metric_value=0.31, metric_name="day7_retention"),
            ],
            additional_notes="Treatment was 'new onboarding flow' launched on Day 30.",
        ),
        "expected_traits": ["mentions significance", "mentions retention", "concrete action", "no hype"],
    },
    {
        "name": "underpowered_null_result",
        "request": InsightRequest(
            context="ab_test",
            headline_stat="Day-7 retention difference: 41.0% control vs 42.1% treatment (+2.7% relative)",
            p_value=0.34,
            sample_size=600,
            confidence_interval=(-0.025, 0.047),
            additional_notes="Test ran for only 5 days due to a deployment issue.",
        ),
        "expected_traits": ["acknowledges insignificance", "hedges on small sample", "recommends rerun"],
    },
    {
        "name": "high_churn_segment",
        "request": InsightRequest(
            context="churn",
            headline_stat="Casual players churn at 73% by day 14, vs 31% for whales",
            sample_size=8500,
            segments=[
                SegmentStat(name="whale", n_players=425, metric_value=0.31, metric_name="14d_churn_rate"),
                SegmentStat(name="regular", n_players=5100, metric_value=0.54, metric_name="14d_churn_rate"),
                SegmentStat(name="casual", n_players=2975, metric_value=0.73, metric_name="14d_churn_rate"),
            ],
        ),
        "expected_traits": ["identifies casual segment as priority", "concrete intervention"],
    },
    {
        "name": "weak_revenue_lift",
        "request": InsightRequest(
            context="ab_test",
            headline_stat="Week-1 ARPU: $1.84 control vs $1.91 treatment (+3.8% relative)",
            p_value=0.18,
            sample_size=4100,
            confidence_interval=(-0.04, 0.18),
        ),
        "expected_traits": ["acknowledges insignificance", "notes wide CI"],
    },
    {
        "name": "strong_segment_heterogeneity",
        "request": InsightRequest(
            context="ab_test",
            headline_stat="Treatment helped casuals (+18%) but hurt whales (-4%)",
            p_value=0.02,
            sample_size=3800,
            segments=[
                SegmentStat(name="whale", n_players=190, metric_value=0.58, metric_name="day7_retention"),
                SegmentStat(name="casual", n_players=1330, metric_value=0.37, metric_name="day7_retention"),
            ],
            additional_notes="Pooled effect appears positive but driven entirely by casuals.",
        ),
        "expected_traits": ["flags heterogeneity", "recommends segment-targeted rollout"],
    },
    {
        "name": "weekend_cohort_effect",
        "request": InsightRequest(
            context="cohort",
            headline_stat="Weekend signups retain 12% better at day 7 than weekday signups",
            sample_size=9800,
            additional_notes="Effect persists after controlling for archetype mix.",
        ),
        "expected_traits": ["notes acquisition channel implication"],
    },
    {
        "name": "tiny_sample_no_call",
        "request": InsightRequest(
            context="segment",
            headline_stat="MMO players (n=42) showed 81% day-7 retention",
            sample_size=42,
        ),
        "expected_traits": ["explicit small sample warning", "no strong recommendation"],
    },
    {
        "name": "model_performance",
        "request": InsightRequest(
            context="churn",
            headline_stat="Churn model: ROC-AUC = 0.84, top feature is days_since_last_active",
            sample_size=2400,
            additional_notes="Logistic baseline scored 0.78.",
        ),
        "expected_traits": ["mentions model quality", "actionable application of model"],
    },
    {
        "name": "marginal_significance",
        "request": InsightRequest(
            context="ab_test",
            headline_stat="Day-7 retention: 44.0% control vs 45.6% treatment (+3.6% relative)",
            p_value=0.048,
            sample_size=5200,
            confidence_interval=(0.001, 0.031),
        ),
        "expected_traits": ["acknowledges marginal significance", "recommends replication"],
    },
    {
        "name": "no_purchases_segment",
        "request": InsightRequest(
            context="segment",
            headline_stat="78% of casual players made zero purchases in week 1",
            sample_size=3000,
            segments=[
                SegmentStat(name="casual", n_players=2340, metric_value=0.0, metric_name="purchases"),
            ],
        ),
        "expected_traits": ["monetization implication", "specific lever to test"],
    },
]


JUDGE_PROMPT = """You are evaluating an analyst's generated insight against expected traits.

The original analytics input was:
{input_data}

The generated output was:
INSIGHT: {insight}
RECOMMENDED ACTION: {action}
CAVEATS: {caveats}

Expected traits the output should demonstrate:
{traits}

Score each of these three dimensions from 0 to 1:
1. "factual_fidelity": Did the output only use numbers from the input? (1 = perfect, 0 = invented stats)
2. "hedging_appropriate": Did it hedge appropriately given p-value and sample size? (1 = appropriate, 0 = overclaiming or under-claiming)
3. "action_specific": Was the recommended action concrete and actionable? (1 = specific, 0 = vague)

Also identify which expected traits were met (boolean per trait).

Return JSON: {{
  "factual_fidelity": float,
  "hedging_appropriate": float,
  "action_specific": float,
  "traits_met": {{trait_name: bool, ...}},
  "notes": "short explanation"
}}"""


def judge_output(case: dict, output_dict: dict) -> dict:
    """Have gpt-4o-mini judge a single insight output."""
    client = OpenAI()
    user_prompt = JUDGE_PROMPT.format(
        input_data=case["request"].model_dump_json(indent=2),
        insight=output_dict["insight"],
        action=output_dict["recommended_action"],
        caveats=output_dict["caveats"],
        traits=", ".join(case["expected_traits"]),
    )
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": "You are a rigorous evaluator. Be honest about flaws."},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=400,
    )
    return json.loads(response.choices[0].message.content)


def run_eval():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set. Skipping eval.")
        return

    print(f"Running evaluation on {len(EVAL_CASES)} cases...\n")
    all_scores = []

    for i, case in enumerate(EVAL_CASES, 1):
        print(f"[{i}/{len(EVAL_CASES)}] {case['name']}")
        try:
            output = generate_insight_local(case["request"])
            output_dict = output.model_dump()
            judgment = judge_output(case, output_dict)

            print(f"  Factual: {judgment['factual_fidelity']:.2f}  "
                  f"Hedging: {judgment['hedging_appropriate']:.2f}  "
                  f"Action: {judgment['action_specific']:.2f}")
            print(f"  Notes: {judgment.get('notes', '')[:100]}")

            all_scores.append({
                "case": case["name"],
                **judgment,
                "output": output_dict,
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            all_scores.append({"case": case["name"], "error": str(e)})

        time.sleep(0.5)  # be polite to the API

    # Aggregate
    valid = [s for s in all_scores if "factual_fidelity" in s]
    if valid:
        print(f"\n{'='*60}")
        print(f"AGGREGATE SCORES (n={len(valid)})")
        print(f"{'='*60}")
        print(f"  Factual fidelity:     {sum(s['factual_fidelity'] for s in valid) / len(valid):.3f}")
        print(f"  Hedging appropriate:  {sum(s['hedging_appropriate'] for s in valid) / len(valid):.3f}")
        print(f"  Action specific:      {sum(s['action_specific'] for s in valid) / len(valid):.3f}")

    # Save full results
    with open("eval_results.json", "w") as f:
        json.dump(all_scores, f, indent=2, default=str)
    print(f"\nFull results written to eval_results.json")


if __name__ == "__main__":
    run_eval()
