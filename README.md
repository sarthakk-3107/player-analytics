# Player Behavior Analytics Platform

End-to-end player analytics pipeline on a hybrid dataset of real Steam game metadata with synthetic player events. Demonstrates cohort retention analysis, churn prediction, statistical A/B testing, and LLM-powered insight generation for stakeholder reporting.

**Built to demonstrate skills for data analytics / data science roles in gaming and consumer products.**

---

## Executive Summary

Three findings from analyzing ~5,000 simulated players across 90 days on 30 real Steam titles:

1. **Casual players churn 2x faster than whales** (31% vs 15% by day 28). Retention efforts should target the casual cohort within the first 7 days, where the leaky-bucket pattern is steepest.


2. **A new onboarding flow lifted Day-7 retention by +5.8% relative** (statistically significant, p = 0.001, n = 3,315). Effect was largest for whales (+17.5%) and weakest for casuals (+5.0%, not significant) — suggesting future rollouts should be segment-targeted rather than uniform.

3. **Churn prediction is workable with first-week behavioral features.** Logistic regression baseline hits ROC-AUC 0.81 on a 14-day prediction window, with `days_since_last_active` dominating feature importance — consistent with retention literature.

<img src="notebooks/fig_ab_segments.png" alt="A/B test results by archetype" width="650">

*The new onboarding flow lifted retention across all segments, but the effect varied 3x between whales (+17.5%) and casuals (+5.0%).*

---

---

## What's in here

```
player-analytics/
├── data/
│   ├── games_metadata.py       # 30 real Steam games (genre, year, price)
│   ├── generator.py            # Synthetic event generator with A/B test signal
│   └── events.parquet          # Generated dataset (run generator.py to create)
├── src/
│   ├── features.py             # Feature engineering for churn model
│   ├── models.py               # Logistic + Gradient Boosting churn models
│   ├── ab_test.py              # A/B test statistical analysis
│   ├── insights_api.py         # FastAPI + gpt-4o-mini insight generator
│   └── eval_insights.py        # LLM eval harness on 10 hand-graded cases
├── notebooks/
│   ├── 01_cohort_retention.py  # DAU, cohort heatmap, archetype/genre retention
│   ├── 02_churn_model.py       # Train + evaluate churn models
│   └── 03_ab_test.py           # A/B analysis + LLM insight generation
├── requirements.txt
├── .env.example
└── README.md
```

Notebooks are written as `.py` files with `# %%` cell markers. Open them in VS Code, PyCharm, or Jupyter directly — or convert with `jupytext --to ipynb notebooks/*.py`.

---

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. (Optional) For LLM insight generation, add your OpenAI key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

# 3. Generate the dataset (~30 seconds)
python data/generator.py --players 10000 --days 90

# 4. Run the analyses
python notebooks/01_cohort_retention.py
python notebooks/02_churn_model.py
python notebooks/03_ab_test.py

# 5. (Optional) Serve the insight API
uvicorn src.insights_api:app --reload --port 8000

# 6. (Optional) Run the LLM eval harness
python -m src.eval_insights
```

---

## Methodology

<img src="notebooks/fig_archetype_retention.png" alt="Retention by archetype" width="650">

*Day-N retention curves by player archetype. The leaky-bucket pattern is steepest in the first 7 days.*
### Data
Hybrid dataset: real Steam game metadata (30 titles spanning MMO, Competitive, RPG, Strategy, Indie, etc.) with synthetically generated player events. Synthetic generation lets us bake in a known A/B test signal to validate the analysis pipeline.


Event schema:
```
player_id, event_date, app_id, game_name, genre,
sessions, minutes_played, purchases_usd,
archetype, ab_group, signup_date, signup_cohort
```

Three player archetypes (whale 5% / regular 60% / casual 35%) with differentiated session frequency, spending, and retention profiles. Game-level retention scales with the real game's profile (MMOs retain better than indie titles).

### Churn model
<img src="notebooks/fig_model_curves.png" alt="Churn model ROC and PR curves" width="700">
- **Observation window**: days 0–14 from signup
- **Prediction window**: days 14–28
- **Label**: no activity in prediction window
- **Features**: session frequency, total minutes, spend, recency, weekend share, archetype, genre
- **Models**: Logistic Regression baseline + Gradient Boosting Classifier
- **Holdout**: 25% test set with stratified split
<img src="notebooks/fig_feature_importance.png" alt="Top features for churn prediction" width="600">

*Days since last activity dominates feature importance — typical of retention models.*

### A/B test
- **Treatment**: simulated "new onboarding flow" launched on day 30 to 50% of new signups
- **Primary metric**: Day-7 retention (two-proportion z-test)
- **Secondary**: Day-14 retention, Week-1 minutes, Week-1 revenue (Welch's t-test + bootstrap CIs)
- **Effect size**: Cohen's h for retention
- **Power analysis**: required-n calculation for 80% power at observed effect
- **Segment effects**: per-archetype lift analysis

### LLM insight generation

<img src="notebooks/fig_llm_output.png" alt="LLM-generated stakeholder insight" width="700">

*Example output: gpt-4o-mini converts raw statistical results into stakeholder-ready narrative with appropriate hedging on weak evidence.*

- **Model**: gpt-4o-mini via OpenAI API
- **I/O**: Pydantic-typed JSON in, structured JSON out (insight + action + caveats)
- **Prompt design**: explicit constraints on factual fidelity, hedging on weak evidence, anti-hype language
- **Eval**: 10 hand-graded test cases scored by an LLM judge on factual fidelity, hedging appropriateness, and action specificity

---

## What I'd build next
- True time-series cross-validation for the churn model (currently random split)
- Survival analysis (Cox proportional hazards) as a complement to binary churn classification
- Heterogeneous treatment effect estimation (causal forest) on the A/B data
- Sequential testing / always-valid p-values for the A/B framework
- Streaming/incremental feature pipeline rather than batch recomputation

---

## Notes on the synthetic data

The event generator is open and reproducible — you can read `data/generator.py` to see exactly what patterns are baked in. Being transparent about this matters: the analysis recovers signals we know exist, which validates the pipeline but doesn't claim to be a discovery on real player behavior. The same code would work on real telemetry with minimal changes.

---

## Tech
Python 3.10+ · pandas · numpy · scikit-learn · scipy · matplotlib · seaborn · FastAPI · Pydantic · OpenAI API (gpt-4o-mini)
