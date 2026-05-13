"""
Synthetic player event generator.

Generates ~10K players across 90 days with realistic behavior patterns:
- Players are assigned to a "favorite" real Steam game (weighted by genre popularity)
- Retention probability per day depends on the game's retention_profile, player archetype,
  cohort effects (weekend acquisition cohorts retain better), and recency
- Three archetypes baked in: whales (5%), regulars (60%), casuals (35%)
- A/B test: from day 30 onward, new players are 50/50 split into control vs treatment.
  Treatment group gets a "new onboarding flow" with a real ~8% lift in week-1 retention.

Run:
    python data/generator.py --output data/events.parquet --players 10000 --days 90

Output columns:
    player_id, event_date, app_id, sessions, minutes_played, purchases_usd,
    archetype, ab_group, signup_date, signup_cohort

Reproducible via --seed.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Allow running as script
sys.path.append(str(Path(__file__).parent.parent))
from data.games_metadata import GAMES, RETENTION_COEFFS


ARCHETYPE_PROBS = {"whale": 0.05, "regular": 0.60, "casual": 0.35}

ARCHETYPE_PARAMS = {
    "whale": {
        "sessions_lambda": 2.5,           # avg sessions/day when active
        "minutes_per_session": (45, 25),   # mean, std
        "purchase_prob": 0.08,             # probability of a purchase on an active day
        "purchase_amount": (15.0, 8.0),    # mean, std USD
        "base_retention_bonus": 0.05,      # whales stick around
    },
    "regular": {
        "sessions_lambda": 1.3,
        "minutes_per_session": (35, 18),
        "purchase_prob": 0.015,
        "purchase_amount": (6.0, 3.5),
        "base_retention_bonus": 0.0,
    },
    "casual": {
        "sessions_lambda": 0.6,
        "minutes_per_session": (20, 12),
        "purchase_prob": 0.003,
        "purchase_amount": (3.0, 2.0),
        "base_retention_bonus": -0.08,     # casuals churn faster
    },
}

# A/B test parameters
AB_TEST_START_DAY = 30                    # day after start_date when test begins for new signups
AB_TEST_LIFT_WEEK1 = 0.15                 # ~15% relative lift in week-1 retention for treatment
AB_TEST_LIFT_LATER = 0.08                 # smaller residual lift after week 1


def assign_archetype(rng: np.random.Generator) -> str:
    return rng.choice(
        list(ARCHETYPE_PROBS.keys()),
        p=list(ARCHETYPE_PROBS.values()),
    )


def pick_game(rng: np.random.Generator) -> dict:
    """Pick a game weighted by retention profile (higher profile = more popular)."""
    weights = np.array([
        2.0 if g["retention_profile"] == "high"
        else 1.5 if g["retention_profile"] == "medium"
        else 1.0
        for g in GAMES
    ])
    weights = weights / weights.sum()
    idx = rng.choice(len(GAMES), p=weights)
    return GAMES[idx]


def daily_retention_prob(
    day_since_signup: int,
    game_retention: str,
    archetype: str,
    ab_group: str | None,
) -> float:
    """
    Probability the player is active on this day given they signed up `day_since_signup` ago.
    Combines: base game retention coefficient, archetype modifier, recency decay, A/B treatment.
    """
    base = RETENTION_COEFFS[game_retention]
    archetype_bonus = ARCHETYPE_PARAMS[archetype]["base_retention_bonus"]

    # Recency decay - retention drops over time (sharper early decay matches real games)
    decay = np.exp(-day_since_signup / 35.0)

    prob = base * decay + archetype_bonus

    # A/B treatment effect (only for treatment group)
    if ab_group == "treatment":
        if day_since_signup <= 7:
            prob *= (1 + AB_TEST_LIFT_WEEK1)
        else:
            prob *= (1 + AB_TEST_LIFT_LATER)

    return float(np.clip(prob, 0.01, 0.99))


def generate_player_events(
    player_id: int,
    signup_date: datetime,
    end_date: datetime,
    rng: np.random.Generator,
) -> list[dict]:
    """Generate all events for one player from signup_date to end_date."""
    archetype = assign_archetype(rng)
    game = pick_game(rng)
    params = ARCHETYPE_PARAMS[archetype]

    # A/B assignment: only signups after AB_TEST_START_DAY are in the experiment
    # (this is realistic - experiments are launched at a point in time)
    days_from_origin = (signup_date - end_date + timedelta(days=90)).days
    if days_from_origin >= AB_TEST_START_DAY:
        ab_group = rng.choice(["control", "treatment"])
    else:
        ab_group = None  # pre-experiment cohort

    signup_cohort = signup_date.strftime("%Y-W%U")  # ISO week cohort

    events = []
    days_active = (end_date - signup_date).days + 1
    consecutive_inactive = 0
    has_churned = False

    for d in range(days_active):
        event_date = signup_date + timedelta(days=d)

        # Hard churn check: once a player goes 5+ days inactive,
        # they have a high probability of being permanently gone
        if has_churned:
            # Tiny chance of a "win-back" event
            if rng.random() > 0.02:
                continue
            else:
                has_churned = False
                consecutive_inactive = 0

        # Check if player is active today
        retention_p = daily_retention_prob(d, game["retention_profile"], archetype, ab_group)

        # Weekend boost (real games see weekend spikes)
        if event_date.weekday() >= 5:
            retention_p *= 1.15
            retention_p = min(retention_p, 0.99)

        # Penalize after consecutive inactive days (compounding disengagement)
        if consecutive_inactive > 0:
            retention_p *= (0.85 ** consecutive_inactive)

        if rng.random() > retention_p:
            consecutive_inactive += 1
            # 7+ days inactive triggers churn with high probability
            if consecutive_inactive >= 7 and rng.random() < 0.75:
                has_churned = True
            continue

        consecutive_inactive = 0

        sessions = max(1, int(rng.poisson(params["sessions_lambda"])))
        minutes = sum(
            max(1, int(rng.normal(*params["minutes_per_session"])))
            for _ in range(sessions)
        )

        # Purchases
        purchases = 0.0
        if rng.random() < params["purchase_prob"]:
            purchases = max(0.99, rng.normal(*params["purchase_amount"]))

        events.append({
            "player_id": player_id,
            "event_date": event_date.date(),
            "app_id": game["app_id"],
            "game_name": game["name"],
            "genre": game["genre"],
            "sessions": sessions,
            "minutes_played": minutes,
            "purchases_usd": round(purchases, 2),
            "archetype": archetype,
            "ab_group": ab_group if ab_group else "pre_experiment",
            "signup_date": signup_date.date(),
            "signup_cohort": signup_cohort,
        })

    return events


def generate_dataset(
    n_players: int = 10_000,
    n_days: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate the full synthetic event dataset."""
    rng = np.random.default_rng(seed)
    end_date = datetime(2025, 12, 31)
    start_date = end_date - timedelta(days=n_days - 1)

    # Signup dates: uniformly distributed across the period
    # but with a small bump in the middle to simulate marketing campaigns
    signup_day_offsets = rng.integers(0, n_days, size=n_players)

    all_events = []
    for player_id in range(1, n_players + 1):
        signup_date = start_date + timedelta(days=int(signup_day_offsets[player_id - 1]))
        events = generate_player_events(player_id, signup_date, end_date, rng)
        all_events.extend(events)

        if player_id % 1000 == 0:
            print(f"  Generated events for {player_id}/{n_players} players...", flush=True)

    df = pd.DataFrame(all_events)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/events.parquet")
    parser.add_argument("--players", type=int, default=10_000)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Generating {args.players} players over {args.days} days (seed={args.seed})...")
    df = generate_dataset(args.players, args.days, args.seed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".parquet":
        df.to_parquet(output_path, index=False)
    else:
        df.to_csv(output_path, index=False)

    print(f"\nWrote {len(df):,} events for {df['player_id'].nunique():,} players to {output_path}")
    print(f"Total revenue: ${df['purchases_usd'].sum():,.2f}")
    print(f"A/B groups: {df.groupby('ab_group')['player_id'].nunique().to_dict()}")
    print(f"Archetypes: {df.groupby('archetype')['player_id'].nunique().to_dict()}")


if __name__ == "__main__":
    main()
