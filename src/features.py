"""
Feature engineering for the churn prediction model.

We define churn as: no activity for 14+ consecutive days as of the cutoff date.
Features are computed using only data from the player's first 14 days
(observation window), to predict whether they churn in the 14 days after that
(prediction window). This avoids target leakage.
"""

from datetime import timedelta
import pandas as pd
import numpy as np

OBSERVATION_DAYS = 14
PREDICTION_DAYS = 14


def build_features(events: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-player features and the churn label.

    Args:
        events: DataFrame from the generator with one row per active player-day.

    Returns:
        DataFrame indexed by player_id with feature columns and a `churned` label.
        Players who haven't been observable for the full prediction window are dropped.
    """
    events = events.sort_values(["player_id", "event_date"]).copy()
    max_date = events["event_date"].max()

    # Per-player: signup date and earliest activity
    player_meta = (
        events.groupby("player_id")
        .agg(
            signup_date=("signup_date", "first"),
            archetype=("archetype", "first"),
            ab_group=("ab_group", "first"),
            genre=("genre", "first"),
            game_name=("game_name", "first"),
        )
        .reset_index()
    )

    # Only keep players whose full observation+prediction window has elapsed
    player_meta["window_end"] = player_meta["signup_date"] + pd.Timedelta(days=OBSERVATION_DAYS + PREDICTION_DAYS)
    player_meta = player_meta[player_meta["window_end"] <= max_date].copy()

    feats = []
    for _, row in player_meta.iterrows():
        pid = row["player_id"]
        signup = row["signup_date"]
        obs_end = signup + pd.Timedelta(days=OBSERVATION_DAYS)
        pred_end = obs_end + pd.Timedelta(days=PREDICTION_DAYS)

        player_events = events[events["player_id"] == pid]
        obs_events = player_events[
            (player_events["event_date"] >= signup) & (player_events["event_date"] < obs_end)
        ]
        pred_events = player_events[
            (player_events["event_date"] >= obs_end) & (player_events["event_date"] < pred_end)
        ]

        if len(obs_events) == 0:
            # Player signed up but never returned in observation window
            # We still want them - they're high-churn risk
            active_days = 0
            total_sessions = 0
            total_minutes = 0
            total_spend = 0.0
            avg_session_len = 0.0
            days_since_last = OBSERVATION_DAYS
            weekend_share = 0.0
        else:
            active_days = obs_events["event_date"].nunique()
            total_sessions = int(obs_events["sessions"].sum())
            total_minutes = int(obs_events["minutes_played"].sum())
            total_spend = float(obs_events["purchases_usd"].sum())
            avg_session_len = total_minutes / max(total_sessions, 1)
            last_active = obs_events["event_date"].max()
            days_since_last = (obs_end - last_active).days - 1
            weekend_events = obs_events[obs_events["event_date"].dt.weekday >= 5]
            weekend_share = len(weekend_events) / max(len(obs_events), 1)

        # Churn label: no activity in prediction window
        churned = int(len(pred_events) == 0)

        feats.append({
            "player_id": pid,
            "archetype": row["archetype"],
            "ab_group": row["ab_group"],
            "genre": row["genre"],
            "active_days_obs": active_days,
            "total_sessions_obs": total_sessions,
            "total_minutes_obs": total_minutes,
            "total_spend_obs": total_spend,
            "avg_session_length": avg_session_len,
            "days_since_last_active": days_since_last,
            "weekend_share": weekend_share,
            "made_purchase": int(total_spend > 0),
            "churned": churned,
        })

    return pd.DataFrame(feats).set_index("player_id")


def split_features_labels(df: pd.DataFrame, drop_cols: list[str] | None = None):
    """Split a feature df into X (with one-hot encoding) and y."""
    drop_cols = drop_cols or []
    y = df["churned"]
    X = df.drop(columns=["churned"] + drop_cols)
    X = pd.get_dummies(X, columns=["archetype", "ab_group", "genre"], drop_first=True)
    return X, y
