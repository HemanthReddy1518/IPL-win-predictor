"""Build ball-by-ball run-chase features from the cleaned IPL data."""

import pandas as pd

TOTAL_BALLS = 120
TOTAL_WICKETS = 10

CATEGORICAL_FEATURES = ["batting_team", "bowling_team", "city"]
NUMERIC_FEATURES = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "result"


def completed_matches(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Return matches with a normal result and a full-length chase, plus the chase target.

    Excludes ties, no-results and rain-affected (D/L) matches, whose targets are not
    first-innings total + 1.
    """
    valid = matches[matches["result"].isin(["runs", "wickets"]) & matches["winner"].notna()]
    if "method" in valid.columns:
        valid = valid[valid["method"].isna()]

    first_innings = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id")["total_runs"].sum()
        .rename("first_innings_score")
    )
    valid = valid.join(first_innings, on="id", how="inner")
    valid["target"] = valid["first_innings_score"] + 1
    return valid


def build_chase_features(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """One row per second-innings delivery with the match state after that ball.

    Only rows where the chase is still undecided are kept (runs, balls and wickets
    all remaining), so every row is a genuine prediction point.
    """
    info = completed_matches(matches, deliveries)[["id", "season", "city", "winner", "target"]]

    chase = deliveries[deliveries["inning"] == 2].merge(info, left_on="match_id", right_on="id")
    chase = chase.sort_values(["match_id", "over", "ball"], kind="stable").reset_index(drop=True)

    by_match = chase.groupby("match_id")
    chase["current_score"] = by_match["total_runs"].cumsum()
    chase["balls_bowled"] = by_match["legal_ball"].cumsum()
    chase["wickets_fallen"] = by_match["is_wicket"].cumsum()

    chase["runs_left"] = chase["target"] - chase["current_score"]
    chase["balls_left"] = TOTAL_BALLS - chase["balls_bowled"]
    chase["wickets_left"] = TOTAL_WICKETS - chase["wickets_fallen"]

    in_progress = (
        (chase["balls_bowled"] > 0) & (chase["balls_left"] > 0)
        & (chase["runs_left"] > 0) & (chase["wickets_left"] > 0)
    )
    chase = chase[in_progress].copy()

    chase["crr"] = chase["current_score"] / chase["balls_bowled"] * 6
    chase["rrr"] = chase["runs_left"] / chase["balls_left"] * 6
    chase[TARGET] = (chase["batting_team"] == chase["winner"]).astype(int)
    return chase


def match_state(batting_team: str, bowling_team: str, city: str, target: int,
                score: int, overs: int, balls: int, wickets: int) -> pd.DataFrame:
    """Single-row feature frame for a chase situation, e.g. 119/4 after 13.1 overs.

    `overs` is completed overs and `balls` the legal balls bowled in the current over.
    """
    balls_bowled = overs * 6 + balls
    if not 0 < balls_bowled < TOTAL_BALLS:
        raise ValueError("Situation must be after the first ball and before the last.")
    if not 0 <= wickets < TOTAL_WICKETS or score >= target:
        raise ValueError("Chase is already decided.")

    runs_left = target - score
    balls_left = TOTAL_BALLS - balls_bowled
    return pd.DataFrame([{
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": city,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": TOTAL_WICKETS - wickets,
        "target": target,
        "crr": score / balls_bowled * 6,
        "rrr": runs_left / balls_left * 6,
    }])[FEATURES]
