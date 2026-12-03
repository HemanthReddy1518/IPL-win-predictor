"""Build ball-by-ball run-chase features from the cleaned IPL data."""

import numpy as np
import pandas as pd

TOTAL_BALLS = 120
TOTAL_WICKETS = 10

CATEGORICAL_FEATURES = ["batting_team", "bowling_team", "city"]
NUMERIC_FEATURES = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
PLAYER_FEATURES = ["bat_edge", "attack_edge", "bowler_econ"]
MODEL_FEATURES = NUMERIC_FEATURES + PLAYER_FEATURES
TARGET = "result"
MAX_OVERS_PER_BOWLER = 4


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
    # Players involved in the *next* delivery: the batters at the crease and the bowler
    # the defending side has chosen, i.e. what a viewer knows before the next ball.
    for col, source in [("striker", "batter"), ("non_striker_next", "non_striker"), ("bowler_next", "bowler")]:
        chase[col] = by_match[source].shift(-1)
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


def scoreboard_state(target: int, score: int, overs: int, balls: int, wickets: int) -> dict:
    """Match-state features from a scoreboard, e.g. 119/4 after 13.1 overs chasing 181.

    `overs` is completed overs and `balls` the legal balls bowled in the current over.
    """
    balls_bowled = overs * 6 + balls
    if not 0 < balls_bowled < TOTAL_BALLS:
        raise ValueError("Situation must be after the first ball and before the last.")
    if not 0 <= wickets < TOTAL_WICKETS or not 0 <= score < target:
        raise ValueError("Chase is already decided.")
    runs_left = target - score
    balls_left = TOTAL_BALLS - balls_bowled
    return {
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": TOTAL_WICKETS - wickets,
        "target": target,
        "crr": score / balls_bowled * 6,
        "rrr": runs_left / balls_left * 6,
    }


def player_edges(crease_sr: float, attack_econ: float, balls_left, league: dict) -> tuple:
    """Convert ratings into runs over the rest of the chase.

    bat_edge:    extra runs the batters at the crease are expected to score versus
                 league-average batters, if they faced every remaining ball.
    attack_edge: runs the remaining attack is expected to save versus a
                 league-average attack over the remaining balls.
    """
    bat_edge = (crease_sr - league["bat_sr"]) / 100 * balls_left
    attack_edge = (league["bowl_econ"] - attack_econ) / 6 * balls_left
    return bat_edge, attack_edge


def add_player_features(chase: pd.DataFrame, batting: pd.DataFrame, bowling: pd.DataFrame,
                        defaults: dict) -> pd.DataFrame:
    """Attach pre-match player ratings to each chase state.

    * ``crease_sr`` / ``crease_avg``: mean strike rate and average of the two batters at the crease.
    * ``bowler_econ`` / ``bowler_sr``: economy and balls-per-wicket of the bowler of the next ball.
    * ``attack_econ``: economy of the defending attack, weighted by each bowler's overs still
      available (4 per bowler), so it reflects who is left to bowl.
    * ``bat_edge`` / ``attack_edge``: the crease and attack ratings expressed as runs over the
      balls left (see ``player_edges``). These are the player features the model uses.

    `batting` and `bowling` come from ``src.ratings.pre_match_ratings``; players with no
    history get the league-average `defaults`.
    """
    chase = chase.copy()
    bat = batting.set_index(["match_id", "player"])
    bowl = bowling.set_index(["match_id", "player"])

    def lookup(table, player_col, rating):
        keys = pd.MultiIndex.from_arrays([chase["match_id"], chase[player_col]])
        return table[rating].reindex(keys).fillna(defaults[rating]).to_numpy()

    chase["crease_sr"] = (lookup(bat, "striker", "bat_sr") + lookup(bat, "non_striker_next", "bat_sr")) / 2
    chase["crease_avg"] = (lookup(bat, "striker", "bat_avg") + lookup(bat, "non_striker_next", "bat_avg")) / 2
    chase["bowler_econ"] = lookup(bowl, "bowler_next", "bowl_econ")
    chase["bowler_sr"] = lookup(bowl, "bowler_next", "bowl_sr")

    # Remaining-quota-weighted economy of the attack used in this innings
    attack = np.empty(len(chase))
    for match_id, rows in chase.groupby("match_id", sort=False).indices.items():
        sub = chase.iloc[rows]
        bowlers = sub["bowler"].unique()
        econ = np.array([bowl["bowl_econ"].get((match_id, b), defaults["bowl_econ"]) for b in bowlers])
        position = {b: i for i, b in enumerate(bowlers)}
        bowled = np.zeros(len(bowlers))
        for k, (bowler, legal) in enumerate(zip(sub["bowler"].to_numpy(), sub["legal_ball"].to_numpy())):
            bowled[position[bowler]] += legal
            remaining = np.clip(MAX_OVERS_PER_BOWLER * 6 - bowled, 0, None)
            attack[rows[k]] = (econ * remaining).sum() / remaining.sum() if remaining.sum() else econ.mean()
    chase["attack_econ"] = attack
    chase["bat_edge"], chase["attack_edge"] = player_edges(
        chase["crease_sr"], chase["attack_econ"], chase["balls_left"], defaults)
    return chase
