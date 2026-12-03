"""Export the small data files the Streamlit app needs.

The app never touches the raw Kaggle data. Run after training (notebook 04 calls this):

    python -m src.build_app_data
"""

from pathlib import Path

import joblib
import pandas as pd

from src.features import MODEL_FEATURES, add_player_features, build_chase_features, completed_matches
from src.ratings import current_ratings, league_default_ratings, pre_match_ratings

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
APP_DATA_DIR = ROOT / "app_data"
MODEL_PATH = ROOT / "models" / "win_predictor.joblib"


def latest_teams(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Team each player most recently appeared for, and their role in the latest season."""
    dates = pd.to_datetime(matches.set_index("id")["date"])
    seasons = matches.set_index("id")["season"]
    d = deliveries[deliveries["inning"] <= 2].assign(date=lambda x: x["match_id"].map(dates),
                                                     season=lambda x: x["match_id"].map(seasons))
    appearances = pd.concat([
        d[["batter", "batting_team", "date", "season", "legal_ball"]]
        .rename(columns={"batter": "player", "batting_team": "team"}).assign(role="bat"),
        d[["bowler", "bowling_team", "date", "season", "legal_ball"]]
        .rename(columns={"bowler": "player", "bowling_team": "team"}).assign(role="bowl"),
    ])
    latest = appearances.sort_values("date").groupby("player").tail(1)[["player", "team", "season"]]

    last_season = matches["season"].max()
    recent = appearances[appearances["season"] == last_season]
    balls = recent.pivot_table(index=["team", "player"], columns="role", values="legal_ball",
                               aggfunc="sum", fill_value=0).reset_index()
    balls = balls.rename(columns={"bat": "balls_faced_last_season", "bowl": "balls_bowled_last_season"})
    return latest.rename(columns={"team": "latest_team", "season": "latest_season"}), balls


def export(matches: pd.DataFrame, deliveries: pd.DataFrame, model, out_dir: Path = APP_DATA_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Current ratings (as of the end of the data) for live predictions
    batting, bowling, league = pre_match_ratings(matches, deliveries)
    defaults = league_default_ratings(league)
    pd.DataFrame([defaults]).to_csv(out_dir / "league_average.csv", index=False)

    latest, rosters = latest_teams(matches, deliveries)
    ratings = current_ratings(matches, deliveries).join(latest.set_index("player"))
    ratings.index.name = "player"
    ratings["last_match"] = pd.to_datetime(ratings["last_match"]).dt.date
    ratings.round(2).to_csv(out_dir / "player_ratings.csv")
    rosters.to_csv(out_dir / "rosters.csv", index=False)

    # Ball-by-ball win probability for every completed chase
    chase = add_player_features(build_chase_features(matches, deliveries), batting, bowling, defaults)
    chase["win_prob"] = model.predict_proba(chase[MODEL_FEATURES])[:, 1]
    replay = chase[["match_id", "balls_bowled", "current_score", "wickets_fallen", "is_wicket",
                    "runs_left", "balls_left", "striker", "non_striker_next", "bowler_next", "win_prob"]]
    replay.round({"win_prob": 4}).to_csv(out_dir / "replay.csv.gz", index=False)

    innings = deliveries[(deliveries["inning"] == 2) & deliveries["match_id"].isin(chase["match_id"])]
    overs = innings.groupby(["match_id", "over_no"]).agg(runs=("total_runs", "sum"),
                                                         wickets=("is_wicket", "sum")).reset_index()
    overs.to_csv(out_dir / "replay_overs.csv.gz", index=False)

    info = completed_matches(matches, deliveries)
    info = info[info["id"].isin(chase["match_id"])]
    final_balls = innings.groupby("match_id")["legal_ball"].sum()
    batting_team = chase.groupby("match_id")["batting_team"].first()
    bowling_team = chase.groupby("match_id")["bowling_team"].first()
    info = info.assign(batting_team=info["id"].map(batting_team), bowling_team=info["id"].map(bowling_team),
                       final_balls=info["id"].map(final_balls))
    cols = ["id", "date", "season", "match_type", "venue", "city", "batting_team", "bowling_team",
            "target", "winner", "result", "result_margin", "final_balls"]
    info[[c for c in cols if c in info.columns]].to_csv(out_dir / "matches.csv", index=False)

    print(f"Exported app data to {out_dir}: {len(ratings):,} players, {info.shape[0]:,} matches, "
          f"{len(replay):,} chase states")


if __name__ == "__main__":
    matches = pd.read_csv(PROCESSED_DIR / "matches_clean.csv")
    deliveries = pd.read_csv(PROCESSED_DIR / "deliveries_clean.csv")
    export(matches, deliveries, joblib.load(MODEL_PATH))
