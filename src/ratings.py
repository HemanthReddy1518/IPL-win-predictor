"""Leak-free player ratings built from IPL ball-by-ball data.

Every rating is computed only from matches played *before* the match it is used in,
so the model never sees a player's future form. Ratings are:

* recency-weighted: older matches count less (half-life ``HALF_LIFE_DAYS``), so a
  rating reflects current form rather than a whole career; and
* shrunk towards the league average: a player with few balls behind them is rated
  close to average, and moves away from it as evidence builds up.
"""

import numpy as np
import pandas as pd

HALF_LIFE_DAYS = 730          # a match two years ago counts half as much as one today
BAT_PRIOR_BALLS = 60          # pseudo-balls of league-average batting added to every batter
BAT_PRIOR_OUTS = 3            # pseudo-dismissals at league average
BOWL_PRIOR_BALLS = 120        # pseudo-balls of league-average bowling added to every bowler

BOWLER_WICKETS = {"caught", "bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}
NOT_BALLS_FACED = {"wides"}
NOT_BOWLER_RUNS = {"byes", "legbyes", "penalty"}

BATTING_RATING_COLS = ["bat_sr", "bat_avg"]
BOWLING_RATING_COLS = ["bowl_econ", "bowl_sr"]


# ----------------------------------------------------------------------------- per-match totals
def _batting_by_match(deliveries: pd.DataFrame) -> pd.DataFrame:
    d = deliveries[deliveries["inning"] <= 2]
    faced = ~d["extras_type"].isin(NOT_BALLS_FACED)
    batting = (
        d.assign(balls=faced.astype(int))
        .groupby(["match_id", "batter"], as_index=False)
        .agg(runs=("batsman_runs", "sum"), balls=("balls", "sum"))
        .rename(columns={"batter": "player"})
    )
    outs = (
        d[d["player_dismissed"].notna() & ~d["dismissal_kind"].isin(["retired hurt"])]
        .groupby(["match_id", "player_dismissed"]).size()
        .rename("outs").reset_index().rename(columns={"player_dismissed": "player"})
    )
    batting = batting.merge(outs, on=["match_id", "player"], how="outer").fillna(0)
    return batting


def _bowling_by_match(deliveries: pd.DataFrame) -> pd.DataFrame:
    d = deliveries[deliveries["inning"] <= 2]
    conceded = np.where(d["extras_type"].isin(NOT_BOWLER_RUNS), d["batsman_runs"], d["total_runs"])
    wicket = d["dismissal_kind"].isin(BOWLER_WICKETS).astype(int)
    return (
        d.assign(conceded=conceded, wkt=wicket)
        .groupby(["match_id", "bowler"], as_index=False)
        .agg(conceded=("conceded", "sum"), balls=("legal_ball", "sum"), wickets=("wkt", "sum"))
        .rename(columns={"bowler": "player"})
    )


# ----------------------------------------------------------------------------- decayed history
def _decayed_history(per_match: pd.DataFrame, dates: pd.Series, stats: list[str]) -> pd.DataFrame:
    """For each (match, player), recency-weighted totals of the player's *earlier* matches."""
    df = per_match.merge(dates.rename("date"), left_on="match_id", right_index=True)
    df = df.sort_values(["player", "date", "match_id"]).reset_index(drop=True)

    days = df["date"].values.astype("datetime64[D]").astype(np.int64)
    values = df[stats].to_numpy(dtype=float)
    history = np.zeros_like(values)
    players = df["player"].to_numpy()

    running = np.zeros(len(stats))
    for i in range(len(df)):
        if i == 0 or players[i] != players[i - 1]:
            running[:] = 0.0
        else:
            decay = 0.5 ** ((days[i] - days[i - 1]) / HALF_LIFE_DAYS)
            running = (running + values[i - 1]) * decay
        history[i] = running

    out = df[["match_id", "player"]].copy()
    out[[f"prior_{s}" for s in stats]] = history
    return out


def _league_rates(deliveries: pd.DataFrame) -> dict:
    bat = _batting_by_match(deliveries).sum(numeric_only=True)
    bowl = _bowling_by_match(deliveries).sum(numeric_only=True)
    return {
        "runs_per_ball": bat["runs"] / bat["balls"],
        "runs_per_out": bat["runs"] / bat["outs"],
        "conceded_per_ball": bowl["conceded"] / bowl["balls"],
        "wickets_per_ball": bowl["wickets"] / bowl["balls"],
    }


def _batting_rating(runs, balls, outs, league):
    sr = (runs + BAT_PRIOR_BALLS * league["runs_per_ball"]) / (balls + BAT_PRIOR_BALLS) * 100
    avg = (runs + BAT_PRIOR_OUTS * league["runs_per_out"]) / (outs + BAT_PRIOR_OUTS)
    return sr, avg


def _bowling_rating(conceded, balls, wickets, league):
    econ = (conceded + BOWL_PRIOR_BALLS * league["conceded_per_ball"]) / (balls + BOWL_PRIOR_BALLS) * 6
    wpb = (wickets + BOWL_PRIOR_BALLS * league["wickets_per_ball"]) / (balls + BOWL_PRIOR_BALLS)
    return econ, 1 / wpb


# ----------------------------------------------------------------------------- public API
def pre_match_ratings(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Ratings of every player *going into* each match they played.

    Returns (batting, bowling, league): batting has match_id, player, bat_sr, bat_avg;
    bowling has match_id, player, bowl_econ, bowl_sr (balls per wicket).
    """
    dates = pd.to_datetime(matches.set_index("id")["date"])
    league = _league_rates(deliveries)

    bat = _decayed_history(_batting_by_match(deliveries), dates, ["runs", "balls", "outs"])
    bat["bat_sr"], bat["bat_avg"] = _batting_rating(
        bat["prior_runs"], bat["prior_balls"], bat["prior_outs"], league)

    bowl = _decayed_history(_bowling_by_match(deliveries), dates, ["conceded", "balls", "wickets"])
    bowl["bowl_econ"], bowl["bowl_sr"] = _bowling_rating(
        bowl["prior_conceded"], bowl["prior_balls"], bowl["prior_wickets"], league)

    return (bat[["match_id", "player"] + BATTING_RATING_COLS],
            bowl[["match_id", "player"] + BOWLING_RATING_COLS],
            league)


def current_ratings(matches: pd.DataFrame, deliveries: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Each player's rating as of `as_of` (default: the day after the last match),
    including every match in the data. Used by the app for live predictions."""
    dates = pd.to_datetime(matches.set_index("id")["date"])
    as_of = pd.Timestamp(as_of) if as_of is not None else dates.max() + pd.Timedelta(days=1)
    league = _league_rates(deliveries)

    def decayed_totals(per_match, stats):
        df = per_match.merge(dates.rename("date"), left_on="match_id", right_index=True)
        weight = 0.5 ** ((as_of - df["date"]).dt.days / HALF_LIFE_DAYS)
        totals = df[stats].mul(weight, axis=0).assign(player=df["player"]).groupby("player").sum()
        return totals

    bat = decayed_totals(_batting_by_match(deliveries), ["runs", "balls", "outs"])
    bat["bat_sr"], bat["bat_avg"] = _batting_rating(bat["runs"], bat["balls"], bat["outs"], league)

    bowl = decayed_totals(_bowling_by_match(deliveries), ["conceded", "balls", "wickets"])
    bowl = bowl[bowl["balls"] > 0]
    bowl["bowl_econ"], bowl["bowl_sr"] = _bowling_rating(
        bowl["conceded"], bowl["balls"], bowl["wickets"], league)

    # Appearances count any match a player batted or bowled in
    appearances = pd.concat([_batting_by_match(deliveries), _bowling_by_match(deliveries)])[["match_id", "player"]]
    appearances["date"] = appearances["match_id"].map(dates)
    activity = appearances.groupby("player").agg(matches=("match_id", "nunique"), last_match=("date", "max"))

    ratings = bat[BATTING_RATING_COLS].join(bowl[BOWLING_RATING_COLS], how="outer").join(activity)
    return ratings


def league_default_ratings(league: dict) -> dict:
    """Rating given to a player with no IPL history (exactly league average)."""
    sr, avg = _batting_rating(0, 0, 0, league)
    econ, bsr = _bowling_rating(0, 0, 0, league)
    return {"bat_sr": sr, "bat_avg": avg, "bowl_econ": econ, "bowl_sr": bsr}
