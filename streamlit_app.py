"""IPL Win Predictor: Streamlit app.

Run locally:  streamlit run streamlit_app.py
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.predictor import APP_DATA_DIR, WinPredictor

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#8a8f98"
UNKNOWN = "Other / new player (league average)"
REPO_URL = "https://github.com/HemanthReddy1518/IPL-win-predictor"

st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_resource
def load_predictor() -> WinPredictor:
    return WinPredictor()


@st.cache_data
def load_data():
    matches = pd.read_csv(APP_DATA_DIR / "matches.csv", parse_dates=["date"])
    replay = pd.read_csv(APP_DATA_DIR / "replay.csv.gz")
    overs = pd.read_csv(APP_DATA_DIR / "replay_overs.csv.gz")
    rosters = pd.read_csv(APP_DATA_DIR / "rosters.csv")
    ratings = pd.read_csv(APP_DATA_DIR / "player_ratings.csv", parse_dates=["last_match"])
    return matches, replay, overs, rosters, ratings


predictor = load_predictor()
matches, replay, overs, rosters, ratings = load_data()
last_season = int(matches["season"].max())
teams = sorted(rosters["team"].unique())


def squad(team: str, role: str) -> list[str]:
    """Players who appeared for `team` in the latest season, most used first."""
    column = "balls_faced_last_season" if role == "bat" else "balls_bowled_last_season"
    players = rosters[(rosters["team"] == team) & (rosters[column] > 0)]
    return players.sort_values(column, ascending=False)["player"].tolist()


def name_or_none(player: str):
    return None if player == UNKNOWN else player


# ----------------------------------------------------------------------------- header
st.title("🏏 IPL Win Predictor")
st.markdown(
    "Ball-by-ball win probability for IPL run chases. The model combines the scoreboard with "
    f"recency-weighted ratings of the batters and bowlers involved, trained on every IPL chase "
    f"from 2008 to {last_season}. [Source code]({REPO_URL})"
)

predict_tab, replay_tab, ratings_tab, about_tab = st.tabs(
    ["Predict a situation", "Match replay", "Player ratings", "How it works"])


# ----------------------------------------------------------------------------- predict
with predict_tab:
    col_bat, col_bowl = st.columns(2)
    batting_team = col_bat.selectbox("Chasing team", teams, index=teams.index("Mumbai Indians"))
    bowling_options = [t for t in teams if t != batting_team]
    bowling_team = col_bowl.selectbox(
        "Defending team", bowling_options,
        index=bowling_options.index("Chennai Super Kings") if "Chennai Super Kings" in bowling_options else 0)

    st.markdown("##### Scoreboard")
    c1, c2, c3, c4, c5 = st.columns(5)
    target = c1.number_input("Target", min_value=2, max_value=350, value=181)
    score = c2.number_input("Score", min_value=0, max_value=int(target) - 1, value=min(119, int(target) - 1))
    overs_done = c3.number_input("Overs completed", min_value=0, max_value=19, value=13)
    balls_done = c4.number_input("Balls this over", min_value=0, max_value=5, value=1)
    wickets = c5.number_input("Wickets lost", min_value=0, max_value=9, value=4)

    st.markdown("##### Players")
    batters = squad(batting_team, "bat") + [UNKNOWN]
    bowlers = squad(bowling_team, "bowl") + [UNKNOWN]
    p1, p2, p3 = st.columns(3)
    striker = p1.selectbox("Striker", batters, index=0)
    non_striker_options = [b for b in batters if b != striker or b == UNKNOWN]
    non_striker = p2.selectbox("Non-striker", non_striker_options, index=0)
    bowler = p3.selectbox("Bowler of the next ball", bowlers, index=0)
    attack = st.multiselect(
        "Bowlers with overs left (the defending attack)",
        [b for b in bowlers if b != UNKNOWN], default=[b for b in bowlers if b != UNKNOWN][:5],
        help="The model averages their economy ratings. Leave empty to use only the next bowler.")
    st.caption(f"Squads are players who appeared for each team in IPL {last_season}. "
               "Anyone missing can be entered as a new player, who gets a league-average rating.")

    if overs_done * 6 + balls_done == 0:
        st.info("Enter a situation after at least one ball has been bowled.")
    else:
        situation = dict(target=int(target), score=int(score), overs=int(overs_done),
                         balls=int(balls_done), wickets=int(wickets))
        players = dict(striker=name_or_none(striker), non_striker=name_or_none(non_striker),
                       bowler=name_or_none(bowler), attack=attack)
        win = predictor.predict(**situation, **players)
        baseline = predictor.predict(**situation)
        state = predictor.features(**situation, **players).iloc[0]

        st.divider()
        m1, m2, m3 = st.columns([1, 1, 1.2])
        m1.metric(batting_team, f"{win:.1%}")
        m2.metric(bowling_team, f"{1 - win:.1%}")
        m3.metric("Effect of the players", f"{(win - baseline) * 100:+.1f} pts",
                  help="Compared with the same scoreboard and league-average players.")

        bar = go.Figure()
        bar.add_bar(y=[""], x=[win * 100], orientation="h", marker_color=BLUE, name=batting_team,
                    text=f"{batting_team} {win:.0%}", textposition="inside", insidetextanchor="start")
        bar.add_bar(y=[""], x=[(1 - win) * 100], orientation="h", marker_color=ORANGE, name=bowling_team,
                    text=f"{bowling_team} {1 - win:.0%}", textposition="inside", insidetextanchor="end")
        bar.update_layout(barmode="stack", height=90, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                          xaxis=dict(visible=False, range=[0, 100]), yaxis=dict(visible=False),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})

        st.caption(
            f"{batting_team} need **{state.runs_left:.0f}** from **{state.balls_left:.0f}** balls with "
            f"**{state.wickets_left:.0f}** wickets in hand · required rate {state.rrr:.2f}, current rate "
            f"{state.crr:.2f} · batters' edge {state.bat_edge:+.1f} runs, attack's edge "
            f"{state.attack_edge:+.1f} runs")


# ----------------------------------------------------------------------------- replay
def replay_figure(match_id: int) -> go.Figure:
    info = matches.set_index("id").loc[match_id]
    states = replay[replay["match_id"] == match_id].copy()
    per_over = overs[overs["match_id"] == match_id]
    batting = info["batting_team"]

    states["overs"] = states["balls_bowled"] / 6
    states["pct"] = states["win_prob"] * 100
    states["label"] = (
        "Over " + (states["balls_bowled"] // 6).astype(str) + "." + (states["balls_bowled"] % 6).astype(str)
        + "<br>" + states["current_score"].astype(str) + "/" + states["wickets_fallen"].astype(str)
        + " · need " + states["runs_left"].astype(str) + " off " + states["balls_left"].astype(str)
        + "<br>Next: " + states["striker"].fillna("?") + " vs " + states["bowler_next"].fillna("?")
    )
    final_pct = 100.0 if info["winner"] == batting else 0.0
    curve_x = list(states["overs"]) + [info["final_balls"] / 6]
    curve_y = list(states["pct"]) + [final_pct]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.06)
    fig.add_hline(y=50, line_dash="dash", line_color=GREY, line_width=1, row=1, col=1)
    fig.add_scatter(x=curve_x, y=curve_y, mode="lines", line=dict(color=BLUE, width=2.5),
                    name=f"{batting} win probability", hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=states["overs"], y=states["pct"], mode="markers", marker=dict(size=10, opacity=0),
                    customdata=states["label"], showlegend=False,
                    hovertemplate="<b>%{y:.0f}%</b><br>%{customdata}<extra></extra>", row=1, col=1)
    wk = states[states["is_wicket"] == 1]
    fig.add_scatter(x=wk["overs"], y=wk["pct"], mode="markers", name="Wicket",
                    marker=dict(color=ORANGE, size=10, line=dict(color="white", width=1.5)),
                    customdata=wk["label"], hovertemplate="<b>Wicket</b> · %{y:.0f}%<br>%{customdata}<extra></extra>",
                    row=1, col=1)
    fig.add_bar(x=per_over["over_no"] - 0.5, y=per_over["runs"], marker_color=BLUE, width=0.8,
                name="Runs in over", showlegend=False,
                hovertemplate="Over %{customdata}: %{y} runs<extra></extra>",
                customdata=per_over["over_no"], row=2, col=1)

    fig.update_yaxes(range=[0, 100], title_text="Win probability (%)", row=1, col=1)
    fig.update_yaxes(title_text="Runs", row=2, col=1)
    fig.update_xaxes(range=[0, 20], dtick=2, title_text="Overs", row=2, col=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10), hovermode="closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


with replay_tab:
    margin = matches["result_margin"].fillna(99)
    close = matches[((matches["result"] == "runs") & (margin <= 2)) | ((matches["result"] == "wickets") & (margin <= 1))]
    featured = close.sort_values("date")["id"].iloc[-1]

    seasons = sorted(matches["season"].unique(), reverse=True)
    s1, s2 = st.columns([1, 3])
    season = s1.selectbox("Season", seasons, index=seasons.index(matches.set_index("id").loc[featured, "season"]))
    in_season = matches[matches["season"] == season].sort_values("date")

    def describe(row):
        margin_text = f"{row.result_margin:.0f} {'run' if row.result == 'runs' else 'wicket'}" \
                      f"{'' if row.result_margin == 1 else 's'}"
        return (f"{row.date:%d %b} · {row.batting_team} chasing {row.target} vs {row.bowling_team} "
                f"· {row.winner} won by {margin_text}")

    labels = {row.id: describe(row) for row in in_season.itertuples()}
    ids = list(labels)
    match_id = s2.selectbox("Match", ids, format_func=labels.get,
                            index=ids.index(featured) if featured in ids else len(ids) - 1)

    info = matches.set_index("id").loc[match_id]
    st.markdown(f"**{info['batting_team']}** chasing **{info['target']}** against **{info['bowling_team']}** "
                f"at {info['venue']}, {info['date']:%d %B %Y}. Hover over the line for the score and players.")
    st.plotly_chart(replay_figure(match_id), width="stretch")
    st.caption("Probabilities come from the final model, which was trained on all seasons including this match. "
               "The project's notebooks show the same curves from a model that never saw 2023-24.")


# ----------------------------------------------------------------------------- ratings
with ratings_tab:
    st.markdown(
        "Ratings are built from IPL ball-by-ball data, weighting recent matches more (two-year half-life) "
        "and pulling players with little data towards the league average. "
        f"They reflect form up to the end of IPL {last_season}.")
    league = predictor.league
    f1, f2, f3 = st.columns([1, 1, 2])
    role = f1.radio("Skill", ["Batting", "Bowling"], horizontal=True)
    team_filter = f2.selectbox("Team", ["All teams"] + teams)
    active_only = f3.checkbox(f"Only players active in {last_season}", value=True)

    table = ratings.copy()
    if active_only:
        table = table[table["last_match"].dt.year == last_season]
    if team_filter != "All teams":
        table = table[table["latest_team"] == team_filter]

    if role == "Batting":
        table = table.dropna(subset=["bat_sr"]).sort_values("bat_sr", ascending=False)
        shown = table[["player", "latest_team", "bat_sr", "bat_avg", "matches"]].rename(columns={
            "player": "Player", "latest_team": "Team", "bat_sr": "Strike-rate rating",
            "bat_avg": "Average rating", "matches": "IPL matches"})
        st.caption(f"League average: strike rate {league['bat_sr']:.1f}, average {league['bat_avg']:.1f}")
    else:
        table = table.dropna(subset=["bowl_econ"]).sort_values("bowl_econ")
        shown = table[["player", "latest_team", "bowl_econ", "bowl_sr", "matches"]].rename(columns={
            "player": "Player", "latest_team": "Team", "bowl_econ": "Economy rating",
            "bowl_sr": "Balls per wicket rating", "matches": "IPL matches"})
        st.caption(f"League average: economy {league['bowl_econ']:.2f}, balls per wicket {league['bowl_sr']:.1f}")
    st.dataframe(shown, hide_index=True, width="stretch", height=520)


# ----------------------------------------------------------------------------- about
with about_tab:
    st.markdown(f"""
**What it predicts.** The probability that the chasing team wins, given the situation after any ball
of the second innings.

**Inputs**
- *Scoreboard:* runs needed, balls left, wickets in hand, target, current and required run rate.
- *Players:* the two batters at the crease, the bowler of the next ball, and the bowlers with overs
  left. Their ratings are turned into runs over the rest of the chase, because a strong batter is worth
  far more with 60 balls left than with 6.

**Model.** Logistic regression trained on {len(replay):,} ball-by-ball chase states from
{len(matches):,} matches. On 2023–24 matches held out from training it is 78.6% accurate with a
log loss of 0.450, and its probabilities are well calibrated. Player ratings help most in the
powerplay, when the scoreboard says least.

**Limitations.** The model doesn't know the batting order beyond the two batters at the crease, and
players without IPL history are rated at league average. Data covers IPL 2008–{last_season}.

**Data.** [Cricsheet](https://cricsheet.org/) via the
[IPL Complete Dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) on Kaggle.

[Code, notebooks and analysis on GitHub]({REPO_URL})
""")
