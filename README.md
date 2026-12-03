# IPL Win Predictor

Ball-by-ball win probability for IPL run chases, built on 17 seasons of match data (2008–2024), with an interactive Streamlit app.

The model combines the state of a chase (runs needed, balls left, wickets in hand, run rates) with recency-weighted ratings of the **batters at the crease** and the **bowlers with overs left**, and estimates the chasing team's probability of winning after every ball.

![Win probability through a chase](reports/figures/win_probability_example.png)

*Rajasthan Royals vs Sunrisers Hyderabad, 2 May 2024: a match the model never saw in training. Rajasthan climbed past 90% before late wickets swung it back; Sunrisers won by one run off the last ball.*

## The app

Three views, built with Streamlit:

- **Predict a situation:** choose the teams, scoreboard, batters at the crease, next bowler and remaining attack, and see the win probability, plus how much the players shift it compared with average players.
- **Match replay:** an interactive win-probability curve for any completed chase from 2008–2024, with the score and players at every ball on hover.
- **Player ratings:** batting and bowling ratings for every player, filterable by team.

<p align="center">
  <img src="reports/figures/app_predict.png" width="49%" alt="Predict a situation">
  <img src="reports/figures/app_replay.png" width="49%" alt="Match replay">
</p>

Run it locally with `streamlit run streamlit_app.py`.

## Results

Models are trained on seasons **2008–2022** and evaluated on **2023–2024** (142 matches, 16,488 chase states), so they always predict matches from a later era than they learned from.

| Model | Log loss ↓ | Brier ↓ | Accuracy | ROC AUC |
|---|---|---|---|---|
| Baseline (training win rate) | 0.700 | 0.254 | 45.5% | 0.500 |
| Logistic regression (match state) | 0.454 | 0.150 | 78.2% | 0.869 |
| Logistic regression (+ teams & city) | 0.520 | 0.163 | 77.8% | 0.854 |
| **Logistic regression (+ player ratings)** | **0.450** | **0.148** | **78.6%** | **0.869** |
| Random forest (+ player ratings) | 0.496 | 0.160 | 77.4% | 0.845 |

- **Players beat teams.** Adding team and city identity made predictions worse on recent seasons, because team strength learned from older squads doesn't transfer. Player ratings follow the players and are recency-weighted, so they stay relevant, and they give the best model.
- **Player ratings matter most early.** They cut powerplay log loss by about 3% (0.577 → 0.560). Later in the chase, runs, balls and wickets left already capture what matters, so the gain disappears.
- **Accuracy rises through the chase:** 72.1% in overs 1–6, 79.0% in overs 7–15 and 88.0% in overs 16–20.
- **Probabilities are well calibrated**, which matters more than accuracy for a win-probability model.

<p align="center">
  <img src="reports/figures/player_ratings_by_phase.png" width="49%" alt="Log loss by phase with and without player ratings">
  <img src="reports/figures/calibration.png" width="49%" alt="Calibration curve">
</p>

## Player ratings

Every player gets four ratings from the ball-by-ball data: strike rate and average for batting, economy and balls per wicket for bowling.

- **No look-ahead:** the rating used in a match is built only from earlier matches.
- **Recency-weighted:** a match two years ago counts half as much as one today, so ratings track current form.
- **Shrunk to the league average:** every player starts with 60 balls (batting) or 120 balls (bowling) of average performance, so a debutant is rated as average and one lucky innings can't produce an extreme rating.

Ratings predict real performance: batters in the top fifth of pre-match ratings strike at 151 in the match, against 123 for the bottom fifth.

![Ratings validation](reports/figures/ratings_validation.png)

The model uses ratings as **runs over the rest of the chase**, because a strong batter is worth far more with 60 balls left than with 6:

| Feature | Definition |
|---|---|
| `bat_edge` | Extra runs the two batters at the crease would score over the remaining balls compared with league-average batters |
| `attack_edge` | Runs the defending attack would save over the remaining balls, weighting each bowler by the overs they have left |
| `bowler_econ` | Economy rating of the bowler of the next ball |

## Exploratory analysis

| Finding | |
|---|---|
| **The toss barely matters.** The toss winner wins 50.8% of matches, and captains now choose to field first in roughly three out of four matches. | ![](reports/figures/toss_impact.png) |
| **Scoring jumped in 2023–24.** Average first-innings totals rose from about 170 to 190 after the Impact Player rule, a shift the model has to handle. | ![](reports/figures/season_trends.png) |
| **Death overs are a different game.** Run rate climbs to over 11 an over by the 20th, and wickets fall twice as often as in the powerplay. | ![](reports/figures/scoring_phases.png) |
| **Venues differ.** Scoring level and chasing success vary noticeably across the ten most-used grounds. | ![](reports/figures/venue_effects.png) |

## Project structure

```
IPL-win-predictor/
├── streamlit_app.py              <- the web app
├── app_data/                     <- ratings, rosters and match replays exported for the app
├── models/                       <- trained models (final and 2008-2022 evaluation model)
├── notebooks/
│   ├── 01_data_cleaning.ipynb    <- standardise teams, seasons, venues; flag legal balls
│   ├── 02_eda.ipynb              <- toss, seasons, venues, scoring phases, head-to-head
│   ├── 03_player_ratings.ipynb   <- leak-free, recency-weighted player ratings
│   ├── 04_model.ipynb            <- features, model comparison, calibration, export
│   └── 05_win_probability.ipynb  <- win-probability curves and player what-ifs
├── src/
│   ├── features.py               <- chase and player features
│   ├── ratings.py                <- player rating system
│   ├── predictor.py              <- predictions from a scoreboard and players (app + CLI)
│   ├── build_app_data.py         <- exports app_data/
│   ├── predict.py                <- command-line predictor
│   └── plotting.py               <- chart style
├── data/                         <- raw and processed Kaggle data (not tracked)
├── reports/figures/              <- charts used in this README
├── requirements.txt              <- app dependencies
└── requirements-dev.txt          <- notebook dependencies
```

## Getting started

```bash
git clone https://github.com/HemanthReddy1518/IPL-win-predictor.git
cd IPL-win-predictor
pip install -r requirements-dev.txt
```

**Run the app.** The trained model and app data are included, so this works straight away:

```bash
streamlit run streamlit_app.py
```

**Reproduce the analysis.** Download the [IPL Complete Dataset (2008–2024)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) from Kaggle, place `matches.csv` and `deliveries.csv` in `data/raw/`, and run the notebooks in order. Notebook 04 retrains the models and regenerates `app_data/`.

**Predict from the command line:**

```bash
python -m src.predict --target 181 --score 119 --overs 13.1 --wickets 4 \
    --striker "RG Sharma" --non-striker "Tilak Varma" --bowler "TU Deshpande"
```

Player names follow Cricsheet's format (e.g. `V Kohli`, `JJ Bumrah`); unknown players get league-average ratings.

## Data

[IPL Complete Dataset (2008–2024)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) on Kaggle, originally from [Cricsheet](https://cricsheet.org/): 1,095 matches and 260,920 deliveries. Franchise renames are merged (e.g. Delhi Daredevils → Delhi Capitals); distinct franchises such as Gujarat Lions and Gujarat Titans are kept separate.

## Limitations and next steps

- **Batting depth:** the model knows the two batters at the crease, not who is still to come, because the data has no confirmed batting orders.
- **Data ends at 2024:** players who debuted since are rated at league average, and squads reflect IPL 2024.
- **Final over:** a linear model is least reliable when a single ball decides the match.
- **Next steps:** add 2025 data, batting-order information, and momentum features such as runs and wickets in the last few overs.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Plotly · Streamlit · Jupyter

## License

[MIT](LICENSE)
