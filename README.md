# IPL Win Predictor

Ball-by-ball win probability for IPL run chases, built on 17 seasons of match data (2008–2024).

Given the state of a chase (runs needed, balls left, wickets in hand, current and required run rates), the model estimates the chasing team's probability of winning and plots how that probability moves through the innings.

![Win probability through a chase](reports/figures/win_probability_example.png)

*Rajasthan Royals vs Sunrisers Hyderabad, 2 May 2024: a match the model never saw in training. Rajasthan climbed past 90% before late wickets swung it back; Sunrisers won by one run off the last ball.*

## Results

The model is trained on seasons **2008–2022** and evaluated on **2023–2024** (142 matches, 16,488 chase states), so it is always predicting matches from a later era than it learned from.

| Model | Log loss ↓ | Brier ↓ | Accuracy | ROC AUC |
|---|---|---|---|---|
| Baseline (training win rate) | 0.700 | 0.254 | 45.5% | 0.500 |
| **Logistic regression (match state)** | **0.454** | **0.150** | **78.2%** | **0.869** |
| Logistic regression (+ teams & city) | 0.520 | 0.163 | 77.8% | 0.854 |
| Random forest (+ teams & city) | 0.472 | 0.155 | 78.3% | 0.856 |

- **The simplest model generalises best.** Adding team and city identity made predictions worse on 2023–24: team strength learned from older seasons does not transfer to current squads. The match state carries the signal that lasts.
- **Accuracy rises through the chase:** 71.5% in overs 1–6, 78.6% in overs 7–15 and 87.9% in overs 16–20.
- **Probabilities are well calibrated**, which matters more than accuracy for a win-probability model.

<p align="center">
  <img src="reports/figures/calibration.png" width="85%" alt="Calibration curve and prediction distribution">
</p>

## Exploratory analysis

| Finding | |
|---|---|
| **The toss barely matters.** The toss winner wins 50.8% of matches, and captains now choose to field first in roughly three out of four matches. | ![](reports/figures/toss_impact.png) |
| **Scoring jumped in 2023–24.** Average first-innings totals rose from about 170 to 190 after the Impact Player rule, a shift the model has to handle. | ![](reports/figures/season_trends.png) |
| **Death overs are a different game.** Run rate climbs to over 11 an over by the 20th, and wickets fall twice as often as in the powerplay. | ![](reports/figures/scoring_phases.png) |
| **Venues differ.** Scoring level and chasing success vary noticeably across the ten most-used grounds. | ![](reports/figures/venue_effects.png) |

## Features

Every delivery of every second innings becomes one row describing the match state after that ball:

| Feature | Definition |
|---|---|
| `runs_left` | Target − current score |
| `balls_left` | 120 − legal balls bowled (wides and no-balls excluded) |
| `wickets_left` | 10 − wickets fallen |
| `target` | First-innings total + 1 |
| `crr` | Current run rate |
| `rrr` | Required run rate |
| `batting_team`, `bowling_team`, `city` | Match context (tested, not used in the final model) |

Ties, no-results and rain-affected (D/L) matches are excluded. Training and test sets are split by season, so no ball from a test match appears in training.

## Project structure

```
IPL-win-predictor/
├── data/
│   ├── raw/                      <- matches.csv, deliveries.csv from Kaggle (not tracked)
│   └── processed/                <- cleaned data written by notebook 01 (not tracked)
├── notebooks/
│   ├── 01_data_cleaning.ipynb    <- standardise teams, seasons, venues; flag legal balls
│   ├── 02_eda.ipynb              <- toss, seasons, venues, scoring phases, head-to-head
│   ├── 03_model.ipynb            <- chase features, model comparison, calibration
│   └── 04_win_probability.ipynb  <- ball-by-ball win probability curves, scenario predictions
├── src/
│   ├── features.py               <- chase feature engineering shared by notebooks and CLI
│   ├── plotting.py               <- chart style
│   └── predict.py                <- command-line predictor
├── models/                       <- trained model written by notebook 03 (not tracked)
├── reports/figures/              <- charts used in this README
├── requirements.txt
└── LICENSE
```

## Getting started

1. **Clone the repository**
   ```bash
   git clone https://github.com/HemanthReddy1518/IPL-win-predictor.git
   cd IPL-win-predictor
   ```
2. **Install dependencies** (all included with Anaconda)
   ```bash
   pip install -r requirements.txt
   ```
3. **Download the data.** Get the [IPL Complete Dataset (2008–2024)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) from Kaggle and place `matches.csv` and `deliveries.csv` in `data/raw/`.
4. **Run the notebooks in order** (`01` → `04`). Notebook 03 saves the trained model to `models/`.

### Predict from the command line

After running notebook 03:

```bash
python -m src.predict --batting "Mumbai Indians" --bowling "Chennai Super Kings" \
    --city Mumbai --target 181 --score 119 --overs 13.1 --wickets 4
```

```
Mumbai Indians need 62 runs from 41 balls with 6 wickets in hand (RRR 9.07)
  Mumbai Indians                  62.0%
  Chennai Super Kings             38.0%
```

## Data

[IPL Complete Dataset (2008–2024)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) on Kaggle, originally from [Cricsheet](https://cricsheet.org/): 1,095 matches and 260,920 deliveries. Franchise renames are merged (e.g. Delhi Daredevils → Delhi Capitals); distinct franchises such as Gujarat Lions and Gujarat Titans are kept separate.

## Limitations and next steps

- No player-level information: the model doesn't know who is batting or who has overs left to bowl.
- A linear model is least reliable in the final over, where one ball can decide the match.
- Calibration on recent seasons could improve by weighting them more heavily or retraining as new seasons arrive.
- Possible features: momentum (runs and wickets in the last few overs) and the target relative to the venue's par score.
- An interactive Streamlit app around `src.predict`.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

## License

[MIT](LICENSE)
