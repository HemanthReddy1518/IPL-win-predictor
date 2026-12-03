"""Win-probability predictions from a scoreboard plus the players involved.

Shared by the Streamlit app and the command-line tool.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import MODEL_FEATURES, player_edges, scoreboard_state

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "win_predictor.joblib"
APP_DATA_DIR = ROOT / "app_data"


class WinPredictor:
    def __init__(self, model_path=MODEL_PATH, data_dir=APP_DATA_DIR):
        self.model = joblib.load(model_path)
        self.ratings = pd.read_csv(Path(data_dir) / "player_ratings.csv", index_col="player")
        league = pd.read_csv(Path(data_dir) / "league_average.csv").iloc[0]
        self.league = league.to_dict()

    def rating(self, player, column):
        """A player's current rating, or league average if unknown or not rated in that skill."""
        if player in self.ratings.index:
            value = self.ratings.at[player, column]
            if pd.notna(value):
                return float(value)
        return float(self.league[column])

    def features(self, target, score, overs, balls, wickets,
                 striker=None, non_striker=None, bowler=None, attack=None) -> pd.DataFrame:
        state = scoreboard_state(target, score, overs, balls, wickets)

        crease_sr = np.mean([self.rating(striker, "bat_sr"), self.rating(non_striker, "bat_sr")])
        attack = [b for b in (attack or []) if b] or [bowler]
        attack_econ = np.mean([self.rating(b, "bowl_econ") for b in attack])

        state["bat_edge"], state["attack_edge"] = player_edges(
            crease_sr, attack_econ, state["balls_left"], self.league)
        state["bowler_econ"] = self.rating(bowler, "bowl_econ")
        return pd.DataFrame([state])[MODEL_FEATURES]

    def predict(self, *args, **kwargs) -> float:
        """Probability that the chasing team wins."""
        return float(self.model.predict_proba(self.features(*args, **kwargs))[0, 1])
