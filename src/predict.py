"""Predict the chasing team's win probability from the command line.

Example:
    python -m src.predict --batting "Mumbai Indians" --bowling "Chennai Super Kings" \
        --city Mumbai --target 181 --score 119 --overs 13.1 --wickets 4
"""

import argparse
from pathlib import Path

import joblib

from src.features import match_state

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "win_predictor.joblib"


def parse_overs(overs: str) -> tuple[int, int]:
    """Convert cricket notation '13.1' to (13 completed overs, 1 ball)."""
    whole, _, part = overs.partition(".")
    balls = int(part) if part else 0
    if balls > 5:
        raise argparse.ArgumentTypeError("Balls in an over run from 0 to 5, e.g. 13.5")
    return int(whole), balls


def main() -> None:
    parser = argparse.ArgumentParser(description="IPL run-chase win probability")
    parser.add_argument("--batting", required=True, help="Chasing team")
    parser.add_argument("--bowling", required=True, help="Defending team")
    parser.add_argument("--city", required=True)
    parser.add_argument("--target", type=int, required=True, help="Runs needed to win")
    parser.add_argument("--score", type=int, required=True, help="Current score")
    parser.add_argument("--overs", required=True, help="Overs bowled, e.g. 13.1")
    parser.add_argument("--wickets", type=int, required=True, help="Wickets lost")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"No model at {MODEL_PATH}. Run notebooks/03_model.ipynb first.")
    model = joblib.load(MODEL_PATH)

    overs, balls = parse_overs(args.overs)
    state = match_state(args.batting, args.bowling, args.city, args.target,
                        args.score, overs, balls, args.wickets)
    win = model.predict_proba(state)[0, 1]

    row = state.iloc[0]
    print(f"{args.batting} need {row.runs_left} runs from {row.balls_left} balls "
          f"with {row.wickets_left} wickets in hand (RRR {row.rrr:.2f})")
    print(f"  {args.batting:<30} {win:6.1%}")
    print(f"  {args.bowling:<30} {1 - win:6.1%}")


if __name__ == "__main__":
    main()
