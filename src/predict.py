"""Predict the chasing team's win probability from the command line.

Example:
    python -m src.predict --target 181 --score 119 --overs 13.1 --wickets 4 \\
        --striker "SA Yadav" --non-striker "HH Pandya" --bowler "RA Jadeja"
"""

import argparse

from src.predictor import WinPredictor


def parse_overs(overs: str) -> tuple[int, int]:
    """Convert cricket notation '13.1' to (13 completed overs, 1 ball)."""
    whole, _, part = overs.partition(".")
    balls = int(part) if part else 0
    if balls > 5:
        raise argparse.ArgumentTypeError("Balls in an over run from 0 to 5, e.g. 13.5")
    return int(whole), balls


def main() -> None:
    parser = argparse.ArgumentParser(description="IPL run-chase win probability")
    parser.add_argument("--target", type=int, required=True, help="Runs needed to win")
    parser.add_argument("--score", type=int, required=True, help="Current score")
    parser.add_argument("--overs", required=True, help="Overs bowled, e.g. 13.1")
    parser.add_argument("--wickets", type=int, required=True, help="Wickets lost")
    parser.add_argument("--striker", help="Batter on strike (Cricsheet name, e.g. 'V Kohli')")
    parser.add_argument("--non-striker", help="Other batter at the crease")
    parser.add_argument("--bowler", help="Bowler of the next ball")
    parser.add_argument("--attack", nargs="*", help="Bowlers with overs left (defaults to --bowler)")
    args = parser.parse_args()

    overs, balls = parse_overs(args.overs)
    predictor = WinPredictor()
    features = predictor.features(args.target, args.score, overs, balls, args.wickets,
                                  args.striker, args.non_striker, args.bowler, args.attack)
    win = predictor.predict(args.target, args.score, overs, balls, args.wickets,
                            args.striker, args.non_striker, args.bowler, args.attack)

    row = features.iloc[0]
    print(f"Need {row.runs_left:.0f} runs from {row.balls_left:.0f} balls "
          f"with {row.wickets_left:.0f} wickets in hand (RRR {row.rrr:.2f})")
    print(f"  Chasing team   {win:6.1%}")
    print(f"  Defending team {1 - win:6.1%}")


if __name__ == "__main__":
    main()
