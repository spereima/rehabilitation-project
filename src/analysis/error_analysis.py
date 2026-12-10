"""Inspect the largest held-out errors for a single recorded sequence."""

import argparse
from pathlib import Path
import shutil

import pandas as pd


RESULTS = Path(__file__).resolve().parents[2] / "results/cross_validation/test_evaluation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality")
    parser.add_argument("subject", type=int)
    parser.add_argument("exercise", type=int)
    parser.add_argument("camera")
    parser.add_argument("--predictions", type=Path, help="Override the consolidated prediction CSV.")
    parser.add_argument("--frames-root", type=Path, help="Copy matching images from paths relative to this root.")
    parser.add_argument("--output", type=Path, default=Path("output/sequence_errors"))
    args = parser.parse_args()

    path = args.predictions or RESULTS / args.modality / "all_predictions.csv"
    predictions = pd.read_csv(path)
    sequence = predictions.loc[
        (predictions["subject"] == args.subject)
        & (predictions["exercise"] == args.exercise)
        & (predictions["camera"] == args.camera)
    ].copy()
    if sequence.empty:
        parser.error("No predictions found for this sequence.")

    sequence["absolute_error"] = (sequence["predicted_angle"] - sequence["ground_truth_angle"]).abs()
    largest_errors = sequence.nlargest(10, "absolute_error")
    output = args.output / args.modality / f"{args.subject}_{args.exercise:02d}_{args.camera}"
    output.mkdir(parents=True, exist_ok=True)
    largest_errors.to_csv(output / "largest_errors.csv", index=False)
    print(largest_errors[["frame_id", "ground_truth_angle", "predicted_angle", "absolute_error"]].to_string(index=False))

    if args.frames_root is not None:
        for row in largest_errors.itertuples(index=False):
            source = args.frames_root / row.img_path
            if source.is_file():
                filename = f"frame_{int(row.frame_id):04d}_error_{row.absolute_error:.2f}{source.suffix}"
                shutil.copyfile(source, output / filename)
            else:
                print(f"Image not found: {source}")


if __name__ == "__main__":
    main()
