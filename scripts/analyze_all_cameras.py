"""Plot and summarize consolidated held-out predictions across cameras."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results/cross_validation/test_evaluation"
MODALITIES = ("sils", "semantic_segmentation")
CAMERAS = ("cam0", "cam1", "cam2", "cam3", "cam4")
FRAME_KEY = ["subject", "exercise", "camera", "frame_id"]


def load_predictions(root, modalities):
    chunks = []
    for modality in modalities:
        path = root / modality / "all_predictions.csv"
        table = pd.read_csv(path, usecols=[*FRAME_KEY, "ground_truth_angle", "predicted_angle"])
        table = table.rename(columns={"ground_truth_angle": "angle_gt", "predicted_angle": "angle_pred"})
        if table.empty or table[FRAME_KEY].isna().any().any() or table.duplicated(FRAME_KEY).any():
            raise ValueError(f"{path}: expected unique, complete frame keys")
        if not set(table.camera).issubset(CAMERAS):
            raise ValueError(f"{path}: unexpected camera identifiers")
        if not np.isfinite(table[["angle_gt", "angle_pred"]]).all().all():
            raise ValueError(f"{path}: nonfinite angles")
        chunks.append(table.assign(modality=modality))
    result = pd.concat(chunks, ignore_index=True)
    result["error_deg"] = result.angle_pred - result.angle_gt
    result["absolute_error_deg"] = result.error_deg.abs()
    return result


def error_summary(group):
    err = group['error_deg'].to_numpy(dtype=float)
    abs_err = np.abs(err)
    return pd.Series({
        'frames': len(group),
        'mae_deg': abs_err.mean(),
        'rmse_deg': np.sqrt(np.mean(err ** 2)),
        'bias_deg': err.mean(),
        'median_absolute_error_deg': np.median(abs_err),
        'p90_absolute_error_deg': np.percentile(abs_err, 90),
        'p95_absolute_error_deg': np.percentile(abs_err, 95),
        'within_5deg_pct': 100 * np.mean(abs_err <= 5),
        'within_10deg_pct': 100 * np.mean(abs_err <= 10),
        'within_15deg_pct': 100 * np.mean(abs_err <= 15),
    })


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def make_plots(df, camera_metrics, exercise_metrics, modalities, plots, sequence_plots):
    plots.mkdir(parents=True, exist_ok=True)
    for metric in ('mae_deg', 'rmse_deg', 'bias_deg'):
        pivot = camera_metrics.pivot(index='camera', columns='modality', values=metric).reindex(CAMERAS)
        pivot.plot(kind='bar', figsize=(10, 5), rot=0)
        plt.ylabel(metric)
        plt.title(f'Camera comparison: {metric}')
        save_figure(plots / f'cameras_{metric}.png')
    pivot = exercise_metrics.pivot_table(index='exercise', columns=['modality', 'camera'], values='mae_deg')
    for modality in modalities:
        values = pivot[modality].reindex(columns=CAMERAS)
        plt.figure(figsize=(11, 7))
        plt.imshow(values.T, aspect='auto', cmap='viridis')
        plt.colorbar(label='MAE (degrees)')
        plt.xticks(range(len(values)), [f'{int(x):02d}' for x in values.index])
        plt.yticks(range(len(CAMERAS)), CAMERAS)
        plt.xlabel('Exercise')
        plt.ylabel('Camera')
        plt.title(f'Exercise × camera MAE: {modality}')
        save_figure(plots / f'heatmap_{modality}.png')
    for modality in modalities:
        subset = df[df.modality == modality]
        plt.figure(figsize=(8, 5))
        for camera in CAMERAS:
            values = subset.loc[subset.camera == camera, 'absolute_error_deg']
            plt.hist(values, bins=np.arange(0, 91, 3), density=True,
                     alpha=0.30, label=camera)
        plt.xlim(0, 90)
        plt.xlabel('Absolute angle error (degrees)')
        plt.ylabel('Density')
        plt.legend()
        plt.title(f'Error distribution: {modality}')
        save_figure(plots / f'error_distribution_{modality}.png')
    if sequence_plots:
        plot_sequences(df, plots)


def plot_sequences(df, plots):
    # Per-sequence GT vs predicted plots, all available test sequences.
    count = 0
    for (modality, subject, exercise, camera), group in df.groupby(
            ['modality', 'subject', 'exercise', 'camera']):
        group = group.sort_values('frame_id')
        if len(group) < 3:
            continue
        directory = plots / 'ground_truth_vs_predicted' / modality / camera
        directory.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(12, 4))
        frames = group.frame_id.to_numpy()
        plt.plot(frames, group.angle_gt, label='Ground truth', linewidth=1.3)
        plt.plot(frames, group.angle_pred, label='Predicted', linewidth=1.0, alpha=0.85)
        plt.xlabel('Frame ID')
        plt.ylabel('Angle (degrees)')
        mae = group.absolute_error_deg.mean()
        plt.title(f'{modality} | {camera} | subject {subject} | exercise {exercise:02d} | MAE {mae:.2f}°')
        plt.legend()
        save_figure(directory / f'subject_{subject}_exercise_{exercise:02d}.png')
        count += 1
    print(f'Saved {count} GT vs predicted sequence plots')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-root", type=Path, default=RESULTS)
    parser.add_argument("--modality", action="append", help="Modality subdirectory. Repeat to compare several.")
    parser.add_argument("--output", type=Path, default=Path("output/cross_camera_analysis"))
    parser.add_argument("--sequence-plots", action="store_true", help="Plot every recorded sequence.")
    args = parser.parse_args()

    modalities = tuple(dict.fromkeys(args.modality or MODALITIES))
    df = load_predictions(args.predictions_root, modalities)
    args.output.mkdir(parents=True, exist_ok=True)
    grouped_columns = ["error_deg", "absolute_error_deg"]
    camera = df.groupby(["modality", "camera"])[grouped_columns].apply(error_summary).reset_index()
    exercise = df.groupby(["modality", "camera", "exercise"])[grouped_columns].apply(error_summary).reset_index()
    subject = df.groupby(["modality", "camera", "subject"])[grouped_columns].apply(error_summary).reset_index()
    camera.to_csv(args.output / "metrics_by_camera.csv", index=False)
    exercise.to_csv(args.output / "metrics_by_exercise.csv", index=False)
    subject.to_csv(args.output / "metrics_by_subject.csv", index=False)
    make_plots(df, camera, exercise, modalities, args.output / "plots", args.sequence_plots)
    print(f"Saved results to {args.output.resolve()}")


if __name__ == '__main__':
    main()
