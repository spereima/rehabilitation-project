"""Check published splits, hashes and frame metrics without loading any models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "results/cross_validation"
SCORE = ROOT / "results/physio_score"
TEST = CV / "test_evaluation"
KEY = ["subject", "exercise", "camera", "frame_id"]
ANGLE = "ground_truth_angle"
PRED = "predicted_angle"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, label):
    if not condition:
        raise ValueError(f"Check failed for {label}")


def load(path, subjects, expected_hash):
    check(digest(path) == expected_hash, path)
    table = pd.read_csv(path, usecols=KEY + [ANGLE, PRED])
    for col in ("subject", "exercise", "frame_id"):
        values = pd.to_numeric(table[col])
        check(values.eq(values.astype(int)).all(), col)
        table[col] = values.astype(int)
    check(set(table.subject) == subjects, path)
    check(set(table.camera) == {f"cam{i}" for i in range(5)}, path)
    check(not table.duplicated(KEY).any(), path)
    check(np.isfinite(table[[ANGLE, PRED]]).all().all(), path)
    return table


def metrics(table):
    error = table[PRED] - table[ANGLE]
    return [len(error), error.abs().mean(), np.sqrt((error**2).mean())]


def verify():
    identity_path = SCORE / "feature_identity.json"
    identity = read(identity_path)
    audit = read(CV / "artifact_identity.json")
    check(digest(identity_path) == audit["score_run"], identity_path)
    for name, expected in audit["files"].items():
        check(digest(ROOT / name) == expected, name)
    selected = pd.read_csv(CV / "best_logged_validation_by_fold.csv").set_index(["modality", "fold"])
    dev = set(identity["train_subjects"])
    test = set(identity["test_subjects"])
    check(test == {0, 3, 7, 8, 20, 23} and dev == set(range(27)) - test, "split")
    folds = []
    for i in range(1, 6):
        split = read(CV / f"splits/fold_{i}.json")
        held = set(map(int, split["val"]))
        check(set(map(int, split["train"])) == dev - held, i)
        check(set(map(int, split["test"])) == test, i)
        folds.append(held)
    check(set.union(*folds) == dev and sum(map(len, folds)) == len(dev), "folds")
    angles = pd.read_csv(SCORE / "angle_metrics.csv").set_index(["modality", "split"])
    common = pd.read_csv(TEST / "common_frame_comparison.csv").set_index("modality")
    fold_metrics = pd.read_csv(CV / "oof_by_fold.csv").set_index(["modality", "fold"])
    final = {}
    cols = ["frames", "mae", "rmse"]
    for mod, hashes in identity["prediction_sha256"].items():
        parts = []
        for i, subjects in enumerate(folds, 1):
            name = f"{mod}_fold_{i}"
            path = CV / mod / f"fold_{i}" / name / f"{name}_angles.csv"
            check(path.with_suffix(".sha256").read_text().strip() ==
                  selected.loc[(mod, i), "checkpoint_sha256"], name)
            check(fold_metrics.loc[(mod, i), "predictions_sha256"] == hashes["oof"][i - 1], name)
            part = load(path, subjects, hashes["oof"][i - 1])
            np.testing.assert_allclose(metrics(part), fold_metrics.loc[(mod, i), cols].astype(float))
            parts.append(part)
        directory = TEST / mod
        provenance = read(directory / "prediction_provenance.json")
        if mod == "of_gmflow":
            checkpoint = provenance["checkpoint"]["sha256"]
            prediction = provenance["predictions"]["sha256"]
            norm = provenance["normalization"]["sha256"]
        else:
            checkpoint = provenance["checkpoint_sha256"]
            prediction = provenance["predictions_sha256"]
            norm = provenance["normalization_sha256"]
        model = ROOT / "models" / mod
        check(digest(model / "epoch_3.pth") == checkpoint, mod)
        check(digest(model / "final_train_norm_params.json") == norm, mod)
        table = load(directory / "all_predictions.csv", test, prediction)
        summary = read(directory / "summary.json")
        np.testing.assert_allclose(metrics(table), [
            summary["test_frames"], summary["test_mae"], summary["test_rmse"]
        ], rtol=1e-10)
        for split, data in [("train_oof", pd.concat(parts)), ("test", table)]:
            np.testing.assert_allclose(metrics(data), angles.loc[(mod, split), cols], rtol=1e-10)
        final[mod] = table.set_index(KEY)
        print(mod, "verified")
    frames = final["sils"].index
    for table in final.values():
        frames = frames.intersection(table.index)
    for mod, table in final.items():
        shared = table.loc[frames]
        np.testing.assert_allclose(shared[ANGLE], final["sils"].loc[frames, ANGLE], atol=1e-4, rtol=0)
        np.testing.assert_allclose(metrics(shared), common.loc[mod, cols], rtol=1e-10)
    print(len(frames), "common test frames")


if __name__ == "__main__":
    verify()
