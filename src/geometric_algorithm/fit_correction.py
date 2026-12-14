import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from config import OUTPUT, GT_JSON, CORRECTION_FILE, TRAIN_SUBJECTS, TEST_SUBJECTS, TARGET, CAMERAS, FUSION_POWER
from correction import read_target_angles, fuse, rom


def load_ground_truth(path):
    out = {}
    for rec in json.loads(Path(path).read_text(encoding='utf-8'))['data']:
        rows = [(f['id'], f['joints'].get('angle')) for f in (rec['frames'] or []) if f and f.get('joints')]
        rows = [(i, a) for i, a in rows if a not in (None, 0.0)]
        if rows:
            out[int(rec['folder']), rec['exercise']] = pd.Series(dict(rows), dtype=float)
    return out


def fit_amplitude(groups):
    ratios, xs, ys = [], [], []
    for x, y in groups:
        ok = np.isfinite(x) & np.isfinite(y)
        xs.append(x[ok])
        ys.append(y[ok])
        if ok.sum() < 30:
            continue
        rx, ry = rom(x[ok]), rom(y[ok])
        if rx > 1.0:
            ratios.append(ry / rx)
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) < 30:
        return 1.0, 0.0
    a = float(np.median(ratios)) if ratios else 1.0
    return a, float(np.median(y - a * x))


def pairs(subjects, gt):
    parts = []
    for subject in subjects:
        for exercise in TARGET:
            truth = gt.get((subject, exercise))
            if truth is None:
                continue
            angles, _ = read_target_angles(OUTPUT / 'per_video', subject, exercise)
            for cam, series in angles.items():
                parts.append(pd.DataFrame(dict(subject=subject, exercise=exercise, camera=cam, frame=truth.index,
                    truth=truth.to_numpy(), estimate=series.reindex(truth.index).to_numpy())))
    return pd.concat(parts, ignore_index=True)


def fit(train):
    params = {}
    for (exercise, cam), g in train.groupby(['exercise', 'camera']):
        x, y = g.estimate.to_numpy(float), g.truth.to_numpy(float)
        a, b = fit_amplitude([(gs.estimate.to_numpy(float), gs.truth.to_numpy(float)) for _, gs in g.groupby('subject')])
        r = np.abs(a * x + b - y)
        params.setdefault(exercise, {})[cam] = dict(a=a, b=b,
            train_mae=float(np.nanmean(r)) if np.isfinite(r).sum() > 30 else float('inf'),
            train_mae_uncorrected=float(np.nanmean(np.abs(x - y))) if np.isfinite(x).any() else float('inf'),
            train_coverage=float(np.isfinite(x).mean()), train_frames=int(len(x)))
    return params


def fit_fused_scale(train, data):
    scale = {}
    for exercise, ge in train.groupby('exercise'):
        groups = []
        for _, g in ge.groupby('subject'):
            truth = g.drop_duplicates('frame').set_index('frame').truth
            f = fuse({cam: gc.set_index('frame').estimate for cam, gc in g.groupby('camera')}, exercise, data)
            groups.append((f.fused.to_numpy(float), truth.reindex(f.index).to_numpy(float)))
        a, b = fit_amplitude(groups)
        scale[exercise] = dict(a=a, b=b)
    return scale


def evaluate(test, params):
    rows = []
    for (subject, exercise), g in test.groupby(['subject', 'exercise']):
        truth = g.drop_duplicates('frame').set_index('frame').truth
        angles = {cam: gc.set_index('frame').estimate for cam, gc in g.groupby('camera')}
        f = fuse(angles, exercise, params)
        for cam in angles:
            col = cam + '_corrected'
            if col in f:
                rows.append(dict(kind='per camera', subject=subject, exercise=exercise,
                                 err=(f[col] - truth.reindex(f.index)).abs().to_numpy()))
        rows.append(dict(kind='fused', subject=subject, exercise=exercise, err=(f.fused - truth.reindex(f.index)).abs().to_numpy(),
                         rom_err=rom(f.fused.to_numpy(float)) - rom(truth.reindex(f.index).to_numpy(float))))
    for kind in ('per camera', 'fused'):
        e = np.concatenate([r['err'] for r in rows if r['kind'] == kind])
        print(f'TEST {kind:10s}: angle MAE {np.nanmean(e):.2f} deg, coverage {100 * np.isfinite(e).mean():.1f}%')
    r = np.array([row['rom_err'] for row in rows if row['kind'] == 'fused'])
    print(f'TEST fused ROM : MAE {np.nanmean(np.abs(r)):.2f} deg, mean bias {np.nanmean(r):+.2f} deg')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', default=str(GT_JSON))
    ap.add_argument('--evaluate', action='store_true')
    args = ap.parse_args()
    gt = load_ground_truth(args.gt)
    everything = pairs(TRAIN_SUBJECTS, gt)
    yolo = everything.camera.str.startswith('y')
    train = everything[~yolo]
    params = fit(train)
    data = dict(method='hybrid angle + amplitude-matched correction per exercise/camera + weighted 5-camera fusion + fused amplitude scale',
                angle_column='<joint>_angle_hybrid_smooth of the TARGET side', train_subjects=TRAIN_SUBJECTS,
                fusion_power=FUSION_POWER, params=params)
    data['fused_scale'] = fit_fused_scale(train, data)
    if yolo.any():
        with_yolo = dict(fusion_power=FUSION_POWER, params=fit(everything))
        with_yolo['fused_scale'] = fit_fused_scale(everything, with_yolo)
        data['with_yolo'] = with_yolo
    CORRECTION_FILE.write_text(json.dumps(data, indent=1), encoding='utf-8')
    print('saved', CORRECTION_FILE, f'({sum(len(v) for v in params.values())} exercise/camera pairs)')
    if args.evaluate:
        test = pairs(TEST_SUBJECTS, gt)
        print('masks only:')
        evaluate(test[~test.camera.str.startswith('y')], data)
        if 'with_yolo' in data:
            print('masks + YOLO:')
            evaluate(test, data)


if __name__ == '__main__':
    main()
