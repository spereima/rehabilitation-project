import json
import numpy as np
import pandas as pd
from config import CORRECTION_FILE, FUSION_POWER, FUSION_MIN_COVERAGE, ROM_RELIABILITY, TARGET, SUBJECTS, EXERCISES, CAMERAS


def rom(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return np.percentile(values, 95) - np.percentile(values, 5) if len(values) >= 10 else np.nan


def rom_reliability(fused):
    roms = np.array([rom(fused[c]) for c in fused.columns if c.endswith('_corrected') and c.startswith('cam')])
    roms = roms[np.isfinite(roms)]
    centre = np.median(roms) if len(roms) else np.nan
    if not centre > 0:
        return np.nan, 'unknown'
    spread = float((roms.max() - roms.min()) / centre)
    return spread, 'high' if spread <= ROM_RELIABILITY[0] else 'medium' if spread <= ROM_RELIABILITY[1] else 'low'


def load_params(path=CORRECTION_FILE):
    return json.loads(path.read_text(encoding='utf-8'))


def angle_column(exercise):
    return TARGET[exercise][1] + '_angle_hybrid_smooth'


def yolo_column(exercise):
    return TARGET[exercise][1] + '_angle_yolo_hybrid_smooth'


def correct(values, exercise, camera, params):
    p = params['params'].get(exercise, {}).get(camera)
    if p is None:
        return np.full(len(values), np.nan)
    return p['a'] * np.asarray(values, float) + p['b']


def fuse(angles_by_camera, exercise, params, power=None):
    if 'with_yolo' in params and any(c.startswith('y') for c in angles_by_camera):
        params = params['with_yolo']
    power = params.get('fusion_power', FUSION_POWER) if power is None else power
    frames = np.sort(np.unique(np.concatenate([s.index.to_numpy() for s in angles_by_camera.values()])))
    out = pd.DataFrame(index=pd.Index(frames, name='frame'))
    weights = {}
    for cam, series in sorted(angles_by_camera.items()):
        p = params['params'].get(exercise, {}).get(cam)
        if p is None:
            continue
        out[cam + '_corrected'] = correct(series.reindex(frames).to_numpy(), exercise, cam, params)
        if p['train_coverage'] >= FUSION_MIN_COVERAGE and np.isfinite(p['train_mae']):
            weights[cam] = 1.0 / p['train_mae'] ** power
    if not weights:
        out['fused'] = np.nan
        return out
    est = np.array([out[c + '_corrected'].to_numpy() for c in weights])
    w = np.where(np.isfinite(est), np.array(list(weights.values()))[:, None], 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        out['fused'] = (np.nan_to_num(est) * w).sum(0) / w.sum(0)
    scale = params.get('fused_scale', {}).get(exercise)
    if scale is not None:
        out['fused'] = scale['a'] * out['fused'] + scale['b']
    out['cameras_used'] = (w > 0).sum(0)
    return out


def read_target_angles(per_video, subject, exercise, yolo=True):
    side, _ = TARGET[exercise]
    column = angle_column(exercise)
    result, times = {}, None
    for cam in CAMERAS:
        file = per_video / f'{subject}_{exercise}_{cam}' / 'frames.csv'
        if not file.exists():
            continue
        header = pd.read_csv(file, nrows=0).columns
        if column not in header:
            continue
        extra = [yolo_column(exercise)] if yolo and yolo_column(exercise) in header else []
        df = pd.read_csv(file, usecols=['frame', 'time_s', 'side', column] + extra)
        df = df[df.side == side].drop_duplicates('frame').set_index('frame')
        result[cam] = df[column]
        if extra:
            result['y' + cam] = df[extra[0]]
        times = df.time_s if times is None else times.combine_first(df.time_s)
    return result, times


def fuse_all(output, params=None):
    params = params or load_params()
    folder = output / 'fused'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in SUBJECTS:
        for exercise in EXERCISES:
            angles, times = read_target_angles(output / 'per_video', subject, exercise)
            if not angles:
                continue
            fused = fuse(angles, exercise, params)
            fused.insert(0, 'time_s', times.reindex(fused.index).to_numpy())
            fused.to_csv(folder / f'{subject}_{exercise}.csv')
            values = fused.fused.to_numpy(float)
            values = values[np.isfinite(values)]
            side, joint = TARGET[exercise]
            spread, reliability = rom_reliability(fused)
            rows.append(dict(subject=subject, exercise=exercise, side=side, joint=joint, frames=len(fused),
                coverage_pct=round(100 * len(values) / max(len(fused), 1), 2), cameras=sum(not c.startswith('y') for c in angles), yolo_estimates=sum(c.startswith('y') for c in angles),
                fused_mean=round(float(values.mean()), 2) if len(values) else np.nan,
                fused_rom=round(float(np.percentile(values, 95) - np.percentile(values, 5)), 2) if len(values) >= 10 else np.nan,
                camera_rom_spread=round(spread, 3), rom_reliability=reliability))
    pd.DataFrame(rows).to_csv(output / 'fused_summary.csv', index=False)
    return len(rows)


if __name__ == '__main__':
    from config import OUTPUT
    print('fused videos:', fuse_all(OUTPUT), '->', OUTPUT / 'fused')
