import numpy as np
import pandas as pd

CAMERAS = ['cam0', 'cam1', 'cam2', 'cam3', 'cam4']
SEGMENTS = ['thigh', 'shin', 'upper_arm', 'lower_arm']
LIMBS = ['left_leg', 'right_leg', 'left_arm', 'right_arm']
ANGLES = ['hip_angle_2d', 'knee_angle', 'ankle_angle', 'shoulder_angle_2d', 'elbow_angle', 'wrist_angle']


def tilt(dx, dy):
    return np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))


def spread(x):
    x = x.dropna()
    return x.quantile(0.95) - x.quantile(0.05) if len(x) else np.nan


def middle(x):
    x = x.dropna()
    return x.median() if len(x) else np.nan


def rhythm(x, time, period):
    ok = x.notna().to_numpy()
    if ok.sum() < 30 or not np.isfinite(period) or period <= 0:
        return np.nan
    x, time = x.to_numpy(float)[ok], time.to_numpy(float)[ok]
    wave = np.exp(-2j * np.pi * time / period)
    return 2 * abs(np.mean((x - x.mean()) * wave))


def camera_features(g, cam, period):
    left = g[g.side == 'left']
    torso = tilt(left.torso_top_x - left.torso_bottom_x, left.torso_top_y - left.torso_bottom_y)
    row = {f'{cam}_torso_tilt': middle(torso), f'{cam}_torso_move': spread(torso)}
    for side in ('left', 'right'):
        d = g[g.side == side]
        for s in SEGMENTS:
            t = tilt(d[f'{s}_axis_x'], d[f'{s}_axis_y'])
            row[f'{cam}_{side}_{s}_tilt'] = middle(t)
            row[f'{cam}_{side}_{s}_move'] = spread(t)
            row[f'{cam}_{side}_{s}_rhythm'] = rhythm(t, d.time_s, period)
            row[f'{cam}_{side}_{s}_size'] = middle(d[f'{s}_pixels'] / left.torso_pixels.median())
        for a in ANGLES:
            row[f'{cam}_{side}_{a}_rom'] = spread(d[f'{a}_smooth'])
            row[f'{cam}_{side}_{a}_mean'] = middle(d[f'{a}_smooth'])
            row[f'{cam}_{side}_{a}_rhythm'] = rhythm(d[f'{a}_smooth'], d.time_s, period)
    return row


def summary_features(row, v, period, repetitions):
    for limb in LIMBS:
        row[f'{limb}_active'] = v.consensus.str.contains(limb).mean()
        row[f'{limb}_score'] = v[f'{limb}_score'].median()
    row['repetition_left'] = (v.repetition_side == 'left').mean()
    row['repetitions'] = repetitions
    row['period_s'] = period
    row['frames'] = v.frames.median()
    row['torso_stable_pct'] = v.torso_stable_pct.median()
    return row


def side_differences(df):
    names = sorted({c.split('_', 2)[2] for c in df.columns if c.startswith('cam0_left_')})
    diff = {}
    for n in names:
        per_camera = [df[f'{cam}_left_{n}'] - df[f'{cam}_right_{n}'] for cam in CAMERAS]
        for cam, d in zip(CAMERAS, per_camera):
            diff[f'{cam}_diff_{n}'] = d
        diff[f'diff_{n}'] = pd.concat(per_camera, axis=1).median(axis=1)
    return pd.concat([df, pd.DataFrame(diff)], axis=1)
