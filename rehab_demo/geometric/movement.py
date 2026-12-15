
import numpy as np
import pandas as pd
from tracking import coords
from collections import Counter
from config import REQUIRE_CONSENSUS_EVIDENCE, LEG_SIDE_RATIO
from config import (SKIP_S, WINDOW_S, MIN_COVERAGE, MIN_MOTION, BASELINE_S, TORSO_SHIFT_LIMIT, TORSO_SMOOTH_FRAMES, TORSO_MIN_CHANGE_S)


def motion_scores(df):
    win = df[(df.time_s >= SKIP_S) & (df.time_s < SKIP_S + WINDOW_S)]
    scores = {}

    for side in ('left', 'right'):
        part = win[win.side == side]
        parts = {'leg': ('hip', 'knee', 'ankle', 'knee_angle'), 'arm': ('shoulder', 'elbow', 'wrist', 'elbow_angle')}

        for limb, (root, mid, tip, angle) in parts.items():
            good = part[[f'{j}_{a}' for j in (root, mid, tip) for a in 'xy']].notna().all(axis=1)
            good &= part[angle + '_status'].isin(['observed', 'estimated'])
            coverage = float(good.mean()) if len(good) else 0

            if good.sum() < 12 or coverage < MIN_COVERAGE:
                continue

            p = part.loc[good]
            length = np.median(np.linalg.norm(coords(p, mid) - coords(p, root), axis=1))
            if not np.isfinite(length) or length < 5:
                continue

            movement = (coords(p, tip) - coords(p, root)) / length
            spread = float(np.linalg.norm(np.quantile(movement, .9, axis=0) - np.quantile(movement, .1, axis=0)))
            ang = p[angle].dropna()
            angular = float((ang.quantile(.9) - ang.quantile(.1)) / 90) if len(ang) >= 12 else 0
            scores[side, limb] = {'M': spread, 'A': angular, 'score': .8 * spread + .2 * angular, 'coverage': coverage}

    return scores


def local_choice(scores):
    valid = {key: val['score'] for key, val in scores.items() if val['score'] >= MIN_MOTION}
    if not valid:
        return set()

    limb = max(valid, key=valid.get)[1]
    peak = max(score for (side, part), score in valid.items() if part == limb)
    return {key for key, score in valid.items() if key[1] == limb and score >= .35 * peak}


def vote(items):
    votes = Counter(key for item in items for key in item['local'])
    if not votes:
        return set()

    best = max(votes.values())
    return {key for key, count in votes.items() if count >= max(2, best - 1)}


def vote_rescue(items):
    common = vote(items)
    if not common:
        return common

    types = {limb for _, limb in common}
    votes = Counter(key for item in items for key in item['local'])

    for key, count in votes.items():
        if key in common or key[1] not in types or count < 2:
            continue

        support = sum(key in item['local'] and item['scores'].get(key, {}).get('coverage', 0) >= MIN_COVERAGE
            and item['scores'].get(key, {}).get('score', 0) >= MIN_MOTION for item in items)

        if support >= 2:
            common.add(key)

    return common


def foot_spread(df):
    out = {}
    for side in ('left', 'right'):
        d = df[df.side == side].drop_duplicates('frame')
        if 'foot_cx' not in d:
            return out
        centre = (coords(d, 'torso_top') + coords(d, 'torso_bottom')) / 2
        v = (d[['foot_cx', 'foot_cy']].to_numpy(float) - centre) / np.nanmedian(d.body_scale.to_numpy(float))
        ok = np.isfinite(v).all(1)
        out[side] = float(np.linalg.norm(np.quantile(v[ok], .9, 0) - np.quantile(v[ok], .1, 0))) if ok.sum() >= 30 else np.nan
    return out


def leg_sides(items, common):
    limbs = Counter(limb for item in items for _, limb in (common or item['local']))
    if not limbs or limbs.most_common(1)[0][0] != 'leg':
        return common
    spread = pd.DataFrame([foot_spread(item['df']) for item in items]).median()
    if spread.empty or not spread.notna().any():
        return common
    top = spread.idxmax()
    return {(side, 'leg') for side in spread.index if side == top or spread[side] >= LEG_SIDE_RATIO * spread[top]}


def torso_shift(df):
    frames = df.drop_duplicates('frame').sort_values('frame')
    if 'head_cx' not in frames:
        return pd.Series(np.nan, index=frames.frame.to_numpy())
    t = frames.time_s.to_numpy(float)
    m = (t >= BASELINE_S[0]) & (t < BASELINE_S[1])
    scale = np.nanmedian(frames.body_scale.to_numpy(float))
    shift = np.zeros(len(frames))
    for name in ('torso', 'head'):
        p = frames[[name + '_cx', name + '_cy']].rolling(TORSO_SMOOTH_FRAMES, center=True, min_periods=1).median().to_numpy(float)
        ref = np.nanmedian(p[m], axis=0) if np.isfinite(p[m]).all(1).any() else np.full(2, np.nan)
        shift += np.linalg.norm(p - ref, axis=1) / scale / 2
    return pd.Series(shift, index=frames.frame.to_numpy())


def frame_rate(df):
    t = df.drop_duplicates('frame').sort_values('frame').time_s.to_numpy(float)
    return 1 / np.median(np.diff(t)) if len(t) > 1 else np.nan


def torso_status(shift, fps):
    shift = pd.Series(shift, dtype=float)
    over = (shift > TORSO_SHIFT_LIMIT).to_numpy()
    run = np.cumsum(np.r_[True, over[1:] != over[:-1]]) if len(over) else np.array([], int)
    length = np.bincount(run)[run] if len(over) else np.array([], int)
    changed = over & (length >= (int(round(TORSO_MIN_CHANGE_S * fps)) if np.isfinite(fps) else 1))
    return np.select([shift.isna().to_numpy(), ~changed], ['UNKNOWN', 'STABLE'], default='CHANGED')


def annotate(df, item, common):
    df = df.copy()
    local, scores = item['local'], item['scores']

    if common:
        chosen = set(common)
        if REQUIRE_CONSENSUS_EVIDENCE:
            chosen &= set(scores)
    else:
        chosen = set(local)

    sources = {}
    for key in chosen:
        if key in local and key in common:
            sources[key] = 'local+consensus'
        elif key in common:
            sources[key] = 'consensus'
        else:
            sources[key] = 'local'

    show = lambda keys: ','.join(f'{side}_{limb}' for side, limb in sorted(keys)) or 'unknown'
    df['local_choice'] = show(local)
    df['consensus_choice'] = show(common)
    df['selected'] = show(chosen)
    df['active_limb'] = next(iter(chosen))[1] if chosen else None
    df['active_sides'] = ','.join(side for side in ('left', 'right') if (side, df['active_limb'].iloc[0]) in chosen) if chosen else ''
    df['is_active'] = [(side, limb) in chosen for side, limb in zip(df.side, df.active_limb)]
    df['decision_source'] = [sources.get((side, limb), 'unknown') for side, limb in zip(df.side, df.active_limb)]

    for limb in ('arm', 'leg'):
        for side in ('left', 'right'):
            key = side, limb
            df[f'{side}_{limb}_active'] = key in chosen
            df[f'{side}_{limb}_score'] = scores.get(key, {}).get('score', np.nan)

    df['movement_score'] = [scores.get((side, limb), {}).get('score', np.nan) for side, limb in zip(df.side, df.active_limb)]
    df['movement_coverage'] = [scores.get((side, limb), {}).get('coverage', np.nan) for side, limb in zip(df.side, df.active_limb)]

    ref = df[(df.time_s >= BASELINE_S[0]) & (df.time_s < BASELINE_S[1])].drop_duplicates('frame').torso_tilt_signed.dropna()
    baseline = float(ref.median()) if len(ref) >= 5 else np.nan
    df['torso_reference'] = baseline
    df['torso_change'] = (df.torso_tilt_signed - baseline).abs()
    shift = torso_shift(df)
    df['torso_shift'] = df.frame.map(shift)
    df['torso_status'] = df.frame.map(pd.Series(torso_status(shift, frame_rate(df)), index=shift.index))
    return df, chosen


def with_weight(scores, weight):
    return {key: {**val, 'score': weight * val['M'] + (1 - weight) * val['A']} for key, val in scores.items()}
