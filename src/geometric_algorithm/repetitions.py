import numpy as np
import pandas as pd
from config import (REP_SIGNAL, REP_MAX_GAP_S, REP_PRE_SMOOTH_S, REP_PERIOD_RANGE_S, REP_FIRST_PEAK_RATIO,
    REP_MIN_AMPLITUDE, REP_SMOOTH_FRAC, REP_PROMINENCE, REP_DISTANCE_FRAC)
from scipy.signal import find_peaks, savgol_filter, medfilt


def amplitude(y):
    return float(np.percentile(y, 95) - np.percentile(y, 5))


def rep_signal(raw, fps):
    x = pd.Series(raw, dtype=float).interpolate(limit=int(REP_MAX_GAP_S * fps), limit_area='inside')
    idx = np.flatnonzero(x.notna().to_numpy())
    if len(idx) < 3 * fps:
        return None, 0
    return x.iloc[idx[0]:idx[-1] + 1].interpolate().to_numpy(float), int(idx[0])


def video_signals(df, chosen):
    ts = df.drop_duplicates('frame').sort_values('frame').time_s.to_numpy(float)
    fps = 1 / np.median(np.diff(ts)) if len(ts) > 1 else np.nan
    signals = []
    if not np.isfinite(fps) or fps <= 0:
        return fps, signals
    for side, limb in sorted(chosen):
        column = REP_SIGNAL.get(limb)
        data = df[df.side == side].sort_values('frame')
        if column not in data:
            continue
        raw = data[column].to_numpy(float)
        y, start = rep_signal(raw, fps)
        if y is None:
            continue
        signals.append({'side': side, 'limb': limb, 'y': y, 'time_s': data.time_s.to_numpy(float)[start:start + len(y)],
            'quality': amplitude(y) * np.isfinite(raw).mean()})
    return fps, signals


def autocorrelation(y, fps):
    k = int(REP_PRE_SMOOTH_S * fps) | 1
    z = medfilt(y, k) if 3 <= k < len(y) else y
    z = z - z.mean()
    f = np.fft.rfft(z, 2 * len(z))
    ac = np.fft.irfft(f * np.conj(f))[:len(z)]
    return ac / ac[0] if ac[0] > 0 else None


def exercise_period(videos, limits=REP_PERIOD_RANGE_S):
    acs, fps = [], None
    for rate, signals in videos:
        for s in signals:
            if s['quality'] < REP_MIN_AMPLITUDE:
                continue
            ac = autocorrelation(s['y'], rate)
            if ac is not None:
                acs.append(ac)
                fps = fps or rate
    if not acs:
        return None
    n = min(len(a) for a in acs)
    mean = sum(a[:n] for a in acs) / len(acs)
    lo, hi = int(limits[0] * fps), min(int(limits[1] * fps), n - 1)
    if hi <= lo + 2:
        return None
    seg = mean[lo:hi]
    peaks, _ = find_peaks(seg)
    peaks = peaks[seg[peaks] > 0]
    if not len(peaks):
        return None
    good = peaks[seg[peaks] >= REP_FIRST_PEAK_RATIO * seg[peaks].max()]
    return float((good[0] + lo) / fps)


def count_cycles(y, fps, period):
    amp = amplitude(y)
    if amp < REP_MIN_AMPLITUDE or not period:
        return np.array([], dtype=int)
    w = int(max(5, REP_SMOOTH_FRAC * period * fps)) | 1
    if w < len(y):
        y = savgol_filter(y, w, 2)
    rest = np.median(y[:max(3, int(fps))])
    sign = 1.0 if np.median(y) >= rest else -1.0
    peaks, _ = find_peaks(sign * y, prominence=REP_PROMINENCE * amp, distance=max(3, int(REP_DISTANCE_FRAC * period * fps)))
    return peaks


def video_repetitions(fps, signals, period):
    if not signals:
        return {'repetitions': np.nan, 'repetition_side': None, 'repetition_period_s': period, 'repetition_times_s': ''}
    best = max(signals, key=lambda s: s['quality'])
    peaks = count_cycles(best['y'], fps, period)
    return {'repetitions': int(len(peaks)), 'repetition_side': best['side'], 'repetition_period_s': round(period, 3) if period else np.nan,
        'repetition_times_s': ' '.join(f'{t:.2f}' for t in best['time_s'][peaks])}
