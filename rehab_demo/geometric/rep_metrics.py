import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from config import (TARGET, REP_MAX_GAP_S, REP_DISTANCE_FRAC, REP_SMOOTH_FRAC,
    METRIC_SMOOTH_S, SPARC_CUTOFF_HZ, SPARC_AMPLITUDE, REP_MIN_COVERAGE)


def fill_gaps(values, fps):
    x = pd.Series(values, dtype=float).interpolate(limit=int(REP_MAX_GAP_S * fps), limit_area='inside')
    return x.to_numpy(float)


def smooth(y, fps, seconds=None):
    seconds = METRIC_SMOOTH_S if seconds is None else seconds
    w = int(round(seconds * fps)) | 1
    if w < 5 or not np.isfinite(y).all() or len(y) <= w:
        return y
    return savgol_filter(y, w, 2)


def velocity(y, fps, seconds=None):
    return np.gradient(smooth(y, fps, seconds), 1 / fps)


def sparc(speed, fps, cutoff=None, threshold=None, pad=4):
    cutoff = SPARC_CUTOFF_HZ if cutoff is None else cutoff
    threshold = SPARC_AMPLITUDE if threshold is None else threshold
    speed = np.asarray(speed, float)
    if len(speed) < 8 or not np.isfinite(speed).all() or speed.max() <= 0:
        return np.nan
    n = int(2 ** (np.ceil(np.log2(len(speed))) + pad))
    freq = np.arange(n) * fps / n
    spectrum = np.abs(np.fft.fft(speed, n))
    spectrum = spectrum / spectrum.max()
    keep = freq <= cutoff
    freq, spectrum = freq[keep], spectrum[keep]
    above = np.flatnonzero(spectrum >= threshold)
    freq, spectrum = freq[above[0]:above[-1] + 1], spectrum[above[0]:above[-1] + 1]
    if len(freq) < 2:
        return np.nan
    return float(-np.sum(np.sqrt((np.diff(freq) / (freq[-1] - freq[0])) ** 2 + np.diff(spectrum) ** 2)))


def peaks_of(y, fps, period, count):
    if not period or not np.isfinite(period) or not count or not np.isfinite(count) or count < 1:
        return np.array([], dtype=int), 1.0
    w = int(max(5, REP_SMOOTH_FRAC * period * fps)) | 1
    z = savgol_filter(y, w, 2) if w < len(y) else y
    rest = np.median(z[:max(3, int(fps))])
    sign = 1.0 if np.median(z) >= rest else -1.0
    peaks, info = find_peaks(sign * z, prominence=0, distance=max(3, int(REP_DISTANCE_FRAC * period * fps)))
    if len(peaks) > count:
        peaks = np.sort(peaks[np.argsort(info['prominences'])[::-1][:int(count)]])
    return peaks, sign


def boundaries(y, fps, period, count):
    peaks, sign = peaks_of(y, fps, period, count)
    if not len(peaks):
        return []
    w = int(max(5, REP_SMOOTH_FRAC * period * fps)) | 1
    z = sign * (savgol_filter(y, w, 2) if w < len(y) else y)
    span = int(period * fps)
    cuts = [max(0, peaks[0] - span) + int(np.argmin(z[max(0, peaks[0] - span):peaks[0] + 1]))]
    for a, b in zip(peaks[:-1], peaks[1:]):
        cuts.append(a + int(np.argmin(z[a:b + 1])))
    end = min(len(z), peaks[-1] + span + 1)
    cuts.append(peaks[-1] + int(np.argmin(z[peaks[-1]:end])))
    return [(cuts[k], cuts[k + 1], peaks[k]) for k in range(len(peaks))]


def describe(y, fps, start, end, smooth_s=None, cutoff=None):
    seg = y[start:end + 1]
    if len(seg) < 5 or np.isfinite(seg).mean() < REP_MIN_COVERAGE:
        return dict(duration_s=round((end - start) / fps, 3), rom_deg=np.nan, peak_velocity_deg_s=np.nan, mean_velocity_deg_s=np.nan, sparc=np.nan)
    seg = pd.Series(seg).interpolate(limit_direction='both').to_numpy(float)
    v = velocity(seg, fps, smooth_s)
    s = smooth(seg, fps, smooth_s)
    return dict(duration_s=round((end - start) / fps, 3), rom_deg=round(float(s.max() - s.min()), 2),
        peak_velocity_deg_s=round(float(np.abs(v).max()), 2), mean_velocity_deg_s=round(float(np.abs(v).mean()), 2),
        sparc=round(sparc(np.abs(v), fps, cutoff), 3))


def recording_metrics(frames, angle, fps, period, count):
    y = fill_gaps(angle, fps)
    ok = np.flatnonzero(np.isfinite(y))
    if len(ok) < 3 * fps:
        return []
    first, last = ok[0], ok[-1]
    core = pd.Series(y[first:last + 1]).interpolate().to_numpy(float)
    rows = []
    for k, (a, b, p) in enumerate(boundaries(core, fps, period, count)):
        rows.append(dict(repetition=k + 1, start_frame=int(frames[first + a]), peak_frame=int(frames[first + p]), end_frame=int(frames[first + b]),
            **describe(y, fps, first + a, first + b)))
    return rows


def recording_summary(rows):
    if not rows:
        return dict(repetitions=0)
    d = pd.DataFrame(rows)
    cv = lambda x: round(float(100 * x.std(ddof=0) / x.mean()), 1) if len(x.dropna()) >= 2 and x.mean() > 0 else np.nan
    return dict(repetitions=len(d), rom_mean_deg=round(d.rom_deg.mean(), 2), rom_cv_pct=cv(d.rom_deg),
        duration_mean_s=round(d.duration_s.mean(), 2), duration_cv_pct=cv(d.duration_s),
        peak_velocity_mean_deg_s=round(d.peak_velocity_deg_s.mean(), 1), sparc_mean=round(d.sparc.mean(), 3))


def metrics_all(output):
    counts = output / 'exercise_repetitions.csv'
    if not counts.exists() or not (output / 'fused').exists():
        return 0
    counts = pd.read_csv(counts)
    counts = {(int(r.subject), f'{int(r.exercise):02d}'): (r.period_s, r.repetitions) for r in counts.itertuples()}
    reps, summary = [], []
    for file in sorted((output / 'fused').glob('*.csv')):
        subject, exercise = file.stem.split('_')
        key = (int(subject), exercise)
        if key not in counts:
            continue
        fused = pd.read_csv(file, usecols=['frame', 'time_s', 'fused']).set_index('frame')
        fused = fused.reindex(np.arange(fused.index.min(), fused.index.max() + 1))
        times = fused.time_s.interpolate(limit_direction='both').to_numpy(float)
        steps = np.diff(times)
        fps = 1 / np.median(steps[steps > 0]) if (steps > 0).any() else np.nan
        if not np.isfinite(fps):
            continue
        period, count = counts[key]
        rows = recording_metrics(fused.index.to_numpy(), fused.fused.to_numpy(float), fps, period, count)
        side, joint = TARGET[exercise]
        info = dict(subject=key[0], exercise=exercise, side=side, joint=joint)
        index = {f: i for i, f in enumerate(fused.index)}
        for row in rows:
            reps.append({**info, **row, 'start_s': round(float(times[index[row['start_frame']]]), 3),
                'end_s': round(float(times[index[row['end_frame']]]), 3)})
        summary.append({**info, **recording_summary(rows)})
    columns = ['subject', 'exercise', 'side', 'joint', 'repetition', 'start_frame', 'peak_frame', 'end_frame', 'start_s', 'end_s',
        'duration_s', 'rom_deg', 'peak_velocity_deg_s', 'mean_velocity_deg_s', 'sparc']
    pd.DataFrame(reps, columns=columns).to_csv(output / 'repetition_metrics.csv', index=False)
    pd.DataFrame(summary).to_csv(output / 'repetition_summary.csv', index=False)
    return len(summary)


if __name__ == '__main__':
    from config import OUTPUT
    print('recordings:', metrics_all(OUTPUT), '->', OUTPUT / 'repetition_metrics.csv')
