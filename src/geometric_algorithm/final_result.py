import json
from pathlib import Path

import numpy as np
import pandas as pd

from rep_metrics import describe

RESULTS = Path(__file__).resolve().parents[2] / 'results' / 'final_test' / 'combined_angle'
FPS = 30


def rep_rom_error(d, reps, column):
    errors = []
    for (subject, exercise), r in d.groupby(['subject', 'exercise']):
        frames = np.arange(r.frame.min(), r.frame.max() + 1)
        r = r.set_index('frame').reindex(frames)
        y, ref = r[column].to_numpy(float), r.mocap.to_numpy(float)
        for rep in reps[(reps.subject == subject) & (reps.exercise == exercise)].itertuples():
            start, end = rep.init_frame - frames[0], min(rep.final_frame, frames[-1]) - frames[0]
            if start >= 0 and end > start:
                errors.append(abs(describe(y, FPS, start, end)['rom_deg'] - describe(ref, FPS, start, end)['rom_deg']))
    return np.nanmean(errors)


def main():
    d = pd.read_csv(RESULTS / 'frames.csv', dtype={'exercise': str})
    reps = pd.read_csv(RESULTS / 'repetitions.csv', dtype={'exercise': str})
    weights = json.load(open(RESULTS / 'weights.json'))
    w = d.exercise.map(weights)
    d['combined'] = (w * d.geometric + (1 - w) * d.network).fillna(d.geometric).fillna(d.network)
    rows = []
    for column in ('geometric', 'network', 'combined'):
        rows.append(dict(angle=column, frame_mae_deg=round((d[column] - d.mocap).abs().mean(), 2),
            rep_rom_mae_deg=round(rep_rom_error(d, reps, column), 2)))
    print(f'test participants: {d.subject.nunique()}, recordings: {d.groupby(["subject", "exercise"]).ngroups}, frames: {len(d)}, repetitions: {len(reps)}')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
