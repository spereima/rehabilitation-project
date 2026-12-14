import sys
import time
import warnings
import queue
import threading
import cv2
import numpy as np
import pandas as pd
from config import BASE, YOLO_DIR, YOLO_WEIGHTS, YOLO_SUPINE_WEIGHTS, SUPINE_EXERCISES, YOLO_CONF, SUBJECTS, EXERCISES, CAMERAS
from geometry import HYBRID, unit, segment_direction
from tracking import coords

COCO = {('left', 'shoulder'): 5, ('right', 'shoulder'): 6, ('left', 'elbow'): 7, ('right', 'elbow'): 8, ('left', 'wrist'): 9, ('right', 'wrist'): 10,
    ('left', 'hip'): 11, ('right', 'hip'): 12, ('left', 'knee'): 13, ('right', 'knee'): 14, ('left', 'ankle'): 15, ('right', 'ankle'): 16}
FLIP = {'left': 'right', 'right': 'left'}
BATCH, WIDTH, HEIGHT, PAD = 64, 640, 360, 12


def keypoint_file(subject, exercise, cam):
    return YOLO_DIR / f'{subject}_{exercise}_{cam}.npz'


def load_keypoints(subject, exercise, cam):
    file = keypoint_file(subject, exercise, cam)
    return np.load(file)['kps'] if file.exists() else None


def read_batches(video, q):
    try:
        cap = cv2.VideoCapture(str(video))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        q.put((cap.get(3) / WIDTH, cap.get(4) / HEIGHT))
        buf, count = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            buf.append(cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)[..., ::-1])
            if len(buf) == BATCH:
                q.put(np.pad(np.stack(buf), ((0, 0), (PAD, PAD), (0, 0), (0, 0))))
                buf = []
        if buf:
            q.put(np.pad(np.stack(buf), ((0, 0), (PAD, PAD), (0, 0), (0, 0))))
        cap.release()
        if count < expected:
            raise RuntimeError(f'read {count} of {expected} frames')
        q.put(None)
    except BaseException as exc:
        q.put(exc)


def detect(model, video, out):
    import torch
    q = queue.Queue(maxsize=3)
    threading.Thread(target=read_batches, args=(video, q), daemon=True).start()
    boxes, kps, people = [], [], []
    first = q.get()
    if isinstance(first, BaseException):
        raise first
    sx, sy = first
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    while True:
        batch = q.get()
        if batch is None:
            break
        if isinstance(batch, BaseException):
            raise batch
        x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255)
        for r in model.predict(x, device=device, half=device == 'cuda', verbose=False, conf=0.25):
            if r.boxes is None or len(r.boxes) == 0:
                boxes.append(np.full(5, np.nan))
                kps.append(np.full((17, 3), np.nan))
                people.append(0)
                continue
            b = r.boxes.xyxy.cpu().numpy()
            c = r.boxes.conf.cpu().numpy()
            i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * c))
            k = r.keypoints.data.cpu().numpy()[i].copy()
            bb = b[i].copy()
            bb[[1, 3]] -= PAD
            k[:, 1] -= PAD
            bb[[0, 2]] *= sx
            bb[[1, 3]] *= sy
            k[:, 0] *= sx
            k[:, 1] *= sy
            boxes.append(np.r_[bb, c[i]])
            kps.append(k)
            people.append(len(c))
    np.savez_compressed(out, boxes=np.array(boxes, np.float32), kps=np.array(kps, np.float32), n_people=np.array(people, np.int16))


def smooth(values):
    s = pd.Series(values).rolling(5, center=True, min_periods=1).median().to_numpy()
    s[~np.isfinite(values)] = np.nan
    return s


def chain(kps, side, names):
    pts = np.stack([kps[:, COCO[side, n], :2] for n in names], 1)
    conf = np.min(np.stack([kps[:, COCO[side, n], 2] for n in names], 1), 1)
    pts[conf < YOLO_CONF] = np.nan
    return pts


def matched_chain(d, kps, side, names):
    mask = np.stack([coords(d, j) for j in names], 1)
    own, other = chain(kps, side, names), chain(kps, FLIP[side], names)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        dist_own = np.nanmean(np.linalg.norm(own - mask, axis=2), 1)
        dist_other = np.nanmean(np.linalg.norm(other - mask, axis=2), 1)
    pick = np.nan_to_num(dist_other, nan=np.inf) < np.nan_to_num(dist_own, nan=np.inf)
    return np.where(pick[:, None, None], other, own)


def yolo_hybrid(d, joint, pts):
    _, _, _, seg_a, seg_b = HYBRID[joint]
    ca = d[[seg_a + '_cx', seg_a + '_cy']].to_numpy(float)
    cb = d[[seg_b + '_cx', seg_b + '_cy']].to_numpy(float)
    da = d[[seg_a + '_axis_x', seg_a + '_axis_y']].to_numpy(float)
    db = d[[seg_b + '_axis_x', seg_b + '_axis_y']].to_numpy(float)
    da = da * np.sign(np.sum((ca - cb) * da, 1, keepdims=True))
    db = db * np.sign(np.sum((cb - ca) * db, 1, keepdims=True))
    pa, pb = unit(pts[:, 0] - pts[:, 1]), unit(pts[:, 2] - pts[:, 1])
    da = np.where(np.sum(da * pa, 1, keepdims=True) < 0, -da, da)
    db = np.where(np.sum(db * pb, 1, keepdims=True) < 0, -db, db)
    rule = {'knee': ('points', 'avg'), 'elbow': ('avg', 'avg')}[joint]
    u = segment_direction(pa, da, d[seg_a + '_elongation'].to_numpy(float), rule[0])
    v = segment_direction(pb, db, d[seg_b + '_elongation'].to_numpy(float), rule[1])
    return np.degrees(np.arccos(np.clip(np.sum(u * v, 1), -1, 1)))


def add_yolo_angles(df, kps):
    if kps is None or HYBRID['knee'][3] + '_axis_x' not in df:
        return df
    n = len(kps)
    for joint in HYBRID:
        column = joint + '_angle_yolo_hybrid_smooth'
        df[column] = np.nan
        for side in ('left', 'right'):
            rows = df.side == side
            d = df[rows].drop_duplicates('frame').set_index('frame').reindex(np.arange(n))
            values = pd.Series(smooth(yolo_hybrid(d, joint, matched_chain(d, kps, side, HYBRID[joint][:3]))), index=d.index)
            df.loc[rows, column] = df.loc[rows, 'frame'].map(values).to_numpy()
    return df


def worker(jobs, lock, done):
    from ultralytics import YOLO
    general = YOLO(str(YOLO_WEIGHTS))
    supine = YOLO(str(YOLO_SUPINE_WEIGHTS)) if YOLO_SUPINE_WEIGHTS.exists() else general
    while True:
        with lock:
            if not jobs:
                return
            subject, exercise, cam = jobs.pop(0)
        out = keypoint_file(subject, exercise, cam)
        tmp = out.with_name(f'{out.stem}.tmp{threading.get_ident()}.npz')
        for _ in range(5):
            try:
                detect(supine if exercise in SUPINE_EXERCISES else general, BASE / str(subject) / exercise / f'{cam}.mp4', tmp)
                tmp.replace(out)
                break
            except Exception as exc:
                print(f'retry {out.stem}: {exc!r}', flush=True)
                time.sleep(20)
        with lock:
            done.append(out.stem)
            if len(done) % 50 == 0:
                print(f'{len(done)} videos', flush=True)


def main(threads=3):
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(s, ex, cam) for s in SUBJECTS for ex in EXERCISES for cam in CAMERAS
            if (BASE / str(s) / ex / f'{cam}.mp4').exists() and not keypoint_file(s, ex, cam).exists()]
    print('videos to process:', len(jobs), '->', YOLO_DIR, flush=True)
    if not YOLO_SUPINE_WEIGHTS.exists():
        print('no fine-tuned weights', YOLO_SUPINE_WEIGHTS, '-> exercises', ', '.join(SUPINE_EXERCISES), 'use', YOLO_WEIGHTS.name, flush=True)
    lock, done = threading.Lock(), []
    workers = [threading.Thread(target=worker, args=(jobs, lock, done)) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    print('finished', len(done), 'videos', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
