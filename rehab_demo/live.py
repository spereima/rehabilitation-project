import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'geometric'))

from pipeline import process_video
from movement import motion_scores, local_choice, vote_rescue, annotate, with_weight, leg_sides, torso_status, frame_rate
from repetitions import video_signals, exercise_period, video_repetitions, amplitude
from results import make_summary
from correction import rom_reliability
from yolo_points import detect, add_yolo_angles
from config import TARGET, DEFAULT_WEIGHT, SUPINE_EXERCISES
import rep_metrics as R
import features as F
from compare_movement_descriptors import calculate_descriptors

MODELS = HERE / 'models'
CAMERAS = ['cam0', 'cam1', 'cam2', 'cam3', 'cam4']
POINTS = ['hip', 'knee', 'ankle', 'toe', 'shoulder', 'elbow', 'wrist', 'hand']
DESCRIPTORS = ['rom_deg', 'mean_velocity_deg_s', 'peak_velocity_deg_s', 'smoothness_proxy']
FPS = 30
SEG_STEP = 2
MAX_RGB_SECONDS = 30


class SegModel(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        net = tvm.resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)


def load_seg():
    models = []
    for path in sorted(MODELS.glob('seg_fold_*.pt')):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = SegModel()
        model.load_state_dict({k: v.float() for k, v in saved['state'].items()})
        models.append((model.eval(), saved['mean'], saved['std']))
    return models


def seg_input(frame):
    return np.asarray(Image.fromarray(frame[..., ::-1].copy()).resize((224, 224), resample=Image.Resampling.NEAREST))


def seg_angles(video, models):
    cap = cv2.VideoCapture(str(video))
    images, k = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k % SEG_STEP == 0:
            images.append(seg_input(frame))
        k += 1
    cap.release()
    if not images:
        return pd.Series(dtype=float)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
    out = []
    with torch.inference_mode():
        for model, mean, std in models:
            out.append(np.concatenate([model(x[i:i + 64]).numpy() for i in range(0, len(x), 64)]) * std + mean)
    sampled = pd.Series(np.mean(out, axis=0), index=np.arange(0, k, SEG_STEP)[:len(images)])
    return sampled.reindex(np.arange(k)).interpolate(limit_area='inside')


def yolo_keypoints(video, exercise, folder):
    from ultralytics import YOLO
    name = 'yolo11m-pose-supine.pt' if exercise in SUPINE_EXERCISES else 'yolo11m-pose.pt'
    out = folder / f'{Path(video).stem}_kps.npz'
    detect(YOLO(str(MODELS / name)), video, out)
    return np.load(out)['kps']


def geometry(video):
    return process_video(video)


def summaries(items):
    weighted = [{**item, 'scores': with_weight(item['scores'], DEFAULT_WEIGHT)} for item in items]
    weighted = [{**item, 'local': local_choice(item['scores'])} for item in weighted]
    common = vote_rescue(weighted) if len(weighted) >= 3 else set()
    common = leg_sides(weighted, common)
    annotated = [(item, *annotate(item['df'].copy(), item, common)) for item in weighted]
    signals = [video_signals(df, chosen) for _, df, chosen in annotated]
    period = exercise_period(signals)
    trunk = pd.DataFrame({item['camera']: df.drop_duplicates('frame').set_index('frame').torso_shift for item, df, _ in annotated})
    trunk['fused'] = trunk.median(axis=1)
    trunk['status'] = torso_status(trunk.fused, frame_rate(annotated[0][1]))
    rows = []
    for (item, df, chosen), (fps, signal) in zip(annotated, signals):
        summary, _ = make_summary(df, chosen, 'live', '', item['camera'], item, common, 0)
        summary.update(video_repetitions(fps, signal, period))
        rows.append(summary)
    return pd.DataFrame(rows), {item['camera']: df for item, df, _ in annotated}, trunk, period, signals


def top_two(model, x):
    p = model.predict_proba(x)[0]
    order = np.argsort(p)
    classes = model.classes_
    return str(classes[order[-1]]), round(float(p[order[-1]]), 3), str(classes[order[-2]]), round(float(p[order[-2]]), 3)


def recognize_single(g, cam, table, period, count):
    saved = joblib.load(MODELS / 'recognizer_single.joblib')
    row = F.summary_features(F.camera_features(g, cam, period), table, period, count)
    df = pd.DataFrame([{k.replace(cam + '_', '', 1): v for k, v in row.items()}])
    names = [c[5:] for c in df.columns if c.startswith('left_') and 'right_' + c[5:] in df.columns]
    df = pd.concat([df, pd.DataFrame({f'diff_{n}': df[f'left_{n}'] - df[f'right_{n}'] for n in names})], axis=1)
    return top_two(saved['model'], df.reindex(columns=saved['features']).astype(float).fillna(-1))


def recognize(raw, table, period, count):
    period = period or np.nan
    if len(raw) == 1:
        cam, g = next(iter(raw.items()))
        return recognize_single(g, cam, table, period, count)
    saved = joblib.load(MODELS / 'recognizer.joblib')
    row = {}
    for cam, g in raw.items():
        row.update(F.camera_features(g, cam, period))
    row = F.summary_features(row, table, period, count)
    names = [c for c in saved['columns'] if c.startswith('cam0_') and '_diff_' not in c]
    df = pd.DataFrame([row])
    for cam in CAMERAS:
        for n in names:
            column = cam + n[4:]
            if column not in df:
                df[column] = np.nan
    df = F.side_differences(df)
    return top_two(saved['model'], df.reindex(columns=saved['features']).astype(float).fillna(-1))


def single_camera_count(signals, ensemble):
    fps, geo = signals[0]
    fps = fps if np.isfinite(fps) else FPS
    y = ensemble.interpolate(limit_direction='both').to_numpy(float)
    seg = {'side': 'seg', 'limb': 'seg', 'y': y, 'time_s': np.arange(len(y)) / fps, 'quality': amplitude(y)}
    period = exercise_period([(fps, geo), (fps, [seg])])
    return period, float(video_repetitions(fps, geo + [seg], period)['repetitions'])


def active_joint(table):
    names = {'leg': 'knee', 'arm': 'elbow'}
    keys = [(side, limb) for side in ('left', 'right') for limb in names]
    scores = {key: table[f'{key[0]}_{key[1]}_score'].max() for key in keys}
    active = [key for key in keys if table[f'{key[0]}_{key[1]}_active'].any()] or keys
    side, limb = max(active, key=lambda key: np.nan_to_num(scores[key], nan=-np.inf))
    return side, names[limb]


def target_angles(frames_by_camera, side, joint):
    out = {}
    for cam, df in frames_by_camera.items():
        d = df[df.side == side].drop_duplicates('frame').set_index('frame')
        out[cam + '_corrected'] = d[f'{joint}_angle_hybrid_smooth']
        if f'{joint}_angle_yolo_hybrid_smooth' in d:
            out['y' + cam + '_corrected'] = d[f'{joint}_angle_yolo_hybrid_smooth']
    out = pd.DataFrame(out)
    out['fused'] = out.mean(axis=1)
    return out


def joint_weight(joint):
    weights = json.loads((MODELS / 'combined_weights.json').read_text())
    return float(np.mean([w for e, w in weights.items() if TARGET[e][1] == joint]))


def values(series, frames, digits=1):
    y = pd.Series(series).reindex(frames).to_numpy(float)
    return [round(float(v), digits) if np.isfinite(v) else None for v in y]


def pixels(series, frames):
    y = pd.Series(series).reindex(frames).to_numpy(float) / 2
    return [int(round(v)) if np.isfinite(v) else None for v in y]


def joints(g, frames):
    out = {}
    for side in ('left', 'right'):
        d = g[g.side == side].drop_duplicates('frame').set_index('frame')
        for p in POINTS:
            out[f'{side}_{p}'] = [pixels(d[f'{p}_x'], frames), pixels(d[f'{p}_y'], frames)]
    d = g.drop_duplicates('frame').set_index('frame')
    for p in ('torso_top', 'torso_bottom'):
        out[p] = [pixels(d[f'{p}_x'], frames), pixels(d[f'{p}_y'], frames)]
    out['head'] = [pixels(d.head_cx, frames), pixels(d.head_cy, frames)]
    return out


def mosaic(videos, out):
    inputs, names = [], []
    for k, cam in enumerate(CAMERAS):
        if cam in videos:
            inputs += ['-i', str(videos[cam])]
        else:
            inputs += ['-f', 'lavfi', '-i', 'color=c=black:s=1280x720:r=30']
        names.append(f'[{k}]scale=640:360,setsar=1[v{k}]')
    inputs += ['-f', 'lavfi', '-i', 'color=c=black:s=640x360:r=30']
    grid = ''.join(f'[v{k}]' for k in range(5)) + '[5]xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0:shortest=1[v]'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', *inputs, '-filter_complex', ';'.join(names) + ';' + grid, '-map', '[v]',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(out)], check=True)


def frame_count(video):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def repetitions(fused, frames, period, count, sils):
    rows = R.recording_metrics(frames, fused.reindex(frames).to_numpy(float), FPS, period, count)
    for row in rows:
        window = np.arange(row['start_frame'], row['end_frame'] + 1)
        d = calculate_descriptors(window, sils.reindex(window).to_numpy(float)) if sils is not None else None
        for key in DESCRIPTORS:
            row[f'sils_{key}'] = round(float(d[key]), 2) if d and np.isfinite(d[key]) else None
        for key, value in list(row.items()):
            if isinstance(value, (float, np.floating)):
                row[key] = round(float(value), 3) if np.isfinite(value) else None
    return rows


def densepose(video, out, report, fast=False):
    total = frame_count(video)
    if total > MAX_RGB_SECONDS * FPS:
        raise ValueError(f'RGB-відео має бути не довшим за {MAX_RGB_SECONDS} с')
    python = sys.executable if fast else os.environ.get('DENSEPOSE_PYTHON', 'python')
    command = [python, str(HERE / 'rgb' / ('yolo_to_uco.py' if fast else 'densepose_to_uco.py')), str(video), str(out)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        words = line.split()
        if len(words) > 1 and words[0].isdigit() and words[1] == 'frames':
            report(int(words[0]) / max(total, 1), f'Знайдено частини тіла на {words[0]} з {total} кадрів')
    if process.wait() != 0:
        raise ValueError('YOLO не зміг обробити відео' if fast else 'DensePose не зміг обробити відео')


def analyze_rgb(folder, video, choice, report, fast=False):
    masks = Path(folder) / 'cam0_segmentation.avi'
    report(0.01, 'Запускаю YOLO…' if fast else 'Запускаю DensePose…')
    densepose(video, masks, lambda p, m: report(0.6 * p, m), fast)
    analyze(folder, {'cam0': masks}, choice, lambda p, m: report(0.6 + 0.4 * p, m))


def analyze(folder, videos, choice, report):
    folder = Path(folder)
    cams = [cam for cam in CAMERAS if cam in videos]
    report(0.02, 'Шукаю сегменти тіла й суглоби на кожному кадрі…')
    raw = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k, (cam, df) in enumerate(zip(cams, pool.map(geometry, [videos[c] for c in cams]))):
            raw[cam] = df
            report(0.05 + 0.55 * (k + 1) / len(cams), f'Геометрія готова для {k + 1} з {len(cams)} камер')
    raw = {cam: df for cam, df in raw.items() if not df.empty}
    if not raw:
        raise ValueError('На відео не знайдено кольорів сегментації датасету.')
    items = [{'camera': cam, 'file': videos[cam], 'df': df, 'scores': motion_scores(df)} for cam, df in raw.items()]
    report(0.62, 'Визначаю активну кінцівку, період і тулуб…')
    table, frames_by_camera, trunk, period, signals = summaries(items)
    count = float(np.round(table.repetitions.median())) if table.repetitions.notna().any() else np.nan
    report(0.64, 'Нейромережа оцінює кут за сегментацією…')
    models = load_seg()
    sils = {}
    for k, cam in enumerate(cams):
        sils[cam] = seg_angles(videos[cam], models)
        report(0.64 + 0.1 * (k + 1) / len(cams), f'Нейромережа готова для {k + 1} з {len(cams)} камер')
    ensemble = pd.concat(sils.values(), axis=1).mean(axis=1) if sils else None
    side, joint = choice.split('_') if choice else active_joint(table)
    if len(raw) == 1 and ensemble is not None:
        period, count = single_camera_count(signals, ensemble)
    exercise, confidence, second, second_confidence = recognize(raw, table, period, count)
    for k, cam in enumerate(cams):
        if cam in frames_by_camera:
            frames_by_camera[cam] = add_yolo_angles(frames_by_camera[cam], yolo_keypoints(videos[cam], None, folder))
        report(0.76 + 0.14 * (k + 1) / len(cams), f'YOLO знайшла суглоби для {k + 1} з {len(cams)} камер')
    fused = target_angles(frames_by_camera, side, joint)
    spread, reliability = rom_reliability(fused)
    w = joint_weight(joint)
    geometric = fused.fused.reindex(np.arange(len(ensemble))) if ensemble is not None else fused.fused
    combined = (w * geometric + (1 - w) * ensemble).fillna(geometric).fillna(ensemble) if ensemble is not None else None
    report(0.92, 'Склеюю відео камер…')
    mosaic(videos, folder / 'mosaic.mp4')
    n = frame_count(folder / 'mosaic.mp4')
    frames = np.arange(n)
    data = dict(subject='live', exercise=None, split='live', side=side, joint=joint, chosen_by_hand=bool(choice), fps=FPS, frames=n,
        recognized=exercise, recognized_confidence=confidence, second=second, second_confidence=second_confidence, rom_reliability=reliability, camera_rom_spread=spread if np.isfinite(spread) else None,
        fused=values(fused.fused, frames), mocap=None, sils=values(ensemble, frames) if ensemble is not None else None,
        combined=values(combined, frames) if combined is not None else None,
        sils_cameras={cam: values(s, frames) for cam, s in sils.items()},
        trunk=[s == 'STABLE' for s in trunk.status.reindex(frames).fillna('').to_list()],
        joints={cam: joints(g, frames) for cam, g in raw.items()},
        repetitions=repetitions(fused.fused, frames, period, count, ensemble), annotated=[])
    (folder / 'result.json').write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
    report(1.0, 'Готово')
