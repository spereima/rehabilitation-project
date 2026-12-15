import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'yolo11m-pose.pt'
WIDTH, HEIGHT = 1280, 720
MIN_CONF = 0.5
COLORS = {'torso': '#ff0000', 'head': '#ffffff', 'right_hand': '#0000ff', 'left_hand': '#00ff00', 'right_foot': '#800000',
    'left_foot': '#ffff00', 'right_thigh': '#808000', 'left_thigh': '#008080', 'right_shin': '#800080', 'left_shin': '#808080',
    'right_upper_arm': '#ff0080', 'left_upper_arm': '#ff8000', 'right_lower_arm': '#80ff80', 'left_lower_arm': '#ff80ff'}
COCO = {'nose': 0, 'left_ear': 3, 'right_ear': 4, 'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
    'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12, 'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16}
LIMBS = [('thigh', 'hip', 'knee', 0.30), ('shin', 'knee', 'ankle', 0.22), ('upper_arm', 'shoulder', 'elbow', 0.20), ('lower_arm', 'elbow', 'wrist', 0.16)]
ENDS = [('foot', 'knee', 'ankle', 0.14), ('hand', 'elbow', 'wrist', 0.10)]


def bgr(name):
    return tuple(bytes.fromhex(COLORS[name][1:]))[::-1]


def fit(frame):
    scale = min(WIDTH / frame.shape[1], HEIGHT / frame.shape[0])
    w, h = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
    out = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    x, y = (WIDTH - w) // 2, (HEIGHT - h) // 2
    out[y:y + h, x:x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return out


def person(result):
    if result.boxes is None or len(result.boxes) == 0:
        return None
    b = result.boxes.xyxy.cpu().numpy()
    i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * result.boxes.conf.cpu().numpy()))
    return result.keypoints.data.cpu().numpy()[i]


def point(kps, name):
    x, y, c = kps[COCO[name]]
    return np.array([x, y]) if c >= MIN_CONF else None


def middle(a, b):
    return None if a is None or b is None else (a + b) / 2


def body_size(kps):
    shoulders = middle(point(kps, 'left_shoulder'), point(kps, 'right_shoulder'))
    hips = middle(point(kps, 'left_hip'), point(kps, 'right_hip'))
    if shoulders is not None and hips is not None:
        return max(np.linalg.norm(shoulders - hips), 20.0)
    sizes = [np.linalg.norm(point(kps, f'{s}_hip') - point(kps, f'{s}_knee')) for s in ('left', 'right')
        if point(kps, f'{s}_hip') is not None and point(kps, f'{s}_knee') is not None]
    return max(sizes) if sizes else None


def segment(image, a, b, width, color):
    if a is not None and b is not None:
        cv2.line(image, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, max(int(width), 2), cv2.LINE_8)
        for p in (a, b):
            cv2.circle(image, tuple(np.round(p).astype(int)), max(int(width / 2), 1), color, -1)


def draw_side(image, kps, side, size):
    for name, start, end, width in LIMBS:
        segment(image, point(kps, f'{side}_{start}'), point(kps, f'{side}_{end}'), width * size, bgr(f'{side}_{name}'))
    for name, start, end, width in ENDS:
        a, b = point(kps, f'{side}_{start}'), point(kps, f'{side}_{end}')
        if a is not None and b is not None:
            tip = b + (b - a) / max(np.linalg.norm(b - a), 1) * width * size * 1.5
            segment(image, b + (tip - b) * 0.4, tip, width * size * 1.4, bgr(f'{side}_{name}'))


def masks(kps):
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    size = body_size(kps)
    if size is None:
        return image
    corners = [point(kps, n) for n in ('left_shoulder', 'right_shoulder', 'right_hip', 'left_hip')]
    if all(c is not None for c in corners):
        cv2.fillPoly(image, [np.round(np.array(corners)).astype(np.int32)], bgr('torso'))
    shoulders = middle(point(kps, 'left_shoulder'), point(kps, 'right_shoulder'))
    hips = middle(point(kps, 'left_hip'), point(kps, 'right_hip'))
    if shoulders is not None and hips is not None:
        segment(image, shoulders, hips, 0.45 * size, bgr('torso'))
    face = [p for p in (point(kps, 'nose'), point(kps, 'left_ear'), point(kps, 'right_ear')) if p is not None]
    if face:
        cv2.circle(image, tuple(np.round(np.mean(face, axis=0)).astype(int)), int(0.25 * size), bgr('head'), -1)
    sides = sorted(('left', 'right'), key=lambda s: kps[[COCO[f'{s}_{j}'] for j in ('hip', 'knee', 'ankle', 'shoulder', 'elbow', 'wrist')], 2].mean())
    for side in sides:
        draw_side(image, kps, side, size)
    return image


def main(video, out, weights=WEIGHTS, device=0 if torch.cuda.is_available() else 'cpu'):
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'FFV1'), fps, (WIDTH, HEIGHT))
    k, last, t = 0, np.zeros((HEIGHT, WIDTH, 3), np.uint8), time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kps = person(model.predict(fit(frame), verbose=False, conf=0.25, device=device)[0])
        if kps is not None:
            last = masks(kps)
        writer.write(last)
        k += 1
        if k % 50 == 0:
            print(k, 'frames', round((time.time() - t) / k, 2), 's/frame', flush=True)
    cap.release()
    writer.release()
    print('finished', k, 'frames', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
