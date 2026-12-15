import os
import sys
import time
import cv2
import numpy as np
import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from densepose import add_densepose_config
from densepose.vis.extractor import DensePoseResultExtractor

HOME = os.environ.get('DENSEPOSE_HOME', '/densepose')
WIDTH, HEIGHT = 1280, 720
COLORS = {'torso': '#ff0000', 'head': '#ffffff', 'right_hand': '#0000ff', 'left_hand': '#00ff00', 'right_foot': '#800000',
    'left_foot': '#ffff00', 'right_thigh': '#808000', 'left_thigh': '#008080', 'right_shin': '#800080', 'left_shin': '#808080',
    'right_upper_arm': '#ff0080', 'left_upper_arm': '#ff8000', 'right_lower_arm': '#80ff80', 'left_lower_arm': '#ff80ff'}
DENSEPOSE = {1: 'torso', 2: 'torso', 3: 'right_hand', 4: 'left_hand', 5: 'left_foot', 6: 'right_foot', 7: 'right_thigh', 9: 'right_thigh',
    8: 'left_thigh', 10: 'left_thigh', 11: 'right_shin', 13: 'right_shin', 12: 'left_shin', 14: 'left_shin', 15: 'left_upper_arm',
    17: 'left_upper_arm', 16: 'right_upper_arm', 18: 'right_upper_arm', 19: 'left_lower_arm', 21: 'left_lower_arm',
    20: 'right_lower_arm', 22: 'right_lower_arm', 23: 'head', 24: 'head'}


def palette():
    table = np.zeros((25, 3), np.uint8)
    for label, name in DENSEPOSE.items():
        table[label] = tuple(bytes.fromhex(COLORS[name][1:]))[::-1]
    return table


def fit(frame):
    scale = min(WIDTH / frame.shape[1], HEIGHT / frame.shape[0])
    w, h = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
    out = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    x, y = (WIDTH - w) // 2, (HEIGHT - h) // 2
    out[y:y + h, x:x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return out


def predictor(weights):
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(f'{HOME}/configs/densepose_rcnn_R_50_FPN_s1x.yaml')
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    return DefaultPredictor(cfg)


def labels(model, frame):
    out = np.zeros(frame.shape[:2], np.uint8)
    instances = model(frame)['instances']
    if len(instances) == 0:
        return out
    best = int(torch.argmax(instances.scores))
    results, boxes = DensePoseResultExtractor()(instances[best:best + 1])
    x, y, w, h = [int(v) for v in boxes[0]]
    part = results[0].labels.cpu().numpy().astype(np.uint8)
    h, w = min(h, part.shape[0], out.shape[0] - y), min(w, part.shape[1], out.shape[1] - x)
    out[y:y + h, x:x + w] = part[:h, :w]
    return out


def main(video, out, step=1, weights=f'{HOME}/model_final_162be9.pkl'):
    model, table = predictor(weights), palette()
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'FFV1'), fps, (WIDTH, HEIGHT))
    k, last, t = 0, None, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit(frame)
        if last is None or k % step == 0:
            last = table[labels(model, frame)]
        writer.write(last)
        k += 1
        if k % 50 == 0:
            print(k, 'frames', round((time.time() - t) / k, 2), 's/frame', flush=True)
    cap.release()
    writer.release()
    print('finished', k, 'frames', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], step=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
