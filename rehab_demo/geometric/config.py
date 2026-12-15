import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.getenv('REHAB_DATA_DIR', ROOT / 'data_check' / 'semantic_segmentation' / 'semantic_segmentation'))
OUTPUT = Path(os.getenv('REHAB_OUTPUT_DIR', ROOT / 'src' / 'geometric_algorithm' / 'results_all'))
SUBJECTS = list(range(27))
EXERCISES = [f'{i:02d}' for i in range(1, 17)]
CAMERAS = [f'cam{i}' for i in range(5)]
WORKERS = 2
SAVE_IMAGES = False
SAVE_EVERY = 90

SKIP_S = 3.5
REPETITION_START_S = 0.0
REP_SIGNAL = {'leg': 'knee_angle_smooth', 'arm': 'elbow_angle_smooth'}
REP_MAX_GAP_S = 1.0
REP_PRE_SMOOTH_S = 0.3
REP_PERIOD_RANGE_S = (0.6, 25.0)
REP_FIRST_PEAK_RATIO = 0.5
REP_MIN_AMPLITUDE = 8.0
REP_SMOOTH_FRAC = 0.2
REP_PROMINENCE = 0.2
REP_DISTANCE_FRAC = 0.7
METRIC_SMOOTH_S = 0.7
SPARC_CUTOFF_HZ = 10.0
SPARC_AMPLITUDE = 0.05
REP_MIN_COVERAGE = 0.8
WINDOW_S = 5.0
BASELINE_S = (3.5, 4.5)

TORSO_SHIFT_LIMIT = 0.05
TORSO_MIN_CHANGE_S = 1.0
TORSO_SMOOTH_FRAMES = 9
COLOR_TOLERANCE = 9
MIN_AREA = 30
MIN_COVERAGE = 0.20
MIN_MOTION = 0.06
MAX_GAP_FRAMES = 2
MAX_JUMP_REL_SCALE = 0.20
ANGLE_JUMP_DEG = 30
REQUIRE_CONSENSUS_EVIDENCE = False
LEG_SIDE_RATIO = 0.7

DEFAULT_WEIGHT = 0.7
WEIGHTS = [round(i / 10, 1) for i in range(5, 11)]

COLORS = {'torso': '#ff0000', 'head': '#ffffff', 'right_hand': '#0000ff', 'left_hand': '#00ff00', 'right_foot': '#800000',
    'left_foot': '#ffff00', 'right_thigh': '#808000', 'left_thigh': '#008080','right_shin': '#800080', 'left_shin': '#808080',
    'right_upper_arm': '#ff0080', 'left_upper_arm': '#ff8000', 'right_lower_arm': '#80ff80', 'left_lower_arm': '#ff80ff'}

CHAINS = {'leg': ('hip', 'knee', 'ankle', 'toe'), 'arm': ('shoulder', 'elbow', 'wrist', 'hand')}
TRIPLES = {'hip_angle_2d': ('torso_top', 'hip', 'knee'), 'knee_angle': ('hip', 'knee', 'ankle'), 'ankle_angle': ('knee', 'ankle', 'toe'),
    'shoulder_angle_2d': ('torso_bottom', 'shoulder', 'elbow'), 'elbow_angle': ('shoulder', 'elbow', 'wrist'), 'wrist_angle': ('elbow', 'wrist', 'hand')}
ANGLES = {'leg': tuple(list(TRIPLES)[:3]), 'arm': tuple(list(TRIPLES)[3:])}

POINTS = tuple(dict.fromkeys(joint for chain in CHAINS.values() for joint in chain)) + ('torso_top', 'torso_bottom')

SEGMENT_OF = {'hip': 'thigh', 'knee': 'thigh+shin', 'ankle': 'shin+foot', 'toe': 'foot', 'shoulder': 'upper_arm', 'elbow': 'upper_arm+lower_arm',
    'wrist': 'lower_arm+hand', 'hand': 'hand', 'torso_top': 'torso', 'torso_bottom': 'torso'}

TRAIN_SUBJECTS = [16, 12, 9, 26, 19, 6, 5, 10, 15, 22, 11, 18, 1, 14, 24, 13, 2, 17, 25, 4, 21]
TEST_SUBJECTS = [7, 8, 23, 0, 3, 20]

TARGET = {'01': ('left', 'knee'), '02': ('left', 'knee'), '03': ('left', 'knee'), '04': ('left', 'knee'),
    '05': ('right', 'knee'), '06': ('right', 'knee'), '07': ('right', 'knee'), '08': ('right', 'knee'),
    '09': ('left', 'elbow'), '10': ('left', 'elbow'), '11': ('left', 'elbow'), '12': ('left', 'elbow'),
    '13': ('right', 'elbow'), '14': ('right', 'elbow'), '15': ('right', 'elbow'), '16': ('right', 'elbow')}

HYBRID_RULE = {'knee': ('points', 'avg'), 'elbow': ('avg', 'avg')}
HYBRID_MIN_ELONGATION = 7.0
PROXIMAL_OFFSET = {'hip': ('knee', 0.165, 0.151), 'shoulder': ('elbow', -0.168, -0.156)}

CORRECTION_FILE = Path(__file__).resolve().parent / 'correction_params.json'
GT_JSON = Path(os.getenv('REHAB_GT_JSON', ROOT / 'dataset_check' / 'dataset_3d_with_angles.json'))
FUSION_POWER = 2.0
FUSION_MIN_COVERAGE = 0.5
ROM_RELIABILITY = (0.25, 0.5)
YOLO_DIR = Path(os.getenv('REHAB_YOLO_DIR', OUTPUT / 'yolo'))
YOLO_WEIGHTS = Path(os.getenv('REHAB_YOLO_WEIGHTS', Path(__file__).resolve().parent / 'yolo11m-pose.pt'))
YOLO_SUPINE_WEIGHTS = Path(os.getenv('REHAB_YOLO_SUPINE_WEIGHTS', ROOT / 'models' / 'yolo' / 'yolo11m-pose-supine.pt'))
SUPINE_EXERCISES = ('03', '04', '07', '08')
YOLO_CONF = 0.3

EXPECTED = {'01': ('leg', {'left'}), '02': ('leg', {'left', 'right'}), '03': ('leg', {'left'}), '04': ('leg', {'left'}), '05': ('leg', {'right'}),
    '06': ('leg', {'left', 'right'}), '07': ('leg', {'right'}), '08': ('leg', {'right'}), '09': ('arm', {'left', 'right'}), '10': ('arm', {'left', 'right'}),
    '11': ('arm', {'left', 'right'}), '12': ('arm', {'left'}), '13': ('arm', {'left', 'right'}), '14': ('arm', {'left', 'right'}), '15': ('arm', {'left', 'right'}),
    '16': ('arm', {'right'})
}
