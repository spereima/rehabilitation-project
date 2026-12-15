const TARGET = {
  '01': ['left', 'knee'], '02': ['left', 'knee'], '03': ['left', 'knee'], '04': ['left', 'knee'],
  '05': ['right', 'knee'], '06': ['right', 'knee'], '07': ['right', 'knee'], '08': ['right', 'knee'],
  '09': ['left', 'elbow'], '10': ['left', 'elbow'], '11': ['left', 'elbow'], '12': ['left', 'elbow'],
  '13': ['right', 'elbow'], '14': ['right', 'elbow'], '15': ['right', 'elbow'], '16': ['right', 'elbow'],
};
const POSITION = {
  '01': 'seated', '02': 'seated', '03': 'supine', '04': 'supine', '05': 'seated', '06': 'seated', '07': 'supine', '08': 'supine',
  '09': 'seated', '10': 'standing', '11': 'standing', '12': 'standing', '13': 'seated', '14': 'standing', '15': 'standing', '16': 'standing',
};
const CAMERAS = ['cam0', 'cam1', 'cam2', 'cam3', 'cam4'];
const NETWORKS = ['silhouettes', 'cropped', 'tvl1', 'gmflow'];
const CHAIN = { knee: ['hip', 'knee', 'ankle'], elbow: ['shoulder', 'elbow', 'wrist'] };
const RAISE = { elbow: ['shoulder', 'elbow', 0.8116, 9.8122], knee: ['hip', 'knee', 0.8874, 7.7173] };
const RAISE_EXERCISES = ['03', '04', '07', '08', '09', '13'];
const RAISE_MIN = 35;
const BONES = [['shoulder', 'elbow'], ['elbow', 'wrist'], ['wrist', 'hand'], ['hip', 'knee'], ['knee', 'ankle'], ['ankle', 'toe']];
const COLORS = {
  fused: '#0e7c66', sils: '#6b4fd8', combined: '#2d6cdf', silhouettes: '#d9822b', cropped: '#8c5a2b', tvl1: '#7a8f1f', gmflow: '#c94fa8', raise: '#c0392b', mocap: '#8a9391', band: 'rgba(110,135,160,0.16)', band2: 'rgba(110,135,160,0.08)',
  edge: '#7d8fa3', ann: '#1c2b2a', live: '#3dd6b0', grid: '#e8ecea', muted: '#5e6b69', cameras: ['#bba9f6', '#a993f1', '#977ded', '#8569e6', '#735ade'],
};
const FONT = "'Century Gothic', CenturyGothic, AppleGothic, Questrial, sans-serif";
const SURE = 0.6;
const MAX_ZOOM = 2.2;
const BODY = 120;
const SEGMENTS = [['torso_top', 'torso_bottom'], ...['left', 'right'].flatMap((side) => [['shoulder', 'elbow'], ['elbow', 'wrist'], ['hip', 'knee'], ['knee', 'ankle']].map(([a, b]) => [`${side}_${a}`, `${side}_${b}`]))];

const T = {
  title: 'Exercise Analysis',
  lead: 'Track joint angles, repetitions and posture in rehabilitation exercises, straight from video.',
  mode_dataset: 'Dataset recordings', mode_live: 'Analyse a video',
  mode_results: 'Results',
  exercise: 'Exercise', subject: 'Participant', speed: 'Speed', skeleton: 'Skeleton',
  play: '▶  Play video', pause: '❚❚  Pause',
  test_suffix: ' (test)',
  joint: 'Joint', auto: 'Find automatically', upload: 'Upload video',
  measured: (j, hand) => `Angle measured on: ${j.toLowerCase()}${hand ? ', chosen by hand' : ''}.`,
  tips: 'One person, whole body in frame, side view, up to 30 seconds.',
  rgb_note: 'An ordinary camera video is first turned into body-part masks, so its angles are approximate.',
  rgb_mode: 'Ordinary video', rgb_fast: 'Fast: YOLO, a few minutes', rgb_precise: 'Precise: DensePose, about 30 minutes',
  uploading_rgb: 'Ordinary video, fast mode…', uploading_rgb_precise: 'Ordinary video, about 30 minutes for 20 seconds…',
  recognized_h: 'Recognised exercise', reps_h: 'Repetition', trunk_h: 'Trunk',
  dial_fused: 'Geometric', dial_sils: 'Network', dial_mocap: 'Mocap',
  chart_h: 'Angle over time', series_h: 'What to show on the chart', table_h: 'Repetitions',
  legend_fused: 'Geometric algorithm angle', legend_sils: 'Segmentation network angle', legend_combined: 'Combined angle (geometry + network)',
  legend_silhouettes: 'Silhouette network angle', legend_cropped: 'Cropped silhouette network angle', legend_tvl1: 'TV-L1 optical flow network angle', legend_gmflow: 'GMFlow optical flow network angle',
  legend_raise_elbow: 'Arm raise at the shoulder', legend_raise_knee: 'Thigh angle at the hip', legend_mocap_raise: 'Motion capture raise angle (reference)',
  dial_raise_elbow: 'Arm raise', dial_raise_knee: 'Thigh',
  no_network: 'Not added for this recording yet.',
  legend_cameras: 'Network angle for each camera', legend_mocap: 'Motion capture angle (reference)', legend_band: 'Repetitions found automatically', legend_ann: 'Repetitions marked by a physiotherapist',
  no_mocap: 'This recording has no motion capture.', no_ann: 'This recording has no physiotherapist marks.',
  heads: ['#', 'Time, s', 'Amplitude', 'Mocap amplitude', 'Peak velocity', 'SPARC smoothness', 'Network amplitude', 'Network peak velocity', 'Physiotherapist score'],
  cite: 'Data: UCOPhyRehab++, Aguilar-Ortega et al., Scientific Data, doi:10.1038/s41597-026-07362-5, licence CC BY 4.0 (Zenodo 10.5281/zenodo.17935737).',
  sec: 's', per_sec: '°/s', of: (n) => `of ${n}`, between: 'between repetitions',
  rep_detail: (rom, dur) => `amplitude ${rom}°, duration ${dur} s`,
  stable: 'Stable', moving: 'Moving', stable_pct: (p) => `stable ${p}% of the time`,
  knee_all: 'knee, all cameras', elbow_all: 'elbow, all cameras', knee: 'knee', elbow: 'elbow',
  none: 'not recognised',
  limb: { left_knee: 'left knee', right_knee: 'right knee', left_elbow: 'left elbow', right_elbow: 'right elbow' },
  position: { seated: 'seated', standing: 'standing', supine: 'lying' },
  exercise_name: (e, limb, pos) => `Exercise ${e}: ${limb}, ${pos}`,
  sure: (c) => `Confidence ${c}%.`,
  unsure: (a, b, ca, cb) => `Not sure: exercise ${a} (${ca}%) or ${b} (${cb}%).`,
  exercise_short: (e) => `Exercise ${e}`,
  uploading: 'Uploading video…', failed: (m) => `Analysis failed: ${m}`,
  working: (p) => `Analysing… ${p}%`,
  res_train: 'Training participants (21), each checked by a model that never saw them',
  res_test: 'Test participants (6), checked once at the end',
  res_test_missing: 'The test set has not been run yet: it runs once, after all improvements on training participants are finished.',
  res_recog_h: 'Exercise recognition', res_angle_h: 'Angle accuracy', res_bound_h: 'Repetition boundaries and network descriptors', res_rep_h: 'Repetition metrics (geometry vs motion capture)',
  res_accuracy: 'correct', res_confident: 'recordings with confidence ≥60%', res_confident_acc: 'correct among confident', res_seeds: 'mean of 5 runs',
  res_matrix: 'Rows are the true exercise, columns the recognised one.',
  angle_names: { geometric: 'Geometric algorithm', sils: 'Segmentation network', combined: 'Combined' },
  angle_cols: ['Angle', 'Frame error, °', 'Median recording error, °', 'Repetition amplitude error, °'],
  bound_names: { mocap: 'Mocap rule (current)', manual: 'Manual marks', geometric: 'Geometric algorithm' },
  bound_cols: ['Boundaries', 'Repetitions found, %', 'Median IoU', 'Start error, s', 'End error, s', 'Exact count, %', 'Network amplitude error, °'],
  rep_names: { rom_deg: 'Amplitude, °', peak_velocity_deg_s: 'Peak velocity, °/s', mean_velocity_deg_s: 'Mean velocity, °/s', sparc: 'SPARC smoothness', rom_cv_pct: 'Amplitude variation, %' },
  rep_cols: ['Metric', 'Recordings', 'Reference median', 'Mean error', 'Bias', 'Spearman'],
};

const $ = (id) => document.getElementById(id);
const video = $('video');
const overlay = $('overlay');
const chart = $('chart');
let data = null;
let item = null;
let lastFrame = -1;
let index = [];
let results = null;
let mode = 'dataset';
let crops = {};

function exerciseDetail(e) {
  const [side, joint] = TARGET[e];
  return `${T.limb[`${side}_${joint}`]}, ${T.position[POSITION[e]]}`;
}

function jointName(j) {
  return T.limb[j][0].toUpperCase() + T.limb[j].slice(1);
}

function exerciseName(e) {
  if (!e) return T.none;
  const [side, joint] = TARGET[e];
  return T.exercise_name(e, T.limb[`${side}_${joint}`], T.position[POSITION[e]]);
}

function fmt(v, digits = 1) {
  return v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(digits);
}

function pct(v) {
  return Math.round(100 * v);
}

function currentFrame() {
  if (!data) return 0;
  return Math.max(0, Math.min(data.frames - 1, Math.floor(video.currentTime * data.fps + 0.001)));
}

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * ratio);
  const h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return ratio;
}

function point(cam, name, f) {
  const p = cam[name];
  if (!p || p[0][f] === null || p[1][f] === null) return null;
  return [p[0][f], p[1][f]];
}

function quantile(values, q) {
  const sorted = [...values].sort((x, y) => x - y);
  return sorted[Math.floor(q * (sorted.length - 1))];
}

function bodyBox(cam) {
  const xs = [];
  const ys = [];
  const trunk = [];
  Object.values(cam).forEach(([px, py]) => px.forEach((x, f) => {
    if (x === null || py[f] === null) return;
    xs.push(x);
    ys.push(py[f]);
  }));
  if (cam.head) cam.head[0].forEach((x, f) => {
    const p = point(cam, 'head', f);
    const q = point(cam, 'torso_bottom', f);
    if (p && q) trunk.push(Math.hypot(p[0] - q[0], p[1] - q[1]));
  });
  if (!trunk.length) return null;
  const x0 = quantile(xs, 0.005);
  const x1 = quantile(xs, 0.995);
  const y0 = quantile(ys, 0.005) - 0.25 * quantile(trunk, 0.5);
  const y1 = quantile(ys, 0.995);
  let unit = 0;
  for (const [a, b] of SEGMENTS) {
    if (!cam[a] || !cam[b]) continue;
    const lengths = [];
    cam[a][0].forEach((x, f) => {
      const p = point(cam, a, f);
      const q = point(cam, b, f);
      if (p && q) lengths.push(Math.hypot(p[0] - q[0], p[1] - q[1]));
    });
    if (lengths.length) unit += quantile(lengths, 0.5);
  }
  if (!unit) return null;
  const pad = 0.1 * Math.max(x1 - x0, y1 - y0);
  const fit = Math.min(600 / (x1 - x0 + 2 * pad), 300 / (y1 - y0 + 2 * pad));
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, size: quantile(trunk, 0.5), unit, fit };
}

function makeCrops(joints) {
  const boxes = Object.entries(joints || {}).map(([name, cam]) => [name, bodyBox(cam)]).filter(([, box]) => box);
  const size = Math.min(BODY, quantile(boxes.map(([, box]) => box.fit * box.size), 0.5));
  const middle = quantile(boxes.map(([, box]) => size / box.size), 0.5);
  const zoom = (box) => Math.min(MAX_ZOOM, box.fit, Math.max(0.8 * middle, Math.min(1.25 * middle, size / box.size)));
  const u = 0.6 * boxes.reduce((sum, [, box]) => sum + box.unit * zoom(box), 0) / boxes.length;
  return Object.fromEntries(boxes.map(([name, box]) => {
    const z = zoom(box);
    return [name, { x: box.cx - 320 / z, y: box.cy - 165 / z, z, u }];
  }));
}

function drawSkeleton(ctx, cam, f, at, u, target) {
  const line = (a, b, color, width) => {
    if (!a || !b) return;
    const [x1, y1] = at(a);
    const [x2, y2] = at(b);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };
  const dot = (q, r, color) => {
    if (!q) return;
    const [x, y] = at(q);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  };
  ctx.lineCap = 'round';
  const top = point(cam, 'torso_top', f);
  const bottom = point(cam, 'torso_bottom', f);
  line(top, bottom, 'rgba(255,255,255,0.55)', 0.018 * u);
  for (const side of ['left', 'right']) {
    line(top, point(cam, `${side}_shoulder`, f), 'rgba(255,255,255,0.35)', 0.012 * u);
    line(bottom, point(cam, `${side}_hip`, f), 'rgba(255,255,255,0.35)', 0.012 * u);
    for (const [a, b] of BONES) {
      line(point(cam, `${side}_${a}`, f), point(cam, `${side}_${b}`, f), 'rgba(255,255,255,0.55)', 0.018 * u);
    }
  }
  dot(point(cam, 'head', f), 0.035 * u, 'rgba(255,255,255,0.7)');
  if (!target) return;
  const [side, joint] = target;
  const [p, j, d] = CHAIN[joint].map((n) => point(cam, `${side}_${n}`, f));
  line(p, j, COLORS.live, 0.03 * u);
  line(j, d, COLORS.live, 0.03 * u);
  if (p && j && d) {
    const [jx, jy] = at(j);
    const [px, py] = at(p);
    const [dx, dy] = at(d);
    const a1 = Math.atan2(py - jy, px - jx);
    let diff = Math.atan2(dy - jy, dx - jx) - a1;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    const r = 0.35 * Math.min(Math.hypot(px - jx, py - jy), Math.hypot(dx - jx, dy - jy));
    ctx.fillStyle = 'rgba(61,214,176,0.3)';
    ctx.beginPath();
    ctx.moveTo(jx, jy);
    ctx.arc(jx, jy, r, a1, a1 + diff, diff < 0);
    ctx.closePath();
    ctx.fill();
  }
  for (const q of [p, j, d]) dot(q, 0.022 * u, '#fff');
}

function drawOverlay(f) {
  const ratio = sizeCanvas(overlay);
  const ctx = overlay.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, overlay.width, overlay.height);
  if (!data) return;
  ctx.imageSmoothingQuality = 'high';
  const label = Math.min(14, Math.max(10, overlay.clientWidth / 100)) * ratio;
  ctx.font = `${label}px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const cols = matchMedia('(max-width: 640px)').matches ? 2 : 3;
  const s = overlay.width / (cols * 640);
  const k = video.videoWidth / 1920;
  const live = data.split === 'live';
  const target = live ? [data.side, data.joint] : TARGET[data.exercise];
  const g = live && Object.keys(data.joints).length === 1 ? 2 : 1;
  CAMERAS.forEach((name, i) => {
    if (live && !data.joints[name]) return;
    const sx = (i % 3) * 640;
    const sy = Math.floor(i / 3) * 360;
    const ox = g === 2 ? 0 : (i % cols) * 640;
    const oy = g === 2 ? 0 : Math.floor(i / cols) * 360;
    const c = crops[name] || { x: 0, y: 0, z: 1, u: 200 };
    const z = c.z * g;
    const x0 = Math.max(0, c.x);
    const y0 = Math.max(0, c.y);
    const x1 = Math.min(640, c.x + 640 / c.z);
    const y1 = Math.min(360, c.y + 360 / c.z);
    if (k && x1 > x0 && y1 > y0) {
      ctx.drawImage(video, (sx + x0) * k, (sy + y0) * k, (x1 - x0) * k, (y1 - y0) * k,
        (ox + (x0 - c.x) * z) * s, (oy + (y0 - c.y) * z) * s, (x1 - x0) * z * s, (y1 - y0) * z * s);
    }
    const cam = data.joints[name];
    const at = (p) => [(ox + (p[0] - c.x) * z) * s, (oy + (p[1] - c.y) * z) * s];
    if (cam && $('show-skeleton').checked) drawSkeleton(ctx, cam, f, at, 0.6 * c.u * g * s, target);
    if (live) return;
    ctx.fillStyle = 'rgba(255,255,255,0.75)';
    ctx.fillText(name, (ox + 320) * s, (oy + 338) * s);
  });
}

function dialPath(angle) {
  const t = Math.max(0, Math.min(180, angle)) * Math.PI / 180;
  const x = 100 - 80 * Math.cos(t);
  const y = 110 - 80 * Math.sin(t);
  return `M20 110 A80 80 0 0 1 ${x.toFixed(1)} ${y.toFixed(1)}`;
}

function repAt(f) {
  return data.repetitions.findIndex((r) => f >= r.start_frame && f < r.end_frame);
}

function degrees(values, f) {
  return values && values[f] !== null ? fmt(values[f], 0) + '°' : '–';
}

function updateReadouts(f) {
  const angle = data.combined[f];
  $('angle-now').textContent = fmt(angle, 0);
  $('dial-arc').setAttribute('d', angle === null ? '' : dialPath(angle));
  $('fused-now').textContent = degrees(data.fused, f);
  $('sils-now').textContent = degrees(data.sils, f);
  $('mocap-now').textContent = degrees(data.mocap, f);
  $('raise-now').textContent = degrees(data.raise, f);
  $('time').textContent = `${(f / data.fps).toFixed(1)} ${T.sec}`;
  const k = repAt(f);
  $('rep-now').textContent = k >= 0 ? k + 1 : '–';
  $('rep-total').textContent = T.of(data.repetitions.length);
  const r = data.repetitions[k];
  $('rep-detail').textContent = r ? T.rep_detail(fmt(r.rom_deg), fmt(r.duration_s)) : T.between;
  const stable = data.trunk ? data.trunk[f] : null;
  $('trunk-now').textContent = stable === null ? '–' : stable ? T.stable : T.moving;
  document.querySelectorAll('#reps tr').forEach((row, i) => row.classList.toggle('current', i === k));
}

function shown(name) {
  return $(`show-${name}`).checked && !$(`show-${name}`).disabled;
}

function series(name) {
  return shown(name) ? data[name] || [] : [];
}

function network(name) {
  return shown(name) && data.networks ? data.networks[name] || [] : [];
}

function median5(values) {
  return values.map((v, i) => {
    const near = values.slice(Math.max(0, i - 2), i + 3).filter((x) => x !== null).sort((a, b) => a - b);
    return near.length ? near[Math.floor((near.length - 1) / 2)] : null;
  });
}

function range(values) {
  const v = values.filter((x) => x !== null).sort((a, b) => a - b);
  return v.length ? v[Math.floor(0.95 * (v.length - 1))] - v[Math.floor(0.05 * (v.length - 1))] : 0;
}

function raiseAngle(d, side, joint) {
  const [top, bottom, a, b] = RAISE[joint];
  const cams = Object.values(d.joints || {}).map((cam) => {
    const p = cam[`${side}_${top}`];
    const q = cam[`${side}_${bottom}`];
    if (!p || !q) return null;
    const angle = [];
    const length = [];
    p[0].forEach((x, i) => {
      const dx = q[0][i] - x;
      const dy = q[1][i] - p[1][i];
      const n = Math.hypot(dx, dy);
      const ok = x !== null && q[0][i] !== null && n > 0;
      angle.push(ok ? (Math.acos(Math.max(-1, Math.min(1, dy / n))) * 180) / Math.PI : null);
      length.push(ok ? n : null);
    });
    const sorted = length.filter((v) => v !== null).sort((x, y) => x - y);
    const top95 = sorted[Math.floor(0.95 * (sorted.length - 1))] || 1;
    return { angle: median5(angle), length: length.map((v) => (v === null ? null : v / top95)) };
  }).filter(Boolean);
  if (!cams.length) return null;
  const fused = cams[0].angle.map((_, i) => {
    let sum = 0;
    let weight = 0;
    cams.forEach((c) => {
      if (c.angle[i] === null || c.length[i] === null) return;
      const w = c.length[i] ** 4;
      sum += w * c.angle[i];
      weight += w;
    });
    return weight > 0 ? sum / weight : null;
  });
  return median5(fused).map((v) => (v === null ? null : a * v + b));
}

function drawChart(f) {
  const ratio = sizeCanvas(chart);
  const ctx = chart.getContext('2d');
  const w = chart.width;
  const h = chart.height;
  ctx.clearRect(0, 0, w, h);
  if (!data) return;
  const left = 44 * ratio;
  const right = 10 * ratio;
  const top = 22 * ratio;
  const bottom = 24 * ratio;
  const cameras = shown('cameras') && data.sils_cameras ? CAMERAS.map((cam) => data.sils_cameras[cam] || []) : [];
  let all = [...series('fused'), ...series('sils'), ...series('combined'), ...series('mocap'), ...series('raise'), ...series('mocap_raise'), ...cameras.flat(), ...NETWORKS.flatMap(network)].filter((v) => v !== null);
  if (!all.length) all = [0, 180];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const pad = (hi - lo) * 0.08 + 1;
  lo -= pad;
  hi += pad;
  const x = (i) => left + (i / (data.frames - 1)) * (w - left - right);
  const y = (v) => top + (1 - (v - lo) / (hi - lo)) * (h - top - bottom);
  ctx.font = `${12 * ratio}px ${FONT}`;
  ctx.fillStyle = COLORS.muted;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  const step = hi - lo > 80 ? 20 : 10;
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    ctx.beginPath();
    ctx.moveTo(left, y(v));
    ctx.lineTo(w - right, y(v));
    ctx.stroke();
    ctx.fillText(`${v}°`, 4 * ratio, y(v) + 4 * ratio);
  }
  for (let t = 0; t <= data.frames / data.fps; t += 5) {
    ctx.fillText(`${t} ${T.sec}`, x(t * data.fps) - 8 * ratio, h - 6 * ratio);
  }
  if (shown('reps')) data.repetitions.forEach((r, k) => {
    ctx.fillStyle = k % 2 ? COLORS.band2 : COLORS.band;
    ctx.fillRect(x(r.start_frame), top, x(r.end_frame) - x(r.start_frame), h - top - bottom);
    ctx.fillStyle = COLORS.edge;
    ctx.fillRect(x(r.start_frame), top, 2 * ratio, h - top - bottom);
  });
  if (shown('ann')) (data.annotated || []).forEach((a) => {
    ctx.fillStyle = COLORS.ann;
    ctx.fillRect(x(a.start_frame), 4 * ratio, 1.5 * ratio, 14 * ratio);
    ctx.fillRect(x(a.end_frame), 4 * ratio, 1.5 * ratio, 14 * ratio);
    ctx.fillRect(x(a.start_frame), 10 * ratio, x(a.end_frame) - x(a.start_frame), 1 * ratio);
  });
  const curve = (values, color, width, dash) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width * ratio;
    ctx.setLineDash(dash.map((d) => d * ratio));
    ctx.beginPath();
    let drawing = false;
    values.forEach((v, i) => {
      if (v === null) {
        drawing = false;
        return;
      }
      if (drawing) ctx.lineTo(x(i), y(v));
      else ctx.moveTo(x(i), y(v));
      drawing = true;
    });
    ctx.stroke();
    ctx.setLineDash([]);
  };
  cameras.forEach((values, k) => curve(values, COLORS.cameras[k], 1, [3, 2]));
  curve(series('mocap'), COLORS.mocap, 1.6, [5, 4]);
  curve(series('mocap_raise'), COLORS.raise, 1.4, [5, 4]);
  curve(series('raise'), COLORS.raise, 2, []);
  NETWORKS.forEach((name) => curve(network(name), COLORS[name], 1.4, []));
  curve(series('sils'), COLORS.sils, 1.8, []);
  curve(series('combined'), COLORS.combined, 1.8, []);
  curve(series('fused'), COLORS.fused, 2.4, []);
  ctx.strokeStyle = COLORS.ann;
  ctx.lineWidth = 1.5 * ratio;
  ctx.beginPath();
  ctx.moveTo(x(f), top - 4 * ratio);
  ctx.lineTo(x(f), h - bottom);
  ctx.stroke();
  chart.dataset.left = left / ratio;
  chart.dataset.right = right / ratio;
}

function render(force) {
  const f = currentFrame();
  if (data && mode !== 'results' && (force || f !== lastFrame)) {
    lastFrame = f;
    drawOverlay(f);
    drawChart(f);
    updateReadouts(f);
  }
  requestAnimationFrame(() => render(false));
}

function bestScore(r) {
  let best = null;
  let bestIou = 0.3;
  (data.annotated || []).forEach((a) => {
    const inter = Math.min(a.end_frame, r.end_frame) - Math.max(a.start_frame, r.start_frame);
    const union = Math.max(a.end_frame, r.end_frame) - Math.min(a.start_frame, r.start_frame);
    const iou = union > 0 ? Math.max(0, inter / union) : 0;
    if (iou > bestIou) {
      bestIou = iou;
      best = a.score;
    }
  });
  return best;
}

function fillTable() {
  $('reps-head').innerHTML = T.heads.map((h) => `<th>${h}</th>`).join('');
  const body = $('reps');
  body.innerHTML = '';
  if (!data) return;
  const deg = (v) => (v === null || v === undefined ? '–' : `${fmt(v)}°`);
  const speed = (v) => (v === null || v === undefined ? '–' : `${fmt(v, 0)}${T.per_sec}`);
  data.repetitions.forEach((r, i) => {
    const row = document.createElement('tr');
    const cells = [i + 1, `${fmt(r.start_frame / data.fps)}–${fmt(r.end_frame / data.fps)}`, deg(r.rom_deg), deg(r.mocap_rom_deg), speed(r.peak_velocity_deg_s),
      fmt(r.sparc, 2), deg(r.sils_rom_deg), speed(r.sils_peak_velocity_deg_s), fmt(bestScore(r), 0)];
    cells.forEach((c) => {
      const td = document.createElement('td');
      td.textContent = c;
      row.appendChild(td);
    });
    row.addEventListener('click', () => {
      video.currentTime = (r.start_frame + 0.5) / data.fps;
    });
    body.appendChild(row);
  });
}

function describeRecording() {
  if (!data) return;
  const d = data;
  const live = d.split === 'live';
  $('recog-h').textContent = T.recognized_h;
  $('recog-name').textContent = d.recognized ? T.exercise_short(d.recognized) : T.none;
  $('recog-detail').textContent = d.recognized ? exerciseDetail(d.recognized) : '';
  const sure = d.recognized_confidence === null || d.recognized_confidence === undefined || d.recognized_confidence >= SURE;
  const known = d.recognized_confidence !== null && d.recognized_confidence !== undefined;
  const check = !known ? '' : sure ? T.sure(pct(d.recognized_confidence)) : T.unsure(d.recognized, d.second, pct(d.recognized_confidence), pct(d.second_confidence));
  $('recog-check').textContent = live ? `${check} ${T.measured(jointName(`${d.side}_${d.joint}`), d.chosen_by_hand)}`.trim() : check;
  const single = Object.keys(d.joints || {}).length < 2;
  const knee = (live ? d.joint : TARGET[d.exercise][1]) === 'knee';
  $('dial-label').textContent = single ? (knee ? T.knee : T.elbow) : (knee ? T.knee_all : T.elbow_all);
  $('show-cameras').parentElement.hidden = single;
  const joint = knee ? 'knee' : 'elbow';
  d.raise = raiseAngle(d, live ? d.side : TARGET[d.exercise][0], joint);
  const moves = d.raise && (live ? range(d.raise) >= RAISE_MIN : RAISE_EXERCISES.includes(d.exercise));
  if (!moves) d.raise = null;
  $('show-raise').parentElement.hidden = !moves;
  $('raise-now').parentElement.hidden = !moves;
  $('legend-raise').textContent = T[`legend_raise_${joint}`];
  $('dial-raise').textContent = T[`dial_raise_${joint}`];
  setAvailable('raise', d.raise, '');
  setAvailable('mocap_raise', d.mocap_raise, T.no_mocap);
  $('show-mocap_raise').parentElement.hidden = !moves || !d.mocap_raise;
  if (!moves) d.mocap_raise = null;
  const stable = (d.trunk || []).filter(Boolean).length;
  $('trunk-detail').textContent = d.trunk ? T.stable_pct(Math.round(100 * stable / d.trunk.length)) : '';
  setAvailable('mocap', d.mocap, T.no_mocap);
  $('mocap-now').parentElement.hidden = !d.mocap;
  setAvailable('ann', d.annotated && d.annotated.length, T.no_ann);
  setAvailable('cameras', d.sils_cameras, '');
  NETWORKS.forEach((name) => setAvailable(name, d.networks && d.networks[name], T.no_network));
  fillTable();
  lastFrame = -1;
}

function setAvailable(name, available, reason) {
  const input = $(`show-${name}`);
  input.disabled = !available;
  input.parentElement.title = available ? '' : reason;
}

function showRecording(d, videoUrl) {
  data = d;
  crops = makeCrops(d.joints);
  video.src = videoUrl;
  video.playbackRate = Number($('speed').value);
  $('play').textContent = T.play;
  describeRecording();
}

async function loadDataset() {
  const s = $('subject').value;
  const e = $('exercise').value;
  item = index.find((r) => String(r.subject) === s && r.exercise === e);
  if (!item) return;
  const d = await fetch(`/data/${s}_${e}.json`).then((r) => r.json());
  showRecording(d, `/videos/${s}_${e}.mp4`);
}

function fillSubjects() {
  const keep = $('subject').value;
  const subjects = [...new Map(index.map((r) => [r.subject, r])).values()].sort((a, b) => a.subject - b.subject);
  $('subject').innerHTML = subjects.map((r) => `<option value="${r.subject}">${r.subject}${r.split === 'test' ? T.test_suffix : ''}</option>`).join('');
  if (keep) $('subject').value = keep;
}

function fillExercises() {
  const s = $('subject').value;
  const keep = $('exercise').value;
  const exercises = index.filter((r) => String(r.subject) === s).map((r) => r.exercise).sort();
  $('exercise').innerHTML = exercises.map((e) => `<option value="${e}">${exerciseName(e)}</option>`).join('');
  if (exercises.includes(keep)) $('exercise').value = keep;
  const joint = $('live-joint').value;
  $('live-joint').innerHTML = `<option value="">${T.auto}</option>` + ['left_knee', 'right_knee', 'left_elbow', 'right_elbow'].map((j) => `<option value="${j}">${jointName(j)}</option>`).join('');
  $('live-joint').value = joint;
}

function table(columns, rows) {
  const head = columns.map((c) => `<th>${c}</th>`).join('');
  const body = rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('');
  return `<div class="table-box"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function matrix(rec) {
  const max = Math.max(...rec.matrix.flat());
  const head = `<th></th>${rec.labels.map((l) => `<th>${l}</th>`).join('')}`;
  const body = rec.matrix.map((row, i) => `<tr><th>${rec.labels[i]}</th>${row.map((v, j) => {
    const color = v === 0 ? 'transparent' : i === j ? `rgba(14,124,102,${0.15 + 0.6 * v / max})` : `rgba(178,58,58,${0.25 + 0.5 * v / max})`;
    return `<td style="background:${color}">${v || ''}</td>`;
  }).join('')}</tr>`).join('');
  return `<div class="table-box matrix"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table><p class="sub">${T.res_matrix}</p></div>`;
}

function splitResults(split, r) {
  let html = `<h2>${split === 'train' ? T.res_train : T.res_test}</h2>`;
  if (!r || !r.recognition) return html + `<p class="sub">${T.res_test_missing}</p>`;
  const rec = r.recognition;
  html += `<h3>${T.res_recog_h}</h3><div class="stats">`;
  html += `<div><b>${split === 'train' && r.recognition_seeds ? r.recognition_seeds.split(' ')[0] : rec.accuracy}%</b><span>${T.res_accuracy}${split === 'train' ? `, ${T.res_seeds}` : ''}</span></div>`;
  html += `<div><b>${rec.confident_pct}%</b><span>${T.res_confident}</span></div>`;
  html += `<div><b>${rec.confident_accuracy}%</b><span>${T.res_confident_acc}</span></div></div>`;
  html += matrix(rec);
  if (r.angle) {
    html += `<h3>${T.res_angle_h}</h3>`;
    html += table(T.angle_cols, r.angle.map((a) => [T.angle_names[a.angle], fmt(a.frame_mae, 2), fmt(a.recording_mae_median, 2), fmt(a.rep_rom_mae, 2)]));
  }
  if (r.boundaries) {
    html += `<h3>${T.res_bound_h}</h3>`;
    html += table(T.bound_cols, r.boundaries.map((b) => [T.bound_names[b.boundaries], fmt(b.matched_pct), fmt(b.median_iou, 2), fmt(b.start_err_s, 2), fmt(b.end_err_s, 2),
      b.boundaries === 'manual' ? '–' : fmt(b.count_exact_pct), fmt(b.rom_deg_mae, 2)]));
  }
  if (r.repetitions) {
    html += `<h3>${T.res_rep_h}</h3>`;
    html += table(T.rep_cols, r.repetitions.map((m) => [T.rep_names[m.metric] || m.metric, m.recordings, fmt(m.ref_median, 2), fmt(m.mae, 2), fmt(m.bias, 2), fmt(m.spearman, 3)]));
  }
  return html;
}

async function showResults() {
  if (!results) results = await fetch('/data/results.json').then((r) => r.json());
  $('results').innerHTML = splitResults('train', results.train) + splitResults('test', results.test);
}

function applyText() {
  document.title = T.title;
  document.querySelectorAll('[data-t]').forEach((el) => { el.textContent = T[el.dataset.t]; });
  document.querySelectorAll('[data-th]').forEach((el) => { el.innerHTML = T[el.dataset.th]; });
  $('chart').setAttribute('aria-label', 'Angle over time. Click to jump to a moment.');
  if (index.length) {
    fillSubjects();
    fillExercises();
  }
  describeRecording();
  if (mode === 'results') showResults();
}

function setMode(next) {
  mode = next;
  document.querySelectorAll('.mode').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === next);
    b.setAttribute('aria-selected', b.dataset.mode === next);
  });
  $('dataset-picker').hidden = next !== 'dataset';
  $('live-picker').hidden = next !== 'live';
  $('stage').hidden = next === 'results' || (next === 'live' && !(data && data.split === 'live'));
  $('results').hidden = next !== 'results';
  if ($('stage').hidden) {
    video.pause();
    if (next === 'results') showResults();
  }
  if (next === 'dataset') loadDataset();
  lastFrame = -1;
}

async function isSegmentation(file) {
  const v = document.createElement('video');
  v.muted = true;
  v.src = URL.createObjectURL(file);
  try {
    await new Promise((resolve, reject) => {
      v.onloadeddata = resolve;
      v.onerror = reject;
    });
    const canvas = document.createElement('canvas');
    canvas.width = 160;
    canvas.height = 90;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const length = Number.isFinite(v.duration) ? v.duration : 1;
    let dark = 0;
    let colour = 0;
    let palette = 0;
    for (let k = 0; k < 5; k += 1) {
      v.currentTime = length * (k + 0.5) / 5;
      await new Promise((resolve) => { v.onseeked = resolve; });
      ctx.drawImage(v, 0, 0, 160, 90);
      const px = ctx.getImageData(0, 0, 160, 90).data;
      for (let i = 0; i < px.length; i += 4) {
        const pixel = [px[i], px[i + 1], px[i + 2]];
        if (Math.max(...pixel) < 40) dark += 1;
        else {
          colour += 1;
          if (pixel.every((x) => Math.min(x, Math.abs(x - 128), 255 - x) < 40)) palette += 1;
        }
      }
    }
    return dark / (dark + colour) > 0.7 && palette / Math.max(colour, 1) > 0.5;
  } catch {
    return false;
  } finally {
    URL.revokeObjectURL(v.src);
  }
}

async function runLive() {
  const file = $('upload').files[0];
  if (!file) return;
  $('progress').hidden = false;
  $('upload').disabled = true;
  $('bar').style.width = '0%';
  $('progress-text').textContent = T.uploading;
  const rgb = !(await isSegmentation(file));
  const form = new FormData();
  form.append('cam0', file);
  form.append('joint', $('live-joint').value);
  if (rgb) form.append('rgb', '1');
  form.append('masks', $('live-masks').value);
  const waiting = $('live-masks').value === 'densepose' ? T.uploading_rgb_precise : T.uploading_rgb;
  $('progress-text').textContent = rgb ? waiting : T.uploading;
  try {
    const response = await fetch('/api/analyze', { method: 'POST', body: form }).then((r) => r.json());
    if (response.error) throw new Error(response.error);
    while (true) {
      await new Promise((r) => setTimeout(r, 1000));
      const job = await fetch(`/api/jobs/${response.job}`).then((r) => r.json());
      $('bar').style.width = `${pct(job.progress || 0)}%`;
      $('progress-text').textContent = rgb ? `${waiting} ${pct(job.progress || 0)}%` : T.working(pct(job.progress || 0));
      if (job.error) throw new Error(job.error);
      if (job.done) {
        const d = await fetch(job.data_url).then((r) => r.json());
        item = null;
        showRecording(d, job.video_url);
        $('stage').hidden = false;
        break;
      }
    }
  } catch (error) {
    $('progress-text').textContent = T.failed(error.message);
  }
  $('upload').disabled = false;
  $('upload').value = '';
}

function seekFromChart(event) {
  if (!data) return;
  const box = chart.getBoundingClientRect();
  const left = Number(chart.dataset.left || 0);
  const right = Number(chart.dataset.right || 0);
  const t = (event.clientX - box.left - left) / (box.width - left - right);
  video.currentTime = Math.max(0, Math.min(1, t)) * (data.frames - 1) / data.fps;
}

async function init() {
  applyText();
  index = await fetch('/data/index.json').then((r) => r.json());
  fillSubjects();
  fillExercises();
  $('subject').addEventListener('change', () => {
    fillExercises();
    loadDataset();
  });
  $('exercise').addEventListener('change', loadDataset);
  await loadDataset();
  render(true);
}

$('play').addEventListener('click', () => {
  if (video.paused) video.play();
  else video.pause();
});
video.addEventListener('play', () => { $('play').textContent = T.pause; });
video.addEventListener('pause', () => { $('play').textContent = T.play; });
video.addEventListener('seeked', () => { lastFrame = -1; });
video.addEventListener('loadeddata', () => { lastFrame = -1; });
video.addEventListener('ended', () => { $('play').textContent = T.play; });
$('speed').addEventListener('change', () => { video.playbackRate = Number($('speed').value); });
document.querySelectorAll('.controls input, .series input').forEach((input) => input.addEventListener('change', () => { lastFrame = -1; }));
new ResizeObserver(() => { lastFrame = -1; }).observe($('frame-box'));
new ResizeObserver(() => { lastFrame = -1; }).observe(chart);
chart.addEventListener('click', seekFromChart);
chart.addEventListener('keydown', (event) => {
  if (!data) return;
  if (event.key === 'ArrowRight') video.currentTime += 1 / data.fps;
  if (event.key === 'ArrowLeft') video.currentTime -= 1 / data.fps;
  if (event.key === ' ') {
    event.preventDefault();
    $('play').click();
  }
});
document.querySelectorAll('.mode').forEach((button) => button.addEventListener('click', () => setMode(button.dataset.mode)));
$('upload').addEventListener('change', runLive);
init();
