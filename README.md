# Rehabilitation Exercise Analysis with UCOPhyRehab++

A computer vision project for analysing rehabilitation exercises from multiple camera views. Given synchronised body-part segmentation videos of one exercise from 1–5 cameras, the system tells which of 16 exercises it is, measures the knee or elbow angle in every frame, finds every repetition, describes its range of motion (ROM), speed and smoothness, and checks whether the trunk stayed stable. It combines an interpretable geometric algorithm with a ResNet-18 network trained on the same data.

On the 6 held-out test participants the combined angle is **6.09° per frame** and **3.56° per repetition ROM** from motion capture, the exercise is recognised in **97.9%** of recordings and repetitions are counted exactly in **83.5%**, without any manual annotation. The key number can be reproduced with one command, see [Reproduce the key result](#reproduce-the-key-result).

For the network we compared five visual representations of the same movement: cropped silhouettes give the lowest error of a single model (6.93° per camera frame), followed by semantic segmentation (7.21°), full silhouettes (7.65°) and TV-L1 optical flow (8.72°); GMFlow optical flow does not generalise to the test participants (42.7°).

Built on the [UCOPhyRehab++](https://github.com/AVAuco/ucophyrehabpp) dataset and its reference experiment pipeline.

## Team

| Member | Main responsibility |
|---|---|
| Daryna Prytula | Geometric movement analysis, active-limb detection, joint-angle estimation and camera fusion, YOLO fine-tuning, repetitions and their metrics, trunk stability, exercise recognition, combined angle, web demo |
| Sofiia Pereima | Model training, evaluation, and comparison of joint-angle prediction across visual representations and repetition-level physiotherapist scores, movement descriptors, Streamlit application |

## Problem and motivation

Rehabilitation has become an essential part of life for many Ukrainians. Performing prescribed exercises correctly is an important part of recovery: it can help reduce the risk of injury, avoid unnecessary physical strain and improve the effectiveness of rehabilitation.

Exercise quality is usually assessed by a physiotherapist. However, continuous professional supervision is not always possible, especially when patients complete part of their rehabilitation independently. Modern computer vision and movement-analysis methods offer a way to process video recordings automatically and examine human movement and exercise technique.

Our original [proposal](docs/proposal/proposal_Prytula_Pereima.pdf) envisaged a system that takes an exercise recording as input and predicts an exercise-quality score. As a step towards that goal, the project measures what a physiotherapist looks at first: how far the joint bends in every frame and in every repetition, how many repetitions were done, how fast and smooth they were and whether the trunk moved. We checked whether these measurements explain the physiotherapist's score; they do not yet (see [Limitations](#limitations-and-next-steps)), so the project reports the measurements and does not predict a quality score.

**Input:** synchronised semantic segmentation videos of one exercise from 1–5 cameras (an ordinary RGB video can be turned into such masks, see [Web demo](#web-demo)).
**Output:** exercise name, knee or elbow angle in every frame, every repetition with its ROM, speed and smoothness, the number of repetitions, a ROM reliability level and the trunk status.

Our main motivation is to contribute to addressing a problem that matters to many people, with the potential to make rehabilitation easier for patients and support the work of physiotherapists. The project also gives us an opportunity to investigate the capabilities and limitations of modern artificial intelligence and computer vision methods for analysing human movement.

## Dataset

We work with UCOPhyRehab++, a multi-view and multi-modal dataset for rehabilitation exercise analysis (open, CC BY 4.0). The dataset used in our project contains:

- 27 participants (IDs `0`–`26`);
- 16 exercises (`01`–`16`): 8 for the knee and 8 for the elbow, seated, standing and lying;
- 5 synchronised camera viewpoints (`cam0`–`cam4`) at 30 FPS: 432 recordings, 2,160 videos;
- visual representations: full and cropped silhouettes, semantic segmentation (14 body parts, each its own colour), TV-L1 and GMFlow optical flow;
- 3D motion capture with the knee or elbow angle for 395 of the 432 recordings;
- for every scored repetition, its start and end frame and the physiotherapist's score.

We split the data by participant, so no person appears in two sets:

| Set | Participants | Recordings (with motion capture) | Used for |
|---|---|---|---|
| Train | 21: 1, 2, 4–6, 9–19, 21, 22, 24–26 | 336 (307) | fitting every parameter and model |
| Validation | inside train | — | geometry: leave-one-participant-out (21 folds); network: 5 participant folds |
| Test | 6: 0, 3, 7, 8, 20, 23 | 96 (88) | reporting only |

All parameters, weights and model choices were selected on the training participants only; the test participants were used only to report each final variant.

**Data source:** [UCOPhyRehab++ on Zenodo](https://doi.org/10.5281/zenodo.17935736). The dataset is not included in this repository; follow the dataset's own access and licence terms. Licence, personal data and risks are described in [`data/README.md`](data/README.md).

### Visual representations

The dataset includes several visual representations of rehabilitation exercises, including full silhouettes (`sils`), semantic segmentation (`semantic_segmentation`), cropped silhouettes (`sils_cropped`), GMFlow optical flow (`of_gmflow`) and TV-L1 optical flow (`of_tvl1`).

![UCOPhyRehab++ visual representations](img/modalities_sample.png)

*Examples of the different visual representations available in UCOPhyRehab++.*

## Approach

```mermaid
flowchart TD
    A["Segmentation videos, 1-5 cameras"] --> B["Body-part masks"]
    B --> C["Active limb and side"]
    C --> D["Joints: mask ends and axes + YOLO11-pose keypoints"]
    D --> E["Angle per camera, corrected a * angle + b"]
    E --> F["Fusion of 5 cameras, weight 1 / error²"]
    A --> G["ResNet-18 network, 5 fold models"]
    G --> H["Average over cameras"]
    F --> I["Combined angle = w * geometry + (1 - w) * network"]
    H --> I
    C --> J["Exercise recognition, random forest"]
    F --> K["Repetition boundaries"]
    B --> L["Trunk stability"]
    I --> M["Exercise report: name, angle, repetitions with ROM, speed, smoothness, trunk"]
    J --> M
    K --> M
    L --> M
```

Why two methods. Segmentation shows which pixels are the thigh, shin, upper arm or forearm, so the angle can be measured directly between body parts: the result is interpretable and can be checked frame by frame. But a 2D angle depends on where the camera stands. A network learns the angle from many examples and is steadier, yet explains nothing. Their errors differ, so a weighted combination beats each of them alone. Five cameras see the joint from different sides, and fusing them removes most of the view error.

### 1. Learning-based angle prediction

Each ResNet18 regressor predicts one reference joint angle per frame. We use all five cameras and split by participant, keeping every recording of a person in the same partition. Five validation folds of sizes 5, 4, 4, 4 and 4 cover 21 development participants. Each out-of-fold (OOF) prediction comes from a model trained without the participant in that frame. The [split files](results/cross_validation/splits/) also reserve participants **0, 3, 7, 8, 20 and 23** for independent testing.

After cross-validation we trained a separate final model per representation on all 21 development participants for three epochs. We use its held-out predictions for angle evaluation and downstream score testing. The development score features use only OOF predictions.

### 2. Geometric movement analysis

The geometric algorithm reads the colour-coded semantic segmentation frames and applies geometric and temporal rules:

1. **Body parts.** Each colour of the segmentation video becomes a mask.
2. **Active limb and side.** The limb (arm or leg) is chosen from the motion of the keypoints in five cameras. For leg exercises the side comes from the motion of the foot mask relative to the torso, so a passive leg that only seems to move in 2D is not marked active.
3. **Joints.** Keypoints come from the mask ends and axes, plus optional YOLO11-pose keypoints. For lying poses YOLO was fine-tuned on 22,151 frames of the training participants, labelled by projecting motion-capture joints into each camera.
4. **Angle per camera.** Each segment direction averages the keypoint direction and the mask axis (hybrid angle), then the angle is corrected as `a · angle + b` for each exercise and camera, fitted on the training participants.
5. **Fusion of 5 cameras.** A weighted mean of the corrected angles, weight = 1 / (training error of that camera)².
6. **Repetitions.** The period is the first strong peak of the autocorrelation averaged over the cameras; repetitions are the angle peaks in every camera, and the count is the median over cameras. Boundaries are the rest positions between neighbouring peaks.
7. **Repetition metrics.** Duration, ROM, mean and peak angular velocity and smoothness (SPARC) of every repetition, plus a ROM reliability level (high / medium / low) from the spread of the five camera ROMs.
8. **Trunk stability.** The trunk is marked as moved when the torso and head masks shift by more than 0.05 of the torso length for at least 1 s.

### 3. Exercise recognition and the combined angle

- **Exercise recognition.** A random forest (500 trees) recognises the exercise from features of the geometric output: tilt and movement of every segment, the knee and elbow angles with their range and rhythm, segment sizes and left/right differences.
- **Combined angle.** `w · geometric + (1 − w) · network`, with one weight `w` per exercise fitted by least squares on the training participants (0.44–1.0). The network angle is the average of the five cross-validation ResNet-18 models on semantic segmentation and of the five cameras.

## Evaluation

We evaluate against the motion-capture knee or elbow angle and the physiotherapist's repetition marks.

| Output | Metric | Interpretation |
|---|---|---|
| Joint angle | MAE per frame, degrees ↓ | Error against the motion-capture angle |
| ROM | MAE of a recording or of a repetition, degrees ↓ | ROM is the 95th–5th percentile range (recording) or the range of the smoothed angle within an annotated repetition |
| Active limb and side | exactly right, % ↑ | Against the limb and sides that the exercise definition requires |
| Repetition count | exact / within ±1, % ↑ | Against the annotated repetitions |
| Trunk moved | AUC ↑ | Against hip or shoulder displacement in motion capture (no trunk labels exist) |
| Exercise | accuracy, % ↑ | 16 classes, chance 6.25% |
| Learned angle predictor | MAE, RMSE, cross-validation mean ± standard deviation | Per camera frame, as in the reference pipeline |

Keypoint accuracy was checked without manual labelling: the motion-capture joints were projected into every camera and compared with the estimated keypoints (see [Keypoints against motion capture](#keypoints-against-motion-capture)).

## Results

### Final results on the test participants

Test: 6 participants, 96 recordings (88 with motion capture), 390 annotated repetitions. Baseline: our first version of the geometric algorithm (one camera at a time, no correction, fixed-cycle counter, torso-tilt rule), run on the same test participants with the same metrics.

| Task | Metric | Baseline (first version) | Ours |
|---|---|---:|---:|
| Knee / elbow angle | MAE per frame, ° ↓ | 9.99 | 6.09 |
| Frames with an angle | % ↑ | 92.1 | 100 |
| ROM of a recording | MAE, ° ↓ | 16.8 | 4.11 |
| Active limb and side | exactly right, % ↑ | 86.5 | 97.9 |
| Repetition count | exact / within ±1, % ↑ | 68 / 92 | 83.5 / 94.5 |
| Trunk moved | AUC ↑ | 0.65 | 0.83 |
| Exercise (16 classes) | accuracy, % ↑ | 6.25 (chance) | 97.9 |

↓ lower is better · ↑ higher is better. The ROM per recording is the geometric algorithm alone; recognition had no earlier version, so it is compared with chance (1 of 16).

What each step adds (ablation, same test protocol):

| Variant | Angle per frame, ° ↓ | ROM per repetition, ° ↓ |
|---|---:|---:|
| First version, every camera separately | 9.99 | — |
| + hybrid angle and correction, every camera separately | 7.54 | — |
| + fusion of 5 cameras | 6.49 | 4.49 |
| + YOLO keypoints, fine-tuned for lying poses | 6.23 | 4.10 |
| Network alone (ResNet-18, 5 fold models, average of cameras) | 6.45 | 4.54 |
| Geometry + network combined (final) | 6.09 | 3.56 |

The combination lowers the ROM error of a repetition from 4.10° to 3.56° (Wilcoxon p = 0.003, 356 repetitions). Fine-tuning YOLO for lying poses lowers the ROM error of lying exercises from 4.44° to 3.03° (p = 0.018).

The network row is not the same measurement as the per-camera test MAE of the final model below (7.21°): here the five fold models and the five cameras are averaged into one angle per frame, and only the 88 test recordings with motion capture are scored.

- **Recognition.** 94 of 96 test recordings get the right exercise (97.9%; training participants, leave-one-out: 95.3 ± 0.4%). Both misses confuse the left and right arm in standing exercises (14 → 10, 15 → 11), and both had confidence below 0.6; all recordings with confidence of at least 0.6 (78%) are correct.
- **Repetitions without manual marks.** The automatic boundaries match 83.3% of the physiotherapist's repetitions (about 0.4–0.5 s off). The network's ROM error with our boundaries is 6.06° against 6.00° with the manual ones, so manual annotation is no longer needed. The rule used before, which splits the motion-capture angle at its minima, matches only 12.8% of the repetitions and needs motion capture.
- **Metrics of a repetition follow motion capture:** Spearman ρ = 0.95 for ROM, 0.91 for mean speed, 0.87 for peak speed and 0.73 for smoothness (86 recordings).
- **Trunk.** Precision 0.34, recall 0.70, false alarms 17.6% for the median of the five cameras: a screening signal, not a clinical measure.
- **One camera.** With a separate recognition model for one video, recognition from a single camera rises from 7.9% to 92.7% (480 test videos); the exact repetition count rises from 67.9% to 69.9%.
- **Other people, ordinary video.** On REHAB24-6 (RGB video, 3D motion capture; 40 recordings of arm swings, push-ups, lunges and squats), with DensePose turning RGB into masks, the angle error is 7.6–12.9° when the camera faces the plane of movement (squats 7.6°, arm swings 9.9°, lunges 12.9°) but 24–35° for knee exercises filmed from a 45° view, for every method, including YOLO on RGB. Film knee exercises from the side and arm exercises from the front.

**Main conclusion.** Neither method alone is enough: geometry is interpretable, the network is steady, and together they measure the joint angle within 6.1° per frame and the ROM of a repetition within 3.6° of motion capture, from video, without markers and without manual annotation.

The saved per-frame angles behind the final rows are in [`results/final_test/combined_angle/`](results/final_test/combined_angle/), and the two tables above in [`results/geometric_algorithm_results/`](results/geometric_algorithm_results/).

### Learning-based angle prediction

#### Cross-validation results

| Representation | Folds | CV MAE (°) | CV RMSE (°) | OOF frames | Pooled MAE (°) | Pooled RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|
| SILS | 5 | 7.4828 | 7.7508 | 1,099,290 | 7.4979 | 10.6547 |
| Semantic segmentation | 5 | 7.0768 | 7.3066 | 1,099,290 | 7.1926 | 10.0085 |
| GMFlow | 5 | 13.0876 | 19.3944 | 1,097,164 | 13.1300 | 19.4104 |
| Cropped silhouettes | 5 | 6.8270 | 9.5218 | 1,094,213 | 6.8551 | 9.5602 |
| TV-L1 | 5 | 8.0850 | 11.6654 | 1,097,775 | 8.1120 | 11.6990 |

CV columns average the five **saved checkpoint** validation rows. Logged RMSE aggregation differs across training versions. Pooled OOF RMSE uses a single frame-level calculation across all five folds. Coverage varies by representation.

[Epoch metrics](results/cross_validation/epoch_metrics.csv) use the last training entry for each validated epoch after a restart. [Fold details](results/cross_validation/best_logged_validation_by_fold.csv) separate the lowest logged MAE from the saved checkpoint. The checkpoint rule requires an MAE decrease greater than 0.01° (patience 3). The [OOF audit](results/cross_validation/oof_by_fold.csv) lists frame counts and CSV hashes.

#### Final joint angle prediction results

| Representation | Test frames | MAE (°) | RMSE (°) | Common MAE (°) | Common RMSE (°) |
|---|---:|---:|---:|---:|---:|
| SILS | 349,110 | 7.6497 | 10.7615 | 7.6504 | 10.7622 |
| Semantic segmentation | 349,110 | 7.2117 | 9.8924 | 7.2128 | 9.8938 |
| GMFlow | 348,680 | 42.7104 | 51.6114 | 42.7104 | 51.6114 |
| Cropped silhouettes | 349,110 | 6.9306 | 9.4884 | 6.9306 | 9.4882 |
| TV-L1 | 348,680 | 8.7182 | 13.2915 | 8.7182 | 13.2915

The TV-L1 final model was stopped after 1 of 3 planned epochs because of the time budget ([manual completion record](results/cross_validation/final_training/of_tvl1/final_train/of_tvl1_final/manual_completion.json)); its fold and test predictions are in [`results/cross_validation/of_tvl1/`](results/cross_validation/of_tvl1/) and [`test_evaluation/of_tvl1/`](results/cross_validation/test_evaluation/of_tvl1/).

The combined angle of the final system uses the semantic segmentation network, the same input the geometric algorithm reads. Cropped silhouettes, finished later, have a lower single-model error (6.93° against 7.21°) and are the first candidate for the next version of the combination.

The [full test](results/cross_validation/test_evaluation/final_comparison.csv) weights every available frame equally. The [common test](results/cross_validation/test_evaluation/common_frame_comparison.csv) uses the intersection of 348,680 numeric subject, exercise, camera and frame keys. Cropped silhouettes had the lowest error on both sets.

SILS and semantic segmentation use the retrained `ucophyrehab_final_full_dataset_v1` models. Their original normalization files both record mean 142.070242999122 and standard deviation 29.759031245682298. GMFlow uses its own mean 142.08638894870643 and standard deviation 29.748757848631012. Cropped silhouettes use [reconstructed normalization](results/cross_validation/final_training/provenance/sils_cropped/manifest_identity.json) from the development frame set.

[Error analysis](results/cross_validation/test_evaluation/) covers angle bins, cameras, exercises, subjects, trajectories and the largest errors. [Movement analysis](results/final_test/movement_descriptors/) compares range of motion, mean and peak angular speed, mean absolute acceleration as a smoothness proxy, and Pearson correlation. The four-way comparison uses 350 continuous common sequences, raw and Savitzky–Golay smoothed (11 frames, polynomial order 3) at 30 fps. See the [artifact guide](results/cross_validation/README.md) for paths and coverage.

#### Evaluation on self-recorded videos

We recorded our own exercise videos from two viewpoints at once and ran a SILS checkpoint on them without retraining ([cross-view notebook](notebooks/cross_view_evaluation.ipynb)). For some unseen exercises the predicted angle differed between the two cameras, which shows the limits of cross-view generalisation.

### Physiotherapist Score Prediction

The score pipeline uses out-of-fold angle predictions for the 21 development participants and final angle predictions for the six held-out participants. The notebook reads repetition boundaries and physiotherapist scores from `ucophyrehab2_data.jsonl`. It fuses angle predictions with a per-frame median across available cameras and also evaluates camera-specific features. Within each annotated repetition, it applies Savitzky–Golay smoothing to contiguous stretches and extracts range of motion, velocity, a smoothness proxy based on mean absolute acceleration, and duration.

The score models use ridge regression to predict deviations from an exercise-specific mean and logistic regression to classify problematic repetitions (scores ≤ 3). Leave-one-subject-out validation on the development participants compares a training-median baseline, an exercise-only baseline, and movement feature sets with and without timing.

#### Physiotherapist score prediction results

The primary **movement + timing** feature set combines fused movement descriptors with repetition duration and recording-relative features. We use Ridge Regression (α = 50) and balanced Logistic Regression (C = 0.05). The common cohort includes 1,481 development and 356 test repetitions. Of the test repetitions, 27 had scores ≤ 3. MAE and RMSE are in score points on a 1–5 scale.

| Representation or baseline | MAE | RMSE | Spearman ρ | Within-recording ρ | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Training median | 0.5337 | 0.7306 | — | — | — | — |
| Exercise only | 0.5550 | 0.6148 | 0.1713 | — | 0.7120 | 0.1611 |
| SILS | 0.5408 | 0.6119 | 0.1745 | 0.0461 | 0.7039 | 0.1972 |
| Semantic segmentation | 0.5311 | 0.6220 | 0.2008 | 0.0296 | 0.6652 | 0.1518 |
| GMFlow | 0.6137 | 0.8697 | 0.3287 | −0.0021 | 0.6805 | 0.1942 |
| Cropped silhouettes | 0.5307 | 0.6066 | 0.2358 | 0.0571 | 0.6528 | 0.1701 |
| TV-L1 | 0.5389 | 0.6212 | 0.1569 | 0.0758 | 0.6759 | 0.2024 |

Cropped silhouettes reduced MAE by 0.0030 points relative to the training median. Exercise only had the highest ROC-AUC. TV-L1 achieved the highest average precision (AP), SILS the second highest. No representation beats the exercise-only baseline on ROC-AUC or the training median clearly on MAE, so the movement descriptors do not yet explain the physiotherapist's score. The small held-out cohort limits interpretation of these differences. TV-L1 was scored in its own [notebook](notebooks/physio_score_tvl1_only.ipynb) with the same cohort ([outputs](results/physio_score/of_tvl1/)).

[LOSO](results/physio_score/train_loso_metrics.csv) and [test](results/physio_score/test_metrics.csv) tables include movement alone and each camera + timing. Within-recording ρ averages defined subject–exercise correlations using raw regression outputs. The exported score predictions are clipped to [1, 5]. Relative descriptors use full recordings. This is an offline evaluation with annotated repetition boundaries. [Score notebook](notebooks/physio_score_four_modalities.ipynb) · [Outputs](results/physio_score/)

#### Experiment completion status

| Representation | CV and OOF | Final training and test | Score evaluation |
|---|---|---|---|
| SILS | 5/5 | Complete | Complete |
| Semantic segmentation | 5/5 | Complete | Complete |
| GMFlow | 5/5 | Complete | Complete |
| Cropped silhouettes | 5/5 | Complete | Complete |
| TV-L1 | 5/5 | Complete | Complete |

### Geometric algorithm in detail

#### Keypoints against motion capture

The motion-capture joints were projected into every camera (the projection of each participant and camera is fitted from 2D–3D correspondences, for each joint using the other joints only). Median distance to the projected joint on the training participants, 1280 × 720 frames:

| Joint | Mask keypoint | YOLO keypoint | Corrected mask point |
|---|---:|---:|---:|
| Hip | 28.0 px | 23.4 px | 17.9 px |
| Knee | 18.9 px | 20.6 px | |
| Ankle | 16.6 px | 28.5 px | |
| Shoulder | 20.0 px | 21.6 px | 13.1 px |
| Elbow | 16.1 px | 17.3 px | |
| Wrist | 19.4 px | 21.6 px | |

The hip and shoulder are corrected with one offset learned on the training participants (`PROXIMAL_OFFSET` in `config.py`); on the test participants the median error falls from 30 to 20 px for the hip and from 19 to 13 px for the shoulder. The pretrained YOLO finds a lying body in only 15–33% of the frames of exercises 03, 04, 07 and 08; the fine-tuned model finds the joints in all of them, with a median distance of 8–9 px on the test participants.

#### ROM by exercise and its reliability

For exercises with a large ROM (about 70–100°) the error is 1–6% of the movement. For exercises with a small ROM (03, 07, 11, 12, 15, 16, about 10°) the error is only a few degrees, but that is 20–45% of the movement, so `fused_summary.csv` gives a reliability level for every recording, computed without motion capture: `high` when the spread of the five camera ROMs is at most 0.25 of their median, `medium` up to 0.5 and `low` above. On the training participants (leave-one-participant-out) a large error (above both 5° and 20% of the motion-capture ROM) occurs in 2% of the `high`, 24% of the `medium` and 36% of the `low` recordings.

#### Trunk stability

The dataset has no trunk labels, so the reference is the hip (leg exercises) or shoulder (arm exercises) of motion capture moving more than 5 cm from its position at 3.5–4.5 s. The earlier torso-tilt rule was close to chance against this reference (AUC 0.65). The final rule uses the shift of the torso and head masks, for at least 1 s, as the median of five cameras:

| Test participants (6) | AUC | Balanced accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| Earlier: tilt change > 10°, per camera | 0.65 | 0.53 | 0.16 | 0.21 |
| Shift > 0.05 for at least 1 s, median of 5 cameras (final) | 0.83 | 0.76 | 0.34 | 0.70 |

#### Repetition counting

Most recordings have 4 repetitions, but exercises 12 and 16 have 5 to 24 fast repetitions of about one second each, which the earlier counter (fixed minimum cycle of 2 s) missed. On the test participants the exact count rises from 68% to 83.5% and within ±1 from 92% to 94.5%. Exercises 12 and 16 remain the hardest. Some recordings have a repetition that was performed but not scored, which shows up as a +1 error.

### Visual examples

Previous geometric algorithm (left, one camera) and the final one with YOLO and five-camera fusion (right), on two test recordings. The plot at the bottom shows the whole recording against motion capture.

<p align="center">
  <img src="results/geometric_algorithm_results/examples_gifs/20_04_cam2_before_after.gif" width="49%" />
  <img src="results/geometric_algorithm_results/examples_gifs/20_13_cam1_before_after.gif" width="49%" />
</p>

*Test participant 20, exercise 04 (knee, lying) and exercise 13 (elbow, seated). Frames: UCOPhyRehab++, CC BY 4.0.*

## Web demo

The web demo (`rehab_demo/`, FastAPI) shows the whole system: all 432 dataset recordings with five synchronised cameras, the skeleton and every angle and repetition, plus analysis of your own video: it recognises the exercise, measures the joint and finds every repetition. For your own video it accepts 1–5 segmentation videos, or an ordinary RGB video turned into masks by YOLO (fast) or DensePose (accurate, Docker image only).

The dataset videos, precomputed results and network weights are too large for this repository; they are kept in a private Hugging Face Space, and the demo is run locally as shown below.

Run it locally from the project root:

```bash
cd rehab_demo
pip install -r requirements.txt
uvicorn app:app --port 7860
```

Then open http://localhost:7860. Without the files from the Space the dataset tab is empty, and your own video is analysed by the geometric algorithm only (YOLO weights download automatically). The DensePose mode needs the Docker image: `docker build -t rehab-demo rehab_demo` and `docker run -p 7860:7860 rehab-demo`.

## Streamlit application

We developed a Streamlit application to demonstrate the trained models and analyse rehabilitation exercises.

The application allows users to upload preprocessed SILS or Semantic Segmentation videos, select a trained model, predict joint angles, visualise movement trajectories, compare predictions with Ground Truth when available, calculate movement descriptors, and export results as CSV files.

The application currently supports uploaded preprocessed MP4 videos rather than raw camera footage or real-time camera input.

These earlier demos illustrate the interface and may show predictions from previous weights. See the [MP4 and GIF files](rehab_site/demo/).

![Silhouette demo](rehab_site/demo/demo1.gif)

![Semantic Segmentation Demo](rehab_site/demo/demo2.gif)

## Installation

### Clone the repository

```bash
git clone https://github.com/spereima/rehabilitation-project.git
cd rehabilitation-project
```

### Create the environment

**Option A — Conda (reference setup)**

```bash
conda env create -f requirements.yaml
conda activate ucophyrehab2
```

**Option B — pip**

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# On Windows PowerShell, use .venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
```

### Download trained models

The final model checkpoints, score models and OOF predictions are stored using Git Large File Storage (Git LFS).

Install Git LFS if it is not already available, then run:

```bash
git lfs install
git lfs pull
```

This downloads the trained model weights required for inference.

### Run the Streamlit application

The project includes a Streamlit application for joint-angle prediction and rehabilitation exercise analysis.

Install the application dependencies:

```bash
pip install -r rehab_site/requirements.txt
```

Launch the application from the project root:

```bash
python -m streamlit run rehab_site/app.py
```

The application supports uploading preprocessed SILS and Semantic Segmentation MP4 videos, selecting a trained model, visualising predicted joint angles, comparing predictions with Ground Truth when available, analysing movement characteristics, and exporting results.

## Reproduce the key result

After installing `requirements.txt`, one command recomputes the final row of the ablation table (combined angle on the 6 test participants) from the saved per-frame angles:

```bash
python src/geometric_algorithm/final_result.py
```

Expected output:

```text
test participants: 6, recordings: 88, frames: 69835, repetitions: 390
    angle  frame_mae_deg  rep_rom_mae_deg
geometric           6.23             4.10
  network           6.45             4.54
 combined           6.09             3.56
```

It reads [`results/final_test/combined_angle/`](results/final_test/combined_angle/): `frames.csv` (motion-capture, geometric and network angle of every frame), `repetitions.csv` (annotated repetitions of these recordings) and `weights.json` (the combination weight of every exercise, fitted on the training participants). The script has no random steps.

## Data preparation and model experiments

We adapted the original UCOPhyRehab++ pipeline for participant-based cross-validation, final model training, and evaluation across multiple camera viewpoints.

### 1. Dataset preparation

We used preprocessed SILS and Semantic Segmentation frames from `dataset_check_frames_small.zip` and reference joint-angle annotations from `dataset_3d_with_angles.json`.

The data was organised into participant-disjoint development and test sets, with 21 participants used for cross-validation and final training and 6 reserved for independent evaluation.

### 2. Five-fold cross-validation

The [cross-validation notebook](notebooks/cross_validation_sils_segm.ipynb) contains the five participant-based folds, their execution settings and run configuration. Use its CV section for the five folds. Each fold ran for up to 10 epochs. The validation results informed the final training configuration.

### 3. Final training and evaluation

The [final notebook](notebooks/final_training_sils_semantic_full.ipynb) records the Hydra overrides, manifest checks, three-epoch training, held-out evaluation and movement descriptor analysis for `ucophyrehab_final_full_dataset_v1`. The [provenance directory](results/cross_validation/final_training/provenance/) maps the run's Drive inputs to the repository. Use the notebook's run-specific settings to reproduce the published results.

For cropped silhouettes use the [combined notebook](notebooks/cross_validation_gmflow_opticalflow_cropped_sils_oof.ipynb). Skip the manual TV-L1 fold 5 recovery cell during normal execution. The [GMFlow notebook](notebooks/cross_validation_gmflow_only_oof_final.ipynb) contains the dedicated CV, OOF and final run. Both use `dataset_check_frames_small_additional.zip`. Keep original Drive paths and use an isolated copy for training because the notebooks write results. TV-L1 has its own [training](notebooks/final_training_tvl1_only.ipynb) and [scoring](notebooks/physio_score_tvl1_only.ipynb) notebooks.

The [four-way score notebook](notebooks/physio_score_four_modalities.ipynb) requires the original angle caches, checkpoint stamps, splits and annotations listed in the artifact guide. Use pandas 2.x for the notebook's writable NumPy views. It builds features, holds one development participant out at a time, then fits the primary models on the development cohort.

The `sample_experiment` wrappers in `scripts/` and the split-1 and split-2 configurations remain available for the UCOPhyRehab++ reference workflows.

### 4. Analyse saved predictions

The published [held-out predictions](results/cross_validation/test_evaluation/) support camera and sequence diagnostics without rerunning inference. Run from the repository root:

```bash
python scripts/verify_saved_results.py
python scripts/analyze_all_cameras.py
python -m src.analysis.error_analysis sils 0 4 cam1
```

The verifier reads the stored files without model inference. The two diagnostic commands analyse the original SILS and semantic segmentation runs. The published [movement descriptors](results/final_test/movement_descriptors/) were computed with the code and settings recorded in the final notebook.

### Running the geometric pipeline

The geometric algorithm runs separately from the Hydra-based models. It uses colour-coded semantic segmentation videos laid out as `<data>/<participant>/<exercise>/cam0.mp4` (and likewise for the other cameras). Set the paths with environment variables (or edit `src/geometric_algorithm/config.py`, which also holds `SUBJECTS`, `EXERCISES` and `CAMERAS`):

- `REHAB_DATA_DIR`: the segmentation videos;
- `REHAB_OUTPUT_DIR`: where results are written (`src/geometric_algorithm/results_all/` by default);
- `REHAB_GT_JSON`: `dataset_3d_with_angles.json`, needed only to fit or evaluate the correction.

```bash
pip install -r src/geometric_algorithm/requirements.txt
python src/geometric_algorithm/yolo_points.py
python src/geometric_algorithm/run.py
```

`yolo_points.py` is optional and best run on a GPU: it saves YOLO keypoints for every video (the pretrained `yolo11m-pose.pt` downloads automatically, the fine-tuned `models/yolo/yolo11m-pose-supine.pt` comes with `git lfs pull`). Without it `run.py` works with the mask keypoints only and the fused angle has no YOLO estimates. `run.py` writes per-video `frames.csv`, `summary.csv` and `diagnostics.csv`, and per recording the fused angle (`fused/`), `exercise_repetitions.csv`, `repetition_metrics.csv`, `repetition_summary.csv` and `exercise_trunk.csv`. `python src/geometric_algorithm/fit_correction.py --evaluate` fits the correction again and reports the error against motion capture; the parameters in `correction_params.json` belong to this 5-camera setup.

## Repository structure

```text
rehabilitation-project/
├── conf/                         # Hydra configurations of the learned models
├── data/README.md                # dataset licence, personal data and risks
├── docs/proposal/                # project proposal
├── img/
├── models/
│   ├── sils/
│   ├── sils_cropped/
│   ├── semantic_segmentation/
│   ├── of_gmflow/
│   ├── tvl1/
│   └── yolo/                     # YOLO11-pose fine-tuned for lying poses
├── notebooks/
├── rehab_demo/                   # web demo (FastAPI, Docker)
├── rehab_site/                   # Streamlit application
├── results/
│   ├── cross_validation/
│   ├── final_test/
│   │   ├── combined_angle/       # saved per-frame angles of the final result
│   │   └── movement_descriptors/
│   ├── physio_score/
│   └── geometric_algorithm_results/
├── scripts/
├── src/
│   ├── analysis/
│   ├── cli/
│   ├── data/
│   ├── geometric_algorithm/
│   ├── logging/
│   ├── loss/
│   ├── metric/
│   ├── models/
│   ├── normalization/
│   └── utils/
├── tests/
├── requirements.txt
├── requirements.yaml
├── requirements_mac.txt
├── resize_dataset.py
└── README.md
```

### Geometric algorithm

- `run.py`: runs the algorithm for the selected participants, exercises and cameras, then fuses the cameras and computes repetition metrics.
- `config.py`: paths and processing settings.
- `segmentation.py`: body-part masks from the segmentation colours.
- `keypoints.py`, `tracking.py`: joint positions and their tracking across frames.
- `geometry.py`: joint angles, including the hybrid angle.
- `movement.py`: active limb and side.
- `pipeline.py`, `results.py`: processing of one video and saving the results.
- `repetitions.py`: repetition period and count.
- `correction.py`, `fit_correction.py`, `correction_params.json`: per-camera correction and five-camera fusion.
- `rep_metrics.py`: duration, ROM, speed and smoothness of every repetition.
- `yolo_points.py`: optional YOLO11-pose keypoints.
- `final_result.py`: recomputes the final test result from saved angles.

### Performance optimisation

We optimised the geometric algorithm by improving colour-based segmentation, processing only the region containing the person, reducing repeated calculations and improving parallel processing. In our local performance tests, processing 480 videos took approximately 6 minutes with the optimised workflow, compared with more than 8 hours for an earlier implementation. This is a machine- and configuration-specific comparison, not a general benchmark.

## Reproducibility

- **One command:** `python src/geometric_algorithm/final_result.py` reproduces the final test result from saved per-frame angles (see above).
- **Participant separation:** the 6 test participants were kept out of all model selection, tuning and cross-validation, and were run once for every final variant.
- **Random seeds:** the learned models use `seed: 42` (`conf/training/base.yaml`); the geometric algorithm and `final_result.py` have no random steps.
- **Configuration:** Hydra settings for the learned models; geometric thresholds in `src/geometric_algorithm/config.py`; fitted parameters in `correction_params.json` and `results/final_test/combined_angle/weights.json`.
- **Environment:** `requirements.txt` (pip), `requirements.yaml` (conda), separate requirements for the geometric algorithm, the web demo and the Streamlit application.
- **Data provenance:** the dataset version, participant split, checksums and missing sequences of the learned models are in [`results/cross_validation/final_training/provenance/`](results/cross_validation/final_training/provenance/).

## Limitations and next steps

- Small movements are hardest: in exercises with a ROM of 7–16°, an error of 2–9° is 20–41% of the movement (4–9% for movements of 55–98°). The reliability level flags such recordings.
- The angle correction and the fusion weights are fitted for this 5-camera room; a new setup needs a new fit.
- The trunk check raises many false alarms (precision 0.34, recall 0.70): a screening signal, not a clinical measure. Its reference is indirect (hip or shoulder displacement in motion capture).
- No video measure explains the physiotherapist's score of a repetition (|ρ| ≤ 0.09 within a recording for every representation), so we do not predict exercise quality yet.
- Only the 16 exercises of the dataset. Ordinary RGB video works through DensePose but is experimental: accuracy depends strongly on the camera angle.
- The test set is small: 6 participants, all healthy adults, not patients.
- A 2D camera view may not capture out-of-plane movement or compensation correctly.
- Models may overfit to visually similar frames; subject-wise validation and camera-specific comparisons are important.
- The models predict only one angle per frame instead of separate angles for different joints, which can make both joint-angle prediction and detailed movement analysis inaccurate for some exercises.
- The models may give different angle predictions depending on the camera viewpoint (additional evaluation on self-recorded videos showed inconsistent predictions between cameras for some unseen exercises).

Next steps:

1. Validate the repetition metrics and the trunk check with physiotherapists and with patients.
2. Train TV-L1 for the full three epochs and use cropped silhouettes in the combined angle.
3. Improve physiotherapist score prediction by exploring additional movement characteristics and validating the results with physiotherapists.
4. Run the same score-prediction experiment with ground-truth angles to assess the role of angle-prediction error.
5. Analyse a live camera stream instead of uploaded videos, and fit the correction for other camera setups.

## AI usage

- **Tools.** Daryna Prytula used Claude (Anthropic) through Claude Code. Sofiia Pereima used AI assistants for coding help and for structuring documentation.
- **What for.**
  - Code generation and refactoring: speeding up the geometric algorithm, the improvements after the midterm (hybrid angle, correction, fusion, repetitions, trunk, YOLO fine-tuning, recognition, combined angle), experiment and evaluation scripts, and the web demo.
  - Literature search: finding standard measures and references (for example SPARC for smoothness) and checking the details of the datasets.
  - Writing text: drafting and editing this README, the data description and the poster texts.
  - Generating data: none. No synthetic data was used; the labels for fine-tuning YOLO come from motion-capture joints projected into the cameras, not from an AI model.
- **How the results were checked.** Every parameter and design choice was made on the 21 training participants with held-out participants, and the 6 test participants were run once for each final variant. Every number in this README was recomputed from saved per-frame result files by a script, and the key number can be reproduced with one command. The code was run from a fresh clone of the repository. We read and tested the generated code, compared every angle with motion capture and rejected changes that did not improve the training results.

## Contribution statement

- **Daryna Prytula (50%)**: geometric algorithm (active limb and side, hybrid angle, correction, five-camera fusion), YOLO fine-tuning for lying poses, repetition counter, boundaries and metrics, trunk stability, ROM reliability, exercise recognition, combined angle, single-camera and RGB modes, evaluation on REHAB24-6, web demo.
- **Sofiia Pereima (50%)**: data and environment preparation, adaptation of the UCOPhyRehab++ code, training ResNet-18 on full and cropped silhouettes, semantic segmentation, GMFlow and TV-L1 optical flow, 5-fold cross-validation, test evaluation of the network, movement descriptors, analysis of the physiotherapist's score, Streamlit application.
- **Together**: problem framing and proposal, interpretation of the results, poster and presentation.

Both team members agree with this split of the contribution.

## Weekly team progress (October 2026)

| Week | Daryna: Geometric algorithm | Sofia: Learning-based models |
|---|---|---|
| **Week 1 (Oct 1–7)** | Developed initial joint detection and angle calculation. Tested different camera views and identified issues with moving leg detection. | Prepared silhouette and semantic segmentation data. Configured models and started initial experiments. |
| **Week 2 (Oct 8–14)** | Improved moving limb detection, added mirrored exercise support and trunk stability analysis. Implemented CSV outputs and diagnostics. | Trained initial models using a participant-based train/validation/test split (21/3/3). Evaluated initial training and validation results. |
| **Week 3 (Oct 15–21)** | Extended the algorithm to arm exercises. Experimented with repetition counting and smoothness, and separated the geometric pipeline into modules. | Continued model training and analysed performance across SILS and Semantic Segmentation representations. Compared prediction errors and training results. |
| **Week 4 (Oct 22–25)** | Tested more exercises, participants and cameras. Optimised processing from over 8 hours to around 6 minutes for 480 videos. Checked output equivalence on selected videos and prepared visualisation tools. | Identified overfitting in the initial models and switched to participant-based 5-fold cross-validation. Completed cross-validation, trained and evaluated final models, analysed movement descriptors, and developed a Streamlit application for joint-angle prediction. |

## License and citation

This project uses the UCOPhyRehab++ dataset and builds on the original research by Aguilar-Ortega et al. (2026). The dataset and original code remain subject to their respective licensing terms.

If you use this project or its dataset, please cite the original publication:

```bibtex
@article{AguilarOrtega2026,
  author  = {Aguilar-Ortega, Rafael and Zafra-Palma, Jorge and Mu{\~n}oz-Salinas, Rafael and Marin-Jimenez, Manuel J.},
  title   = {UCOPhyRehab++: A multi-modal and multi-view dataset for human rehabilitation analysis},
  journal = {Scientific Data},
  year    = {2026},
  doi     = {10.1038/s41597-026-07362-5},
  url     = {https://doi.org/10.1038/s41597-026-07362-5}
}
```

Other datasets and tools used:

- REHAB24-6 (Černek, Sedmidubsky and Budikova, SISAP 2024, [doi:10.5281/zenodo.13305826](https://doi.org/10.5281/zenodo.13305826), CC BY-NC 4.0): used only to evaluate the RGB mode; not redistributed.
- Ultralytics YOLO11-pose (AGPL-3.0): pretrained keypoint model; our fine-tuned weights in `models/yolo/` are derived from it.
- DensePose with Detectron2 (Apache 2.0): RGB-to-mask conversion in the web demo.
- ResNet-18 (He et al., CVPR 2016), scikit-learn random forest and the SPARC smoothness measure (Balasubramanian et al., J. NeuroEng. Rehabil. 2015).
