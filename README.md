# Rehabilitation Exercise Analysis with UCOPhyRehab++

A computer vision project for analysing rehabilitation exercises from multiple camera views. We investigate two complementary approaches: learning-based joint-angle prediction from visual representations and geometry-based movement analysis using segmented body regions.

Built on the [UCOPhyRehab++](https://github.com/AVAuco/ucophyrehabpp) dataset and its reference experiment pipeline.

## Team

| Member | Main responsibility |
|---|---|
| Daryna Prytula | Geometric movement analysis, active-limb detection, joint-angle estimation, movement diagnostics, exploratory repetition analysis, visualisation |
| Sofiia Pereima | Model training, evaluation, and comparison of joint-angle prediction and repetition-level physiotherapist scores |

## Problem and motivation

Rehabilitation has become an essential part of life for many Ukrainians. Performing prescribed exercises correctly is an important part of recovery: it can help reduce the risk of injury, avoid unnecessary physical strain and improve the effectiveness of rehabilitation.

Exercise quality is usually assessed by a physiotherapist. However, continuous professional supervision is not always possible, especially when patients complete part of their rehabilitation independently. Modern computer vision and movement-analysis methods offer a way to process video recordings automatically and examine human movement and exercise technique.

In this project, we investigate how accurately rehabilitation exercises can be analysed using different visual representations of movement. Our original proposal envisaged a system that takes an exercise recording as input and predicts an exercise-quality score. As a step towards that broader goal, the current work studies joint-angle prediction and repetition-level score estimation alongside geometry-based analysis of active limbs, joint angles, range of motion and trunk stability. We have also experimented with repetition counting and smoothness, but these are not part of the current geometric output.

Our main motivation is to contribute to addressing a problem that matters to many people, with the potential to make rehabilitation easier for patients and support the work of physiotherapists. The project also gives us an opportunity to investigate the capabilities and limitations of modern artificial intelligence and computer vision methods for analysing human movement.

## Dataset

We work with UCOPhyRehab++, a multi-view and multi-modal dataset for rehabilitation exercise analysis. The dataset used in our project contains:

- 27 participants (IDs `0`–`26`);
- 16 exercises (`01`–`16`);
- 5 camera viewpoints (`cam0`–`cam4`);
- recordings at 30 FPS;
- visual representations including silhouettes, semantic segmentation, and optical-flow modalities in the original dataset.

The full nominal participant–exercise–camera combination count is 27 × 16 × 5 = 2,160.

Our geometric pipeline primarily uses semantic segmentation videos. We train a separate angle regressor for each visual representation.

**Data source:** [UCOPhyRehab++ on Zenodo](https://doi.org/10.5281/zenodo.17935736). The dataset is not included in this repository; follow the dataset's own access and licence terms.

### Visual representations

The dataset includes several visual representations of rehabilitation exercises, including full silhouettes (`sils`), semantic segmentation (`semantic_segmentation`), cropped silhouettes (`sils_cropped`), GMFlow optical flow (`of_gmflow`) and TV-L1 optical flow (`of_tvl1`).

![UCOPhyRehab++ visual representations](img/modalities_sample.png)

*Examples of the different visual representations available in UCOPhyRehab++.*

## Approach

```mermaid
flowchart TD
    A["UCOPhyRehab++ recordings"] --> B["Visual representations"]
    B --> C["Learning-based angle prediction — Sofiia"]
    B --> D["Geometric movement analysis — Daryna"]
    C --> E["Angle-prediction evaluation"]
    D --> F["Active limbs, keypoints and joint angles"]
    F --> G["Range of motion, trunk stability and diagnostics"]
    E --> H["Results and comparison"]
    G --> H
    H --> I["CSV results and visual inspection"]
```

### 1. Learning-based angle prediction

Each ResNet18 regressor predicts one reference joint angle per frame. We use all five cameras and split by participant, keeping every recording of a person in the same partition. Five validation folds of sizes 5, 4, 4, 4 and 4 cover 21 development participants. Each out-of-fold (OOF) prediction comes from a model trained without the participant in that frame. The [split files](results/cross_validation/splits/) also reserve participants **0, 3, 7, 8, 20 and 23** for independent testing.

After cross-validation we trained a separate final model per representation on all 21 development participants for three epochs. We use its held-out predictions for angle evaluation and downstream score testing. The development score features use only OOF predictions.

### 2. Geometric movement analysis

Unlike the learned predictor, this pipeline processes the colours/regions in semantic segmentation frames and applies geometric and temporal rules.

The main processing stages are:

1. Read segmentation frames and identify relevant body regions (for example, thigh, shin and foot for leg exercises).
2. Detect the moving limb or limbs using changes across frames, rather than assuming a fixed left/right side. Handle exercises in which one or two limbs move.
3. Estimate keypoints from the detected regions and their geometry.
4. Compute the main joint angles and measure changes across time. The relevant joints depend on the exercise.
5. Calculate range of motion (ROM) from smoothed joint-angle trajectories and assess changes in trunk orientation.
6. Export per-frame and per-video CSV results, including coverage measures and diagnostic information. Visualisations can be generated locally to review the results.

We tested mirrored movements, cases where both limbs are active, missing segment detections and sudden jumps in estimated angles. Movement detection uses a time window beginning 3.5 seconds into the video, reducing the influence of initial setup movements. The configuration file is the source of truth for the settings used in a new run.

Limitation: angles inferred from a 2D view are not automatically equivalent to 3D joint angles. Occlusion, camera perspective and imperfect segmentation can affect the measurements. Consequently, geometric output should not be compared to 3D references as if it were an identical measurement without describing the projection assumptions.

## Evaluation

We evaluate the two components separately, because they produce different outputs and have different ground-truth requirements.

| Component | Measure | Interpretation |
|---|---|---|
| Learned angle predictor | MAE (degrees) | Error against the target angle labels used by the reference pipeline |
| Learned angle predictor |	RMSE (degrees) |	Root mean squared error against reference joint angles
| Learned angle predictor | Cross-validation mean ± standard deviation | Performance variation across participant-based folds |
| Geometric pipeline | Limb-detection / joint-angle coverage | Fraction of frames in which the required outputs were obtained |
| Geometric pipeline | Missed detections and angle discontinuities | Diagnostic indicators of geometric robustness |
| Geometric pipeline | Range of motion (ROM) | 95th–5th percentile range of smoothed joint angles, reported in degrees |
| Geometric pipeline | Trunk-angle changes | Descriptive stability signal, dependent on viewpoint and chosen thresholds |

We use CSV summaries and visualisations of videos and individual frames to identify problems across different exercises, participants and camera angles. However, finding a keypoint does not always mean its position is correct. To evaluate the accuracy of our geometric algorithm, we plan to manually annotate a small set of frames with joint positions for comparison. Independently labelled repetition boundaries would also be needed before repetition counting could be reported as a validated feature.

## Results

#### Learning-based angle prediction

##### Cross-validation results

| Representation | Folds | CV MAE (°) | CV RMSE (°) | OOF frames | Pooled MAE (°) | Pooled RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|
| SILS | 5 | 7.4828 | 7.7508 | 1,099,290 | 7.4979 | 10.6547 |
| Semantic segmentation | 5 | 7.0768 | 7.3066 | 1,099,290 | 7.1926 | 10.0085 |
| GMFlow | 5 | 13.0876 | 19.3944 | 1,097,164 | 13.1300 | 19.4104 |
| Cropped silhouettes | 5 | 6.8270 | 9.5218 | 1,094,213 | 6.8551 | 9.5602 |

CV columns average the five **saved checkpoint** validation rows. Logged RMSE aggregation differs across training versions. Pooled OOF RMSE uses a single frame-level calculation across all five folds. Coverage varies by representation.

[Epoch metrics](results/cross_validation/epoch_metrics.csv) use the last training entry for each validated epoch after a restart. [Fold details](results/cross_validation/best_logged_validation_by_fold.csv) separate the lowest logged MAE from the saved checkpoint. The checkpoint rule requires an MAE decrease greater than 0.01° (patience 3). The [OOF audit](results/cross_validation/oof_by_fold.csv) lists frame counts and CSV hashes.

##### Final joint angle prediction results

| Representation | Test frames | MAE (°) | RMSE (°) | Common MAE (°) | Common RMSE (°) |
|---|---:|---:|---:|---:|---:|
| SILS | 349,110 | 7.6497 | 10.7615 | 7.6504 | 10.7622 |
| Semantic segmentation | 349,110 | 7.2117 | 9.8924 | 7.2128 | 9.8938 |
| GMFlow | 348,680 | 42.7104 | 51.6114 | 42.7104 | 51.6114 |
| Cropped silhouettes | 349,110 | 6.9306 | 9.4884 | 6.9306 | 9.4882 |

The [full test](results/cross_validation/test_evaluation/final_comparison.csv) weights every available frame equally. The [common test](results/cross_validation/test_evaluation/common_frame_comparison.csv) uses the intersection of 348,680 numeric subject, exercise, camera and frame keys. Cropped silhouettes had the lowest error on both sets.

SILS and semantic segmentation use the retrained `ucophyrehab_final_full_dataset_v1` models. Their original normalization files both record mean 142.070242999122 and standard deviation 29.759031245682298. GMFlow uses its own mean 142.08638894870643 and standard deviation 29.748757848631012. Cropped silhouettes use [reconstructed normalization](results/cross_validation/final_training/provenance/sils_cropped/manifest_identity.json) from the development frame set.

[Error analysis](results/cross_validation/test_evaluation/) covers angle bins, cameras, exercises, subjects, trajectories and the largest errors. [Movement analysis](results/final_test/movement_descriptors/) compares range of motion, mean and peak angular speed, mean absolute acceleration as a smoothness proxy, and Pearson correlation. The four-way comparison uses 350 continuous common sequences, raw and Savitzky–Golay smoothed (11 frames, polynomial order 3) at 30 fps. See the [artifact guide](results/cross_validation/README.md) for paths and coverage.

##### Evaluation on self-recorded videos

The [cross-view notebook](notebooks/cross_view_evaluation.ipynb) is set up to evaluate the current SILS checkpoint on paired recordings from two viewpoints. Evaluation with the current model is pending.

#### Physiotherapist Score Prediction

The score pipeline uses out-of-fold angle predictions for the 21 development participants and final angle predictions for the six held-out participants. The notebook reads repetition boundaries and physiotherapist scores from `ucophyrehab2_data.jsonl`. It fuses angle predictions with a per-frame median across available cameras and also evaluates camera-specific features. Within each annotated repetition, it applies Savitzky–Golay smoothing to contiguous stretches and extracts range of motion, velocity, a smoothness proxy based on mean absolute acceleration, and duration.

The score models use ridge regression to predict deviations from an exercise-specific mean and logistic regression to classify problematic repetitions (scores ≤ 3). Leave-one-subject-out validation on the development participants compares a training-median baseline, an exercise-only baseline, and movement feature sets with and without timing.

##### Physiotherapist score prediction results

The primary **movement + timing** feature set combines fused movement descriptors with repetition duration and recording-relative features. We use Ridge Regression (α = 50) and balanced Logistic Regression (C = 0.05). The common cohort includes 1,481 development and 356 test repetitions. Of the test repetitions, 27 had scores ≤ 3. MAE and RMSE are in score points on a 1–5 scale.

| Representation or baseline | MAE | RMSE | Spearman ρ | Within-recording ρ | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Training median | 0.5337 | 0.7306 | — | — | — | — |
| Exercise only | 0.5550 | 0.6148 | 0.1713 | — | 0.7120 | 0.1611 |
| SILS | 0.5408 | 0.6119 | 0.1745 | 0.0461 | 0.7039 | 0.1972 |
| Semantic segmentation | 0.5311 | 0.6220 | 0.2008 | 0.0296 | 0.6652 | 0.1518 |
| GMFlow | 0.6137 | 0.8697 | 0.3287 | −0.0021 | 0.6805 | 0.1942 |
| Cropped silhouettes | 0.5307 | 0.6066 | 0.2358 | 0.0571 | 0.6528 | 0.1701 |

Cropped silhouettes reduced MAE by 0.0030 points relative to the training median. Exercise only had the highest ROC-AUC. SILS achieved the highest average precision (AP). The small held-out cohort limits interpretation of these differences.

[LOSO](results/physio_score/train_loso_metrics.csv) and [test](results/physio_score/test_metrics.csv) tables include movement alone and each camera + timing. Within-recording ρ averages defined subject–exercise correlations using raw regression outputs. The exported score predictions are clipped to [1, 5]. Relative descriptors use full recordings. This is an offline evaluation with annotated repetition boundaries. [Score notebook](notebooks/physio_score_four_modalities.ipynb) · [Outputs](results/physio_score/)

##### Experiment completion status

| Representation | CV and OOF | Final training and test | Score evaluation |
|---|---|---|---|
| SILS | 5/5 | Complete | Complete |
| Semantic segmentation | 5/5 | Complete | Complete |
| GMFlow | 5/5 | Complete | Complete |
| Cropped silhouettes | 5/5 | Complete | Complete |
| TV-L1 | In progress | Pending verification | Excluded |

After TV-L1 completes, verify fold 5 and any manual stop, audit its predictions, then rebuild the common cohort for all five representations before comparing scores.

#### Geometric movement analysis

We evaluated the geometric algorithm on all 27 participants, covering 16 rehabilitation exercises and five camera viewpoints, for a total of 2,160 videos.

The evaluation focused on active-limb detection, joint-angle estimation, range of motion (ROM), trunk stability and movement diagnostics. We analysed the results across exercises, participants and camera views to identify cases where the algorithm still has difficulties detecting body parts and tracking movement.

| Measure | Result |
|---|---:|
| Mean coverage of selected-limb geometry | 77.85% |
| Mean trunk-orientation coverage | 99.20% |
| Mean proportion of stable trunk frames among frames with a known status, averaged across videos | 84.82% |

These results are descriptive metrics calculated from `video_summary.csv`, with each video contributing equally. Coverage indicates how often the algorithm produces measurements, but does not confirm the accuracy of the estimated keypoints or joint angles. Trunk stability is assessed using a predefined threshold and depends on the camera viewpoint, so it should not be interpreted as a clinical assessment.

The algorithm also calculates joint-level ROM and detects sudden changes in estimated angles. We experimented with repetition counting and movement smoothness analysis, but these features still need improvement and validation before being included in the final implementation.

Detailed evaluation results are available in [`results/geometric_algorithm_results/all_summary.csv`](results/geometric_algorithm_results/all_summary.csv). We also hope to create a small dataset of manually annotated keypoints to evaluate the accuracy of the geometric algorithm, if possible.

## Geometric Movement Analysis — Visual Examples

Examples of active limb detection, joint angle estimation, and trunk stability analysis.

<p align="center">
  <img src="results/geometric_algorithm_results/examples_gifs/24_14_cam2_preview.gif" width="45%" />
  <img src="results/geometric_algorithm_results/examples_gifs/20_01_cam1_preview.gif" width="45%" />
</p>

#### Interactive application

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


## Data preparation and model experiments

We adapted the original UCOPhyRehab++ pipeline for participant-based cross-validation, final model training, and evaluation across multiple camera viewpoints.

### 1. Dataset preparation

We used preprocessed SILS and Semantic Segmentation frames from `dataset_check_frames_small.zip` and reference joint-angle annotations from `dataset_3d_with_angles.json`.

The data was organised into participant-disjoint development and test sets, with 21 participants used for cross-validation and final training and 6 reserved for independent evaluation.

### 2. Five-fold cross-validation

The [cross-validation notebook](notebooks/cross_validation_sils_segm.ipynb) contains the five participant-based folds, their execution settings and run configuration. Use its CV section for the five folds. Each fold ran for up to 10 epochs. The validation results informed the final training configuration.

### 3. Final training and evaluation

The [final notebook](notebooks/final_training_sils_semantic_full.ipynb) records the Hydra overrides, manifest checks, three-epoch training, held-out evaluation and movement descriptor analysis for `ucophyrehab_final_full_dataset_v1`. The [provenance directory](results/cross_validation/final_training/provenance/) maps the run's Drive inputs to the repository. Use the notebook's run-specific settings to reproduce the published results.

For cropped silhouettes use the [combined notebook](notebooks/cross_validation_gmflow_opticalflow_cropped_sils_oof.ipynb). Skip the manual TV-L1 fold 5 recovery cell during normal execution. The [GMFlow notebook](notebooks/cross_validation_gmflow_only_oof_final.ipynb) contains the dedicated CV, OOF and final run. Both use `dataset_check_frames_small_additional.zip`. Keep original Drive paths and use an isolated copy for training because the notebooks write results. TV-L1 [training](notebooks/final_training_tvl1_only.ipynb) and [scoring](notebooks/physio_score_tvl1_only.ipynb) are work in progress.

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

The geometric algorithm runs separately from the Hydra-based models. It uses colour-coded semantic segmentation videos, not raw RGB footage. Set `BASE`, `OUTPUT`, `SUBJECTS`, `EXERCISES` and `CAMERAS` in `src/geometric_algorithm/config.py` for your local data before running it. The input layout is `BASE/<participant>/<exercise>/cam0.mp4` (and likewise for other cameras). Install the dependencies in `src/geometric_algorithm/requirements.txt` where applicable.

The algorithm saves per-frame and per-video CSV results, including measurements and diagnostics. Visualisations and annotated videos can also be generated locally, but the scripts used to create them are not included in the repository.

To run the algorithm from the project root, use:

```bash
python src/geometric_algorithm/run.py
```

## Repository structure

```text

rehabilitation-project/
├── conf/
│   ├── data/
│   ├── experiment/
│   ├── loss/
│   ├── model/
│   ├── training/
│   └── default.yaml
├── img/                          
├── models/
│   ├── yolo/
│   ├── of_gmflow/
│   ├── sils_cropped/
│   ├── sils/
│   └── semantic_segmentation/
├── notebooks/
│   ├── cross_validation_sils_segm.ipynb
│   ├── cross_view_evaluation.ipynb
│   ├── final_training_sils_semantic_full.ipynb
│   ├── cross_validation_gmflow_only_oof_final.ipynb
│   ├── cross_validation_gmflow_opticalflow_cropped_sils_oof.ipynb
│   ├── final_training_tvl1_only.ipynb
│   ├── physio_score_four_modalities.ipynb
│   └── physio_score_tvl1_only.ipynb
├── rehab_site/
│   ├── demo/
│   ├── app.py
│   └── requirements.txt
├── results/    
│   ├── cross_validation/
│   ├── final_test/
│   ├── physio_score/
│   └── geometric_algorithm_results/
│       ├── all_summary.csv
│       └── examples_gifs/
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
├── requirements.txt
├── requirements.yaml
├── requirements_mac.txt
├── resize_dataset.py
└── README.md
```
### Geometric algorithm

The geometric algorithm consists of several modules:

- `run.py`: runs the algorithm for selected participants, exercises and cameras.
- `config.py`: stores paths and processing settings.
- `segmentation.py`: extracts body-part masks from frames.
- `keypoints.py`: detects joint positions.
- `tracking.py`: tracks joints across frames.
- `geometry.py`: calculates joint angles.
- `movement.py`: identifies moving limbs.
- `repetitions.py`: experimental repetition-counting logic, not part of the final geometric run.
- `pipeline.py`: manages video processing.
- `results.py`: saves processing results.
- `smoothness.py`: experimental movement-smoothness calculations.

The algorithm saves per-video `frames.csv`, `summary.csv` and `diagnostics.csv`, as well as aggregate `video_summary.csv` and `missing_reasons.csv` in the configured local output directory (`src/geometric_algorithm/results_all/` by default). Published evaluation results are stored separately in `results/geometric_algorithm_results/`.

### Performance optimisation

We optimised the geometric algorithm by improving colour-based segmentation, processing only the region containing the person, reducing repeated calculations and improving parallel processing.

In our local performance tests, processing 480 videos took approximately 6 minutes with the optimised workflow, compared with more than 8 hours for an earlier implementation. This is a machine- and configuration-specific comparison, not a general benchmark. We checked that the optimised geometric calculations agreed with the earlier implementation on the videos used for equivalence testing; we have not established bit-for-bit identity across every possible input.

## Reproducibility

- **Participant separation:** Keep the held-out test participants separate from all model selection, tuning and cross-validation.
- **Configuration:** Preserve the Hydra settings for learned models and record geometry thresholds for each run.
- **Environment:** Record Python and library versions, hardware type and the git commit used for published results.
- **Data provenance:** Document the dataset version, modality, file manifest and any missing video paths.
- **Evaluation:** Report fold-level scores, not only one mean or one favourable run. Distinguish exploratory, validation and final test findings.
- **Outputs:** Save CSV metrics and illustrative plots/videos under documented paths.

## Limitations and next steps

- Models may overfit to visually similar frames; subject-wise validation and camera-specific comparisons are important.
- The models are trained and validated on a relatively small number of participants (21 for development and 6 for independent testing), which may limit generalisation to a broader population.
- The models predict only one angle per frame instead of separate angles for different joints, which can make both joint-angle prediction and detailed movement analysis inaccurate for some exercises.
- The models may give different angle predictions depending on the camera viewpoint (additional evaluation on self-recorded videos showed inconsistent predictions between cameras for some unseen exercises).
- Segmentation mistakes and occlusion affect geometric keypoints and angle estimates.
- The geometric pipeline needs manually annotated 2D joint locations and exercise-specific movement labels to establish accuracy beyond detection coverage.
- A 2D camera view may not capture out-of-plane movement or compensation correctly.
- Generalisation to newly recorded videos requires consistent camera setup and external testing.

Next steps
1. Check the accuracy of the geometric algorithm using manually labelled keypoints.
2. Improve the geometric algorithm's performance on exercises where it still has problems.
3. Finish TV-L1 and compare all five representations on shared frames and repetitions.
4. Try to combine the geometric algorithm and the machine learning models into one system. This would allow us to combine joint-angle prediction with active-limb detection, movement tracking and trunk stability analysis. We also want to see whether combining both approaches can improve accuracy and reliability.
5. Develop a real-time rehabilitation exercise analysis platform that uses a camera to track movements and give users feedback on how they perform exercises, without having to upload videos first.
6. Improve repetition counting and movement smoothness analysis, test them using manually labelled repetitions, and include them in the final version once the results are reliable.
7. Improve physiotherapist score prediction by exploring additional movement characteristics and validating the results with physiotherapists.
8. Run the same score-prediction experiment with ground-truth angles to assess the role of angle-prediction error.
9. Investigate multi-view and multimodal fusion for angle and score prediction.

## AI usage

We used AI assistants for advice on algorithm optimisation to improve processing speed, coding assistance when developing and improving our algorithms, and help with organising and structuring the README documentation.

## Contribution statement

| Member | Contribution area |
|---|---|
| Daryna Prytula | Geometric algorithm, moving-limb selection, keypoint and angle extraction, ROM and trunk diagnostics, experimental repetition analysis |
| Sofiia Pereima | Learned angle-prediction experiments, modality comparison, model validation |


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
