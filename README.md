# Rehabilitation Exercise Analysis with UCOPhyRehab++

A computer vision project for analysing rehabilitation exercises from multiple camera views. We investigate two complementary approaches: learning-based joint-angle prediction from visual representations and geometry-based movement analysis using segmented body regions.

Built on the [UCOPhyRehab++](https://github.com/AVAuco/ucophyrehabpp) dataset and its reference experiment pipeline.

## Team

| Member | Main responsibility |
|---|---|
| Daryna Prytula | Geometric movement analysis, active-limb detection, joint-angle estimation, movement diagnostics, exploratory repetition analysis, visualisation |
| Sofiia Pereima | Model training, evaluation, and comparison of joint-angle prediction using silhouettes and semantic segmentation  |

## Problem and motivation

Rehabilitation has become an essential part of life for many Ukrainians. Performing prescribed exercises correctly is an important part of recovery: it can help reduce the risk of injury, avoid unnecessary physical strain and improve the effectiveness of rehabilitation.

Exercise quality is usually assessed by a physiotherapist. However, continuous professional supervision is not always possible, especially when patients complete part of their rehabilitation independently. Modern computer vision and movement-analysis methods offer a way to process video recordings automatically and examine human movement and exercise technique.

In this project, we investigate how accurately rehabilitation exercises can be analysed using different visual representations of movement. Our original proposal envisaged a system that takes an exercise recording as input and predicts an exercise-quality score. As a step towards that broader goal, the current work studies joint-angle prediction from silhouettes and semantic segmentation, alongside geometry-based analysis of active limbs, joint angles, range of motion and trunk stability. We have also experimented with repetition counting and smoothness, but these are not part of the current geometric output.

Our main motivation is to contribute to addressing a problem that matters to many people, with the potential to make rehabilitation easier for patients and support the work of physiotherapists. The project also gives us an opportunity to investigate the capabilities and limitations of modern artificial intelligence and computer vision methods for analysing human movement.

## Dataset

We work with UCOPhyRehab++, a multi-view and multi-modal dataset for rehabilitation exercise analysis. The dataset used in our project contains:

- 27 participants (IDs `0`–`26`);
- 16 exercises (`01`–`16`);
- 5 camera viewpoints (`cam0`–`cam4`);
- recordings at 30 FPS;
- visual representations including silhouettes, semantic segmentation, and optical-flow modalities in the original dataset.

The full nominal participant–exercise–camera combination count is 27 × 16 × 5 = 2,160.

Our geometric pipeline primarily uses semantic segmentation videos. The model experiments explore silhouettes and semantic segmentation as inputs.

**Data source:** [UCOPhyRehab++ on Zenodo](https://doi.org/10.5281/zenodo.17935736). The dataset is not included in this repository; follow the dataset's own access and licence terms.

### Visual representations

The dataset includes several visual representations of rehabilitation exercises, including silhouettes, semantic segmentation, TV-L1 and GMFlow optical flow.

![UCOPhyRehab++ visual representations](img/modalities_sample.png)

*Examples of the different visual representations available in UCOPhyRehab++.*

## Approach

```mermaid
flowchart TD
    A["UCOPhyRehab++ recordings"] --> B["Silhouette / semantic segmentation inputs"]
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

The learning-based pipeline builds on the original UCOPhyRehab++ implementation and uses a ResNet18-based architecture with Hydra configurations. We trained and evaluated two models for joint-angle prediction using silhouettes (SILS) and semantic segmentation, covering all 16 rehabilitation exercises and five camera viewpoints.

To prevent data leakage, we split the dataset at the participant level: 21 participants were allocated to development and 6 to independent testing. We performed 5-fold cross-validation separately for both visual modalities, resulting in 10 training runs. Each fold was trained for up to 10 epochs, and the validation results were used to select the final training configuration.

The repository includes epoch-3 checkpoints and inference normalization parameters in `models/sils/` and `models/semantic_segmentation/`. Model weights are tracked using Git LFS.

The final models were evaluated on the six held-out participants using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE). We also analysed prediction accuracy across exercises, participants and camera viewpoints, as well as movement characteristics derived from predicted joint-angle trajectories.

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

The final run, `ucophyrehab_final_full_dataset_v1`, started from scratch on the verified training manifests. Each modality used 1,099,290 frames from 21 participants, covering 16 exercises and five cameras. Camera counts ranged from 219,803 to 219,901. The manifests share the same frame keys and reference angles. The [training audit](results/cross_validation/final_training/provenance/) records the participant split, checksums, per-camera counts and missing sequences. The [executed notebook](notebooks/final_training_sils_semantic_full.ipynb) records the training configuration and analysis.

Both modalities were evaluated on the same 349,110 frames from six held-out participants. The published checkpoints use the original training normalization (mean `142.070242999122`, standard deviation `29.759031245682298`). The held-out metrics below were recomputed from the saved per-frame predictions.

| Metric | SILS | Semantic Segmentation |
|---|---:|---:|
| Mean best CV MAE | 7.483° | 7.077° |
| Global out-of-fold (OOF) RMSE | 10.655° | 10.008° |
| Final test MAE | 7.6497° | 7.2117° |
| Final test RMSE | 10.7615° | 9.8924° |
| Test frames | 349,110 | 349,110 |
| Test sequences | 440 | 440 |
| Completed CV folds | 5 | 5 |
| Final checkpoint epoch | 3 | 3 |

Global OOF RMSE uses the saved predictions for each fold's held-out participants. For each modality, we pooled 1,099,290 matched frames across the five folds, summed the squared errors in degrees, divided by the total number of frames, and took the square root. The fold logs retain the historical validation RMSE values recorded during training. The test MAE and RMSE also give equal weight to each evaluated frame. Semantic Segmentation had lower MAE and RMSE on the held-out test set.

Held-out MAE fell from 14.1159° to 7.6497° for SILS (45.8%) and from 12.5228° to 7.2117° for Semantic Segmentation (42.4%). The earlier audit could not establish the actual training data used by the previous final checkpoints. The improvement follows retraining on verified data, and the composition of the earlier training sample remains undetermined.

| Camera | SILS test MAE | Semantic Segmentation test MAE |
|---|---:|---:|
| cam0 | 7.991° | 7.688° |
| cam1 | 7.213° | 6.941° |
| cam2 | 7.416° | 6.802° |
| cam3 | 8.609° | 7.045° |
| cam4 | 7.020° | 7.581° |

In addition to frame-level accuracy, we analysed predicted movement trajectories, including:

- Range of Motion (ROM): angular range covered during movement.
- Angular Velocity: changes in joint angle over time.
- Repetition Detection: identification of complete and incomplete exercise repetitions.
- Ground Truth Comparison: comparison of predicted and reference joint-angle trajectories.

The [held-out test summaries and plots](results/cross_validation/test_evaluation) and [movement descriptors](results/final_test/movement_descriptors) use these matched predictions. The [cross-validation tables and logs](results/cross_validation) report the epochs recorded for each fold. The [earlier cross-camera analysis](results/all_cameras_analysis) used the split-2 experiment in which models were trained on cam0.

##### Evaluation on self-recorded videos

In a [historical cross-view experiment](results/own_videos/sils_cross_view/), we recorded our own rehabilitation exercise videos and converted them into silhouettes, with each exercise filmed simultaneously from two camera viewpoints. We evaluated the pretrained SILS model without retraining to examine its performance on recordings collected outside the original dataset. The key finding was that angle predictions varied across camera viewpoints, indicating limited cross-view consistency on unseen exercises. These exploratory results highlight a limitation in the model's ability to generalise.

#### Physiotherapist Score Prediction

We used out-of-fold angle predictions for the 21 development participants and evaluated the score models on six independent test participants. The notebook reads repetition boundaries and physiotherapist scores from `ucophyrehab2_data.jsonl`. It fuses angle predictions with a per-frame median across available cameras and also evaluates camera-specific features. Within each annotated repetition, it applies Savitzky–Golay smoothing to contiguous stretches and extracts range of motion, velocity, a smoothness proxy based on mean absolute acceleration, and duration.

The score models use ridge regression to predict deviations from an exercise-specific mean and logistic regression to classify problematic repetitions (scores ≤ 3). Leave-one-subject-out validation on the development participants compares a training-median baseline, an exercise-only baseline, and movement feature sets with and without timing.

The [updated notebook](notebooks/physio_score_sils_semantic.ipynb) preserves the five-fold OOF prediction inputs and reads the verified final predictions for held-out participants. The results below are historical and superseded. They used the previous final angle predictions. The updated downstream evaluation is pending.

**Historical held-out test MAE by feature set**

| Feature set | SILS | Semantic Segmentation |
|---|---:|---:|
| Train median baseline | 0.534 | 0.534 |
| Exercise only | 0.555 | 0.555 |
| Movement | 0.584 | 0.626 |
| Movement + timing | 0.582 | 0.626 |
| Each camera + timing | 0.671 | 0.634 |

**Historical movement + timing on the held-out test set**

| Metric | SILS | Semantic Segmentation |
|---|---:|---:|
| MAE | 0.582 | 0.626 |
| Spearman correlation | 0.094 | -0.018 |
| ROC AUC | 0.512 | 0.519 |
| Average precision (PR summary) | 0.095 | 0.080 |

The movement models had higher MAE than the training-median baseline. For Movement + timing, ROC AUC was close to 0.5 and average precision was low. Most scored test repetitions received a 4 or 5, and only 7.6% received a score of 3 or below. One possible explanation is that movement features from a single predicted joint angle capture only part of what physiotherapists assess. Semantic Segmentation had lower angle error, while SILS had lower score MAE for Movement + timing.

[Notebook](notebooks/physio_score_sils_semantic.ipynb) · [LOSO metrics](results/physio_score/train_loso_metrics.csv) · [Test metrics](results/physio_score/test_metrics.csv) · [Repetition-level predictions](results/physio_score/test_predictions.csv)

[SILS score plot](results/physio_score/sils_score.png) · [SILS ROC plot](results/physio_score/sils_roc.png) · [Segmentation score plot](results/physio_score/semantic_segmentation_score.png) · [Segmentation ROC plot](results/physio_score/semantic_segmentation_roc.png)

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

The videos below show how our Streamlit application works.

![Silhouette demo](rehab_site/demo/demo1.gif)

![Semantic Segmentation Demo](rehab_site/demo/demo2.gif)


## Installation

### Clone the repository

For the original UCOPhyRehab++ baseline:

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
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Download trained models

The final SILS and Semantic Segmentation model checkpoints are stored using Git Large File Storage (Git LFS).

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

We conducted five-fold cross-validation for both visual representations using the adapted training script:

```bash
python -m src.cli.train_cv
```

Each fold was trained for up to 10 epochs. Validation metrics were collected and compared to select the final training configuration.

### 3. Final model training

We trained the SILS and Semantic Segmentation models on all 21 development participants for three epochs using:

```bash
python -m src.cli.train_final
```

The final checkpoints and normalization parameters are available in:

```text
models/
├── sils/
│   ├── epoch_3.pth
│   └── final_train_norm_params.json
└── semantic_segmentation/
    ├── epoch_3.pth
    └── final_train_norm_params.json
```

### 4. Final evaluation

Both models were evaluated on the held-out test participants using:

```bash
python -m src.cli.test_final
```

We calculated prediction errors and generated comparisons across exercises, subjects, and camera viewpoints.

### 5. Movement descriptor analysis

We analysed predicted joint-angle trajectories to examine movement characteristics beyond frame-level prediction accuracy.

```bash
python -m src.analysis.compare_movement_descriptors
```

The complete experimental workflow, including the Hydra configurations and execution parameters, is documented in `notebooks/cross_validation_sils_segm.ipynb`.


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
├── dataset_check_frames/        
├── img/                          
├── models/
│   ├── sils/
│   └── semantic_segmentation/
├── notebooks/
│   ├── cross_validation_sils_segm.ipynb
│   ├── cross_view_evaluation.ipynb
│   └── physio_score_sils_semantic.ipynb  # Repetition-level score prediction
├── rehab_site/
│   ├── demo/
│   ├── app.py
│   └── requirements.txt
├── results/    
│   ├── all_cameras_analysis/
│   ├── cross_validation/
│   ├── final_test/
│   ├── full_dataset/
│   ├── geometric_algorithm_results/
│   │   ├── all_summary.csv
│   │   └── examples_gifs/
│   ├── modality_comparison/
│   ├── own_videos/
│   ├── physio_score/  # Score metrics, predictions and plots
│   ├── semantic_segmentation_split1_01_05_cam0/
│   └── sils_split1_01_05_cam0/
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

For the final version, we plan to:
1. Check the accuracy of the geometric algorithm using manually labelled keypoints.
2. Improve the geometric algorithm's performance on exercises where it still has problems.
3. Train and evaluate GMFlow, TV-L1 optical flow, and Cropped Silhouettes models, then compare all five movement representations.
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
