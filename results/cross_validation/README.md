# Experiment artifacts

All Drive paths below are relative to `MyDrive/rehabilitation-project-data/`. In path templates, `M` is the representation identifier and `K` is the fold number (1–5). The four identifiers are `sils`, `semantic_segmentation`, `of_gmflow` and `sils_cropped`.

| Drive source | Repository location or use |
|---|---|
| `cross_validation/splits/{fold_K,final_train}.json` | `results/cross_validation/splits/` |
| `cross_validation/output/ucophyrehab_5fold_all_cameras/M/fold_K/M_fold_K/` | `results/cross_validation/M/fold_K/M_fold_K/` contains the original combined training and validation log and FINISHED marker. `checkpoints/best.pth` stays in this Drive directory. |
| `physio_score_sils_semantic_v1/M_fold_K_angles.{csv,sha256}` | SILS and semantic OOF files in the corresponding fold directory |
| `physio_angle_predictions/M_fold_K_angles.{csv,sha256}` | GMFlow and cropped OOF files in the corresponding fold directory |
| `cross_validation/output/ucophyrehab_final_full_dataset_v1/` | SILS and semantic [full training audit](final_training/provenance/README.md) |
| `cross_validation/output/ucophyrehab_final_full_dataset_v1/physio_angle_predictions/M_final_angles.csv` | Byte-identical to `test_evaluation/M/all_predictions.csv` for SILS and semantic segmentation |
| `cross_validation/output/ucophyrehab_final/M/final_train/M_final/` | GMFlow and cropped `logs/train_log.txt` and FINISHED in `final_training/M/M_final/`. `checkpoints/epoch_3.pth` in `models/M/`. Epochs 1 and 2 stay on Drive. |
| `cross_validation/output/ucophyrehab_final/of_gmflow/final_train/of_gmflow_final/manifests/` | `final_train_norm_params.json` in `models/of_gmflow/`. `final_train_train.csv` and `final_train_test.csv` stay on Drive. See [manifest hashes](final_training/provenance/of_gmflow/manifest_identity.json). |
| `cross_validation/output/ucophyrehab_final/test_results/M/{summary.json,all_predictions.csv}` | GMFlow and cropped `test_evaluation/M/` |
| `physio_angle_predictions/M_final_angles.{csv,sha256}` | GMFlow and cropped score inputs. The checkpoint stamps are in `test_evaluation/M/`. The CSVs match the final predictions by frame key and angle, so only one copy is published. |
| `physio_score_four_modalities_v1/ef80b402a989677bc6055025f90c73c471a5f50e9a56564994072c44a68a5faa/` | [Score outputs](../physio_score/) including the original feature identity, tables, figures and fitted models |
| `ucophyrehab2_data.jsonl`, `dataset_3d_with_angles.json` | Repetition labels and reference angles on Drive. SHA256 in [feature identity](../physio_score/feature_identity.json) and [artifact identity](artifact_identity.json). |
| `dataset_check_frames_small.zip`, `dataset_check_frames_small_additional.zip` | Private input archives on Drive |

## Verification and interpretation

Run `python scripts/verify_saved_results.py` from the repository root after `git lfs pull`. This checks participant separation, saved prediction hashes, final checkpoints, normalization, OOF and test metrics and the common frame intersection. The reference labels for all 24 files were also matched to the source metadata during publication. Numeric frame IDs collapse differences in zero padding.

The original `.sha256` files identify checkpoints. [OOF CSV hashes](oof_by_fold.csv) identify the predictions. For the two additional representations the score notebook records the hash of its Drive export, which can have a different column layout or row order from the test CSV. Both exports were checked on subject, exercise, camera and integer frame ID with a one-to-one join.

[Fold results](best_logged_validation_by_fold.csv) preserve the epoch of minimum logged MAE in `epoch`, the corresponding RMSE in `validation_rmse`, and the independently lowest RMSE in `minimum_logged_rmse`. The `checkpoint_*` fields describe the selected weights. Early stopping requires a decrease strictly greater than 0.01° and uses patience 3. All 20 logs end in CV_FINISHED. All FINISHED files are copied from Drive. The [final training table](final_training/epoch_metrics.csv) uses the last logged training entry per epoch and retains the number of entries. The [epoch table](epoch_metrics.csv) contains one row per completed validation epoch, paired with the last training entry for that epoch.

### Cropped silhouette normalization

The [cropped normalization](../../models/sils_cropped/final_train_norm_params.json) is a reconstruction. The notebook builds its training manifest under `data/manifests/ucophyrehab_final/sils_cropped/final_train/sils_cropped_final/` in the Colab runtime. The original ordered manifest and its normalization JSON were not present in the archived run. The [reconstruction record](final_training/provenance/sils_cropped/manifest_identity.json) identifies the reconstructed files only.

To reproduce the parameters, take the union of the five development CSVs, check the paths against the frame inventory, and match each numeric key to the original reference angle. Count each camera frame once. Compute the population mean and standard deviation of the 1,094,213 reference angles, without any held-out frames or predicted values. The resulting 68,389 batches per epoch at batch size 16 give 205,167 updates over three epochs, matching all 20 batch-normalization counters in the checkpoint. This verifies the batch count independently of the metadata. The cropped test provenance is a post-run audit of the checkpoint stamp and stored predictions.

### Comparison scopes

- [Full test](test_evaluation/final_comparison.csv), camera, exercise, subject and 10° angle-bin summaries use all available frames per representation. Common-frame evaluation intersects numeric keys before computing errors. Signed bias is prediction minus reference.
- [Continuous trajectories](../final_test/movement_descriptors/common_frame_descriptors.csv) and [correlations](../final_test/movement_descriptors/correlation_comparison.csv) use the common frame set and omit sequences with gaps or fewer than 11 frames. Each sequence has equal weight in the descriptor comparison. Angular speed is in degrees/s and absolute acceleration in degrees/s².
- The other tables in `results/final_test/movement_descriptors/`, the frame difference plot, `frame_error_comparison.csv` and `comparison_exercise_camera.csv` describe the full-dataset SILS versus semantic pair. Four-way repetition descriptors are in the score feature tables.
- The score notebook uses annotated half-open intervals [init, final), at least 10 valid frames and 80% coverage. The intersection retains 1,481 of 1,585 development and 356 of 407 test repetitions. Feature sets include training median, exercise only, movement, movement + timing, and each camera + timing. The archived LOSO values come from the original subject-wise runs. Within-recording Spearman uses raw scores before clipping. The CSV stores clipped scores. Constant predictions have undefined rank correlation.
