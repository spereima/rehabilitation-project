# Full-dataset final training provenance

Run: `ucophyrehab_final_full_dataset_v1`
Training source commit: `81eaab76f37e7293fc6c088e9a38bb8731f00f30`
Drive ROOT: `/content/drive/MyDrive/rehabilitation-project-data/cross_validation/output/ucophyrehab_final_full_dataset_v1/` ([folder](https://drive.google.com/drive/folders/1HS3ZVILKfP7LU9T1NyxUWfMUMv4dWSe8))

## Artifact locations

| Drive path relative to ROOT | Repository path |
| --- | --- |
| `source_identity.json`, `artifacts/final_train.json` | This directory |
| `artifacts/<modality>/manifests/manifest_identity.json` | `<modality>/manifest_identity.json` in this directory |
| `artifacts/<modality>/train/*.csv`, `artifacts/<modality>/test/*.csv` | `<modality>/train/`, `<modality>/test/` in this directory |
| `<modality>/final_train/<modality>_final/FINISHED` | `<modality>/FINISHED` in this directory |
| `<modality>/final_train/<modality>_final/logs/train_log.txt` | `results/cross_validation/final_training/<modality>/<modality>_final/logs/train_log.txt` |
| `<modality>/final_train/<modality>_final/checkpoints/epoch_3.pth` | `models/<modality>/epoch_3.pth` via Git LFS |
| `artifacts/<modality>/manifests/final_train_norm_params.json` | `models/<modality>/final_train_norm_params.json` |
| `test_results/` consolidated predictions, provenance, summaries, comparisons and plots | [test_evaluation](../../test_evaluation/) |
| `movement_descriptors/` | [movement descriptors](../../../final_test/movement_descriptors/) |
| `physio_angle_predictions/` | Drive; staged inputs for the [Physio Score notebook](../../../../notebooks/physio_score_four_modalities.ipynb) |

The frame manifests and epochs 1–2 remain on Drive. The SHA256 values of the frame manifests, split and normalization are in each `manifest_identity.json`. Each `FINISHED` gives the SHA256 values for all three checkpoints. The held-out prediction provenance ties the consolidated CSV to epoch 3, the corresponding test manifest and the original normalization. The Physio Score exports are byte-identical copies of the corresponding held-out CSV and provenance.

| Modality | Drive train manifest | Drive test manifest | Earlier checkpoints |
| --- | --- | --- | --- |
| sils | [train](https://drive.google.com/file/d/1tPsBqQvudfq0TgCkYVPEd4HyRmfDNTDu/view) | [test](https://drive.google.com/file/d/1bI5ldQpgYR0BszyYOaQjQDHYfyabBHCm/view) | [epoch 1](https://drive.google.com/file/d/1FLrQZEZU4-kNYhHqPTB9BEbk2TqrRmJA/view), [epoch 2](https://drive.google.com/file/d/106rKEhtxoWbGZFuC1GKe-0c2DGMQKcYr/view) |
| semantic_segmentation | [train](https://drive.google.com/file/d/1XmNg4RNrEe1iX0OiNbdmB4AMkMXtLjcS/view) | [test](https://drive.google.com/file/d/1rLCKpGsGpMZXpvfumQCZ_rVZrZ2FveJi/view) | [epoch 1](https://drive.google.com/file/d/1W_Y9oKg1wXe1UmdfjXsG8dtpEulTH9Qa/view), [epoch 2](https://drive.google.com/file/d/1ZPNLAU3RajheC8Z8QNbjqGC1i1pdSsbp/view) |

## Dataset audit

For each representation the training split contains 1,099,290 unique frame keys across 21 participants, and the test split contains 349,110 across six disjoint participants. Both splits cover 16 exercises and five cameras. The two modalities have identical frame keys and ground-truth angles within each split. See `missing_sequences.csv` for subject–exercise–camera combinations absent in each split.

The original angle normalization JSON in each model directory records mean `142.070242999122` and standard deviation `29.759031245682298`. The file SHA256 is `b552682e166627e26b05c9d785e587b1178665fbefd20881126fc9f53fb0d3f3` for both modalities.
