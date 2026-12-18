# Group 15 dashboard handoff

## Getting started

1. Unzip this bundle into a local folder outside the Git checkout and point the Streamlit app at the extracted folder. The paths below start from that folder.
2. Use pandas to read the CSVs, the Python `json` module for run metadata, and NumPy to open the NPZs. The bundle has the dashboard data for all three models, so you can build the app without training or a GPU.
3. Label the models from the dashboard brief as Era 2 / U-Net, Era 4 / FNO, and Era 5 / Poseidon-T. Default to the three models trained or fine-tuned at 64×64, with a 64×64 or 128×128 test-grid selector. Give the Poseidon-T runs fine-tuned at 128×128 their own labelled view.

## Summary and accuracy

| File in the ZIP | Use |
| --- | --- |
| `results/metrics/three_model_comparison.csv` | Notebook 08 headline bars and table. Group by `trained_on` and `tested_on`. Plot `rel_l2_mean` with `std_across_seeds` error bars. Each bar summarizes three training seeds. |
| `results/metrics/three_model_resolution_change.csv` | Notebook 08 resolution-change chart. `change_128_minus_64` is the paired test error at 128×128 minus the test error at 64×64 for a fixed training grid. A positive value means higher error at 128×128. |
| `results/metrics/real_per_seed.csv` | Notebook 04 per-seed points for U-Net and FNO. Treat both as trained at 64×64. |
| `results/metrics/real_combined.csv` and `results/metrics/real_resolution_change.csv` | Notebook 04 baseline-only summary and resolution-change files. |
| `results/metrics/poseidon_training_grids/training_grid_comparison_three_seeds_per_seed.csv` and `results/metrics/poseidon_training_grids/training_grid_comparison_three_seeds_combined.csv` | Notebook 07 Poseidon-T points and summary for both fine-tuning grids. These cover the requested Poseidon results CSV. `train_resolution` is the fine-tuning grid and `resolution` is the test grid. |
| `results/metrics/real_per_sample.csv` | Notebook 04 U-Net and FNO case errors. |
| `results/metrics/poseidon_dashboard/poseidon_per_sample.csv` | Notebook 07 Poseidon-T case errors at both fine-tuning and test grids. |
| `results/metrics/split_seed42_train1000_val200_test200.json` | Shared data split. The ordered `test` array maps a zero-based test position to the dataset sample ID. |

Use `rel_l2` for the case error plots and label lower values as better. For a box or violin plot, filter to one training seed to show 200 values per model and test grid. For a three-seed case distribution, average the three errors for each sample first, then plot the 200 case means. For a hardest-case table, use the same test grid and join by training seed and sample ID. Assign `sample_id = test[sample]` for U-Net and FNO. Poseidon-T already has `sample_id`. Keep `model` and `train_resolution` in the data so the two Poseidon-T training grids stay distinct.

All runs used the same data split with split seed 42, 1,000 training samples, 200 validation samples, and 200 test samples. Training seeds 42, 43, and 44 refer to independent training runs. For seed points use `rel_l2_mean`. In the per-seed tables, `rel_l2_std` measures spread across test cases for a single run. The headline error bars use the spread across training seeds. Poseidon-T starts from a pretrained model, so describe the main comparison as matched on the benchmark training grid and test cases. The pretraining and model sizes differ.

## Prediction viewer

These filename patterns include every combination of the specified model, seed, training grid where applicable, and test grid.

| Files in the ZIP | Values |
| --- | --- |
| `results/metrics/real_examples/real_{model}_seed{seed}_{test}.npz` | `model` is `U-Net` or `FNO`, `seed` is 42, 43, or 44, and `test` is 64 or 128. |
| `results/metrics/poseidon_dashboard/predictions/poseidon_t_train{train}_seed{seed}_{test}.npz` | `train` and `test` are independently 64 or 128 and `seed` is 42, 43, or 44. |

Each NPZ contains four example fields as `forcing`, `target`, and `prediction`, with shape `(4, 1, H, W)`. Set the viewer's default seed to 42. For the same seed and test grid, link all three panels to the selected case. Poseidon-T's `sample_id` array lists the four IDs explicitly. The baseline files follow the first four IDs of the split JSON's `test` array in the same order. Populate the image selector only from the four IDs present in the archives. The error plots still cover all 200 cases.

Open with `numpy.load(path, allow_pickle=False)` and select `array[index, 0]`. Display forcing, true vorticity, prediction, and `abs(prediction - target)`. Use matched color limits for truth and predictions across models for a selected case, and a consistent scale across the corresponding absolute error maps.

## Training and cost

Read the following files under `results/histories/` for seeds 42, 43, and 44. Each listed stem has both a `.csv` and a `.json` file.

| Run stem | Model and training grid |
| --- | --- |
| `unet_base4_seed{seed}` | U-Net at 64×64 |
| `fno_v1_repeat_more_modes_seed{seed}` | FNO at 64×64 |
| `poseidon_t_train64_seed{seed}` | Poseidon-T fine-tuned at 64×64 |
| `poseidon_t_seed{seed}` | Poseidon-T fine-tuned at 128×128 |

- Plot `train_rel_l2` and `val_rel_l2` against `epoch` from the history CSVs. Each run has 20 epochs. Read `training_seconds`, `device`, and `parameters` from its history JSON. Label Poseidon-T's training time as fine-tuning time.
- For the inference chart covering all three models, use `inference_ms_per_sample` and `timing_device` from `three_model_comparison.csv`. The saved timings report an NVIDIA GeForce RTX 4060 Laptop GPU.
- For a repeated-timing breakdown of U-Net and FNO, open `results/metrics/real_timing_runs.csv`. Rows with `run` equal to `average` contain the aggregate and `std_across_runs`. Poseidon-T timings and their per-seed spread are in the Poseidon per-seed benchmark CSV, with `inference_ms_std`. Display those with their own timing labels so the two kinds of spread are clear.
- Show parameter counts from the benchmark table. U-Net has 122,021, FNO has 131,961, and Poseidon-T has 20,742,962.

## Sources and file inventory

The summary tables come from notebook 08. Baseline metrics, example fields, the split, and U-Net/FNO histories come from the saved full benchmark run. Poseidon-T metrics and examples come from notebook 07's three-seed grid comparison and dashboard export. The history stems above refer to the corresponding saved training runs.

The ZIP contains 10 benchmark CSVs, 12 epoch CSVs, 12 run JSONs, one shared split JSON, 24 prediction NPZs, and this README. Keep the extracted results outside Git when sharing dashboard code.
