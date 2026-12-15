# 04 - Evaluation and comparison

| | |
|---|---|
| **Owner** | Hashan Kumara (FNO member 3, evaluation and integration) |
| **Files** | `notebooks/04_evaluation_and_comparison.ipynb`, `tests/03_smoke_test_evaluation.ipynb`, `report_notes.md` |
| **Status** | Done - real-data evaluation, timing, figures and report notes are finished |
| **Depends on** | Notebook 00, notebook 01 (`build_unet`), notebook 03 (`build_fno`) and the trained checkpoints |
| **Used by** | Notebook 05 (integration) and the report |

## What this does

This notebook measures the U-Net and the FNO in exactly the same way, so the numbers can be
compared. For each model it computes the relative L2 error on the 64 x 64 and 128 x 128 test
grids, the time to make one prediction and the parameter count. It trains nothing: it reloads
the finished checkpoints, combines the three training seeds and draws the figures.

## What Hashan did

- **Fairness checks (Step 2):** stops if the 64 and 128 test sets are not the same samples in
  the same order.
- **Error and timing (Steps 3 and 4):** relative L2 in physical units, and inference time with
  batch size 1, 5 warm-up runs, GPU synchronisation, 20 runs per trial and 5 trials.
- **Comparison and checkpoints (Steps 5 and 6):** one function for both models, and a checkpoint
  loader that refuses weights trained with a different normaliser.
- **Seeds and export (Steps 7 and 8):** combines seeds with two clearly named spreads, and writes
  the CSV and example `.npz` files. It refuses to mix devices or synthetic with real results.
- **Synthetic run (Step 9)** to prove the code works, and **real evaluation (Step 10)** that
  tests the trained U-Net and FNO on the real data.
- **Figures (Step 11):** error on both grids, inference time, training curves, and prediction and
  error maps at 64 and 128.
- **`report_notes.md`:** the method written in simple English, the final results and the limits.
- **Notebook 05 real mode**, the synthetic data script and the real-versus-synthetic comparison
  (see [05](05_integration_tests_and_scripts.md)).

## How to run

1. Put the checkpoints in `results/checkpoints/` and the FNO `.json` files in
   `results/histories/`, and the dataset in `data/raw/`.
2. Open Step 10 and set `RUN_REAL_EVALUATION = True`. Check these settings match training:

| Setting | Default | Meaning |
|---|---|---|
| `REAL_SEEDS` | `[42, 43, 44]` | Training seeds to combine |
| `FNO_RUN` | `fno_v1_repeat_more_modes` | FNO run name without `_seed42` |
| `UNET_BASE_CHANNELS` | `4` | Width of the U-Net being loaded |
| `UNET_CHECKPOINTS` | `unet_seed42/43/44.pt` | U-Net files to load |

3. **Which U-Net.** The files named `unet_seed*.pt` made by notebook 02 hold the **base 8** model.
   To evaluate them, set `UNET_BASE_CHANNELS = 8`. To evaluate the base 4 model, keep `4` and
   point `UNET_CHECKPOINTS` to `unet_base4_seed42/43/44.pt`, and set `RUN_NAMES["U-Net"] = "unet_base4"`
   in Step 11. A mismatch fails when the weights are loaded.
4. Run Step 11 to draw the figures into `results/figures/`.

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | U-Net and FNO checkpoints (`.pt`) | `results/checkpoints/` (not in Git) |
| Input | Run records and histories (`.json`, `.csv`) | `results/histories/` (not in Git) |
| Output | `real_combined.csv`, `real_timing_runs.csv`, `real_examples/*.npz` | `results/metrics/` (not in Git) |
| Output | Five figures `1_...` to `5_...` | `results/figures/` (not in Git) |

## Results

Final real-data results, mean of three seeds (full table and how to read it: section 5 of
[`report_notes.md`](../../report_notes.md)). The U-Net here is base 4 and was trained on a GPU.

| | U-Net (base 4) | FNO |
|---|---|---|
| Relative L2 error, 64 x 64 | 0.1489 +/- 0.0245 | **0.1289 +/- 0.0036** |
| Relative L2 error, 128 x 128 | 0.5246 +/- 0.0058 | **0.1289 +/- 0.0036** |
| Parameters | 122,021 | 131,961 |
| Time per sample, 64 x 64 | 3.55 +/- 0.13 ms | **3.02 +/- 0.15 ms** |
| Time per sample, 128 x 128 | 3.65 +/- 0.15 ms | **2.80 +/- 0.04 ms** |

Times are from one NVIDIA RTX 4060 Laptop GPU, batch size 1.

## Limitations

- Tuning was not equal: three FNO settings against one U-Net setting.
- 1,000 training samples, 20 epochs, three seeds, and 200 test samples.
- Times depend on the computer and batch size.
- Synthetic results show that the code works. They say nothing about which model is better.
- The full list is in section 6 of `report_notes.md`.

## Related files

- Method and results text: [`report_notes.md`](../../report_notes.md)
- Smoke test: [`tests/03_smoke_test_evaluation.ipynb`](../../tests/03_smoke_test_evaluation.ipynb)
- Other U-Net sizes: [02 U-Net experiments](02_unet_experiments.md)
