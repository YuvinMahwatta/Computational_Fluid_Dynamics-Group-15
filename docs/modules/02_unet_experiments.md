# 02 - U-Net experiments and demo

| | |
|---|---|
| **Owner** | Senuli Wickramage (U-Net member 2, experiments and visualisation) |
| **Files** | `notebooks/02_unet_experiments.ipynb`, `notebooks/06_demo.ipynb`, `tests/04_smoke_test_unet_experiments.ipynb`, `scripts/package_unet_checkpoints.py` |
| **Status** | Done - backup video and the base 8 versus base 4 decision are pending |
| **Depends on** | Notebook 01 (`build_unet`, `UNET_CONFIGS`) and notebook 00 (shared pipeline) |
| **Used by** | Notebook 04 reads the trained U-Net checkpoints; notebook 06 is the live demo |

## What this does

This notebook trains the periodic U-Net from notebook 01 on the real data and makes the U-Net
figures. It uses only the shared loader, loss, trainer and evaluator from notebook 00, so the
U-Net is trained exactly like the FNO. It tunes three sizes (base 4, 6 and 8), picks one by
**validation** error, trains it with three seeds, and tests it on 64 x 64 and 128 x 128 without
retraining. Notebook 06 then shows the U-Net and the FNO side by side on one test sample.

## What Senuli did

- **Fixed four problems** in the old notebook: the data split changed with the training seed
  (now the loaders are built once with split seed 42 and only the training seed changes), the
  seed was not set before building the model, the data was synthetic, and it used one size (base
  16) instead of base 4, 6 and 8.
- **Run stages** `check`, `tune`, `repeat` and `results`, which never overwrite saved runs.
- **A record for every run:** seeds, configuration, sample counts, epochs, batch size, best
  validation error, training time, parameters and device, plus a summary table.
- **Training-curve checks** that warn about NaN values and signs of overfitting.
- **Figures:** tuning curves, final curves for three seeds, prediction and error maps at 64 x 64
  and 128 x 128, and test error per seed.
- **Two final sets** (base 8, the validation winner, and base 4, the size closest to the FNO).
- **Demo notebook 06,** a smoke test, a checkpoint packaging script, the demo guide and the
  U-Net report text (links below).

## How to run

1. Put the dataset in `data/raw/` and select the project's Python environment.
2. In section 1 of notebook 02 set `RUN_MODE` and run all cells.

| `RUN_MODE` | What it does |
|---|---|
| `"off"` | Loads the code only (default). |
| `"check"` | Trains base 4 for 2 epochs on the real data. Saves nothing. |
| `"tune"` | Trains base 4, 6 and 8 with seed 42 and chooses by validation error. |
| `"repeat"` | Trains the chosen size with seeds 42, 43 and 44. |
| `"results"` | Draws the figures from the saved runs. |

3. For the second set (base 4) set `REPEAT_CONFIG = "unet_base4"` and `REPEAT_LABEL = "unet_base4"`
   before `"repeat"`.
4. Open `notebooks/06_demo.ipynb` and **Run All** for the demo (about 25 seconds on a CPU).

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | The two dataset files | `data/raw/` |
| Output | `unet_seed42/43/44.pt` (base 8) and `unet_base4_seed42/43/44.pt` (base 4) | `results/checkpoints/` (not in Git) |
| Output | Matching `.json` records and `.csv` histories, and `unet_tuning.json` | `results/histories/` (not in Git) |
| Output | `unet_runs.csv` and per-seed test error CSVs | `results/metrics/`; copies in [`docs/results/`](../results/README.md) |
| Output | Figures `unet_1` to `unet_5` for each size | `results/figures/`; copies in [`docs/figures/`](../figures/) |

To share the checkpoints, run `python scripts/package_unet_checkpoints.py` (and with
`--label unet_base4`).

## Results

Real data, split seed 42, 1,000 / 200 / 200 samples, batch 4, 20 epochs, learning rate 0.001,
trained on 64 x 64. **Trained on a CPU**, so training times cannot be compared with the FNO's.

**Tuning (seed 42, chosen by validation error):** base 4 = 0.1405, base 6 = 0.1108,
**base 8 = 0.1020**.

| Mean of seeds 42, 43, 44 | U-Net base 8 | U-Net base 4 | FNO (from `report_notes.md`) |
|---|---:|---:|---:|
| Parameters | 486,409 | 122,021 | 131,961 |
| Test error, 64 x 64 | 0.1006 +/- 0.0013 | 0.1485 +/- 0.0224 | 0.1289 +/- 0.0036 |
| Test error, 128 x 128 | 0.5156 +/- 0.0080 | 0.5236 +/- 0.0061 | 0.1289 +/- 0.0036 |

The base 4 numbers match the earlier GPU runs in `report_notes.md` (0.1489 and 0.5246), which
confirms both used the same split. On the training grid the wider U-Net is better and steadier,
but on 128 x 128 every U-Net fails in the same way (about 0.52).

## Limitations

- **Open decision:** base 8 wins on validation but has about 3.7 times the FNO's parameters. Base
  4 is the size-matched option. Notebook 04 must be set to match (see the notes in
  [04](04_evaluation_and_comparison.md#how-to-run)).
- Small tuning budget: three widths, one seed, one depth. The best epoch was the last one, so all
  sizes may still improve with more than 20 epochs.
- 1,000 training samples, 200 test samples and three seeds only.
- Inference times are measured in notebook 04 on one computer, not here.
- The backup video still needs to be recorded.

## Related files

- Full report text: [`docs/unet_report_section.md`](../unet_report_section.md)
- Demo and video guide: [`docs/demo_script.md`](../demo_script.md)
- The model: [01 U-Net model](01_unet_model.md). The evaluation: [04](04_evaluation_and_comparison.md)
