# 03 - FNO model and training

| | |
|---|---|
| **Owner** | Praveen Lakshitha (FNO member 1) |
| **Files** | `notebooks/03_fno_model_and_training.ipynb`, `tests/02_smoke_test_fno.ipynb` |
| **Status** | Done - tuned, trained with three seeds and evaluated on both grids |
| **Depends on** | Notebook 00 (shared pipeline) and the `neuraloperator` package (imported as `neuralop`) |
| **Used by** | Notebooks 04, 05 and 06 load the FNO checkpoints and `build_fno()` |

## What this does

This is the recent model of the comparison: a Fourier Neural Operator (FNO). Instead of small
local filters, it works on Fourier modes of the whole field, which lets one set of trained
weights be used on a finer grid. The notebook builds the official FNO, tunes three settings,
repeats the best one with three training seeds and saves everything the evaluation needs.

## What Praveen did

- **FNO wrapper:** `build_fno` builds the official `neuralop.models.FNO` for one input and one
  output channel. A test-only fallback exists for machines without the package. It is for
  interface checks and **must not be used for reported results**.
- **GPU fix:** a `CudaSafeSpectralConv` workaround for the inverse FFT on CUDA, so that GPU and
  CPU give the same errors. The first 128 x 128 FNO results were wrong before this fix.
- **Parameter counting:** `count_real_scalar_parameters` counts a complex weight as two real
  numbers, so the FNO is not made to look smaller than it is.
- **Tuning:** three trials (`baseline`, `more_modes`, `wider`) on the same fixed split, ranked by
  64 x 64 **validation** error. The winner is saved in a JSON file.
- **Repeat with seeds:** the winner is trained again with training seeds 42, 43 and 44, keeping
  the data split fixed. Each run saves a checkpoint, a history CSV and a JSON record with the
  settings, seeds, sample numbers, parameters, time and device.
- **Resolution diagnostic:** an optional test that compares a direct 64 x 64 prediction, a direct
  128 x 128 prediction and a 64 x 64 prediction resized to 128 x 128.
- **Results viewers:** functions that draw the tuning curves, seed results and example
  predictions inside the notebook.
- **Smoke test** for the FNO interface, and the first data README.

## How to run

1. Select the project's Python environment, set `RUN_MODE = "off"` and **Run All**. Check that it
   prints `official neuralop.models.FNO`.
2. Set `RUN_MODE` in the last cell and run it. Each stage refuses to overwrite saved runs, so
   use a new `RUN_TAG` for a new experiment.

| `RUN_MODE` | What it does |
|---|---|
| `"off"` | Loads the code and checks shapes. Trains nothing (default). |
| `"results"` | Shows the saved tuning runs. |
| `"seed_results"` | Shows the saved three-seed runs. |
| `"pilot"` | Trains for 2 epochs to check that everything runs. |
| `"tune"` | Trains the three settings and picks the best by validation error. |
| `"repeat"` | Trains the chosen setting with seeds 42, 43 and 44. |
| `"evaluate"` | Runs the 64-to-128 diagnostic on a saved run. |

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | The two dataset files | `data/raw/` |
| Output | `fno_v1_repeat_more_modes_seed42/43/44.pt` (best checkpoint) | `results/checkpoints/` (not in Git) |
| Output | Matching `.csv` history and `.json` run record | `results/histories/` (not in Git) |
| Output | `fno_v1_tuning.json` (the tuning choice) | `results/histories/` (not in Git) |

## Results

Settings of the final FNO (from [`report_notes.md`](../../report_notes.md), section 5):
12 x 12 modes, 16 channels, 3 layers, **131,961 parameters**. The other trials had 64,377 and
144,565 parameters.

| | Result (mean of 3 seeds, 42 / 43 / 44) |
|---|---|
| Test relative L2 error, 64 x 64 | 0.1289 +/- 0.0036 |
| Test relative L2 error, 128 x 128 | 0.1289 +/- 0.0036 |
| Training time per run | 40.6 +/- 1.6 s on an NVIDIA RTX 4060 Laptop GPU |

Training settings: 1,000 / 200 / 200 samples, batch 4, 20 epochs, learning rate 0.001, split
seed 42. The error does not change between the two grids (the difference is below 0.00001).

## Limitations

- Three FNO settings were tried, but the U-Net got one setting in the main comparison, so
  tuning was not equal (see `report_notes.md`, section 6).
- 20 epochs, 1,000 training samples and three seeds only.
- Trained on a GPU. The U-Net runs in [02](02_unet_experiments.md) were trained on a CPU, so
  training times cannot be compared.

## Related files

- Evaluation of these checkpoints: [04 Evaluation](04_evaluation_and_comparison.md)
- Smoke test: [`tests/02_smoke_test_fno.ipynb`](../../tests/02_smoke_test_fno.ipynb)
- The U-Net it is compared with: [01 U-Net model](01_unet_model.md)
