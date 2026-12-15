# 01 - U-Net model

| | |
|---|---|
| **Owner** | Onara Gamage (U-Net member 1) |
| **Files** | `notebooks/01_unet_model.ipynb`, `tests/01_smoke_test_unet.ipynb` |
| **Status** | Done - one optional check pending (see Limitations) |
| **Depends on** | Notebook 00 (shared pipeline) |
| **Used by** | Notebooks 02, 04, 05, 06 call `build_unet()` and read `UNET_CONFIGS` |

## What this does

This is the "historic" model of the comparison: a periodic U-Net. It reads a forcing field and
predicts the vorticity field of the same size. The encoder shrinks the grid to see large flow
patterns, the decoder grows it back, and skip connections keep the fine detail. It must work on
64 x 64 (training) and 128 x 128 (the resolution test).

## What Onara did

- **Project set-up:** the first folder structure and `.gitignore`.
- **The model:** `PeriodicUNet2d` with **circular padding** (the flow domain wraps around at the
  edges), batch normalisation and ReLU. `build_unet(base_channels, levels)` is the one entry
  point the other notebooks use.
- **Three sizes:** `UNET_CONFIGS` with base channels 4, 6 and 8 and 4 levels. They were chosen to
  stay near the FNO's size, so each model gets the same number of tuning tries.
- **Checks:** shape tests at 64 x 64 and 128 x 128, a parameter count for each size, and a
  one-batch overfit test that proves the model and the shared loss are connected correctly.
- **Explanation:** a short section on how the U-Net works and why accuracy may fall on a new grid.
- **Fixes** so the notebook loads from VS Code and from the smoke tests.

## How to run

1. Open `notebooks/01_unet_model.ipynb` and **Run All**. The checks run only when the notebook is
   opened directly.
2. Check the output ends with `All U-Net shape tests passed` and `One-batch test passed`.

Use it from another notebook:

```python
execute_notebook(PROJECT_ROOT / "notebooks" / "01_unet_model.ipynb", globals())
model = build_unet(base_channels=4, levels=4)
```

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | Shared pipeline | Notebook 00 |
| Output | `build_unet`, `UNET_CONFIGS`, `PeriodicUNet2d` | In memory, for other notebooks |

This notebook trains nothing and writes no files.

## Results

| Configuration | Base channels | Levels | Parameters | 64 x 64 shape | 128 x 128 shape |
|---|---:|---:|---:|---|---|
| `unet_base4` | 4 | 4 | 122,021 | Pass | Pass |
| `unet_base6` | 6 | 4 | 273,919 | Pass | Pass |
| `unet_base8` | 8 | 4 | 486,409 | Pass | Pass |

One-batch overfit test (base 4, 200 steps): the relative L2 loss fell from 1.1019 to 0.0834.
For comparison, the FNO sizes tried have 64,377 to 144,565 parameters.

## Limitations

- Only base 4 (122,021 parameters) is close to the FNO's 131,961. Base 6 and 8 are 2 to 3.7 times
  larger.
- The overfit test uses a small **synthetic** batch. Running it once on a real batch is an
  optional check that has not been done.
- The model is a standard U-Net with fixed 3 x 3 filters. It is not designed to change grid size.

## Related files

- Experiments with this model: [02 U-Net experiments](02_unet_experiments.md)
- Smoke test: [`tests/01_smoke_test_unet.ipynb`](../../tests/01_smoke_test_unet.ipynb)
- The FNO it is compared with: [03 FNO](03_fno_model_and_training.md)
