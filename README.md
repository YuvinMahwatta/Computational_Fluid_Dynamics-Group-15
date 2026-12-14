# U-Net vs Fourier Neural Operator for 2D Navier-Stokes

Group 15's CM4604 implementation compares a periodic U-Net with a Fourier Neural
Operator (FNO) under one shared data, training and evaluation pipeline. All project
work is runnable from Jupyter notebooks.

## Member ownership

| Member | Notebook | Responsibility |
|---|---|---|
| U-Net member 1 | `notebooks/01_unet_model.ipynb` | Periodic U-Net architecture, shape tests and parameter count |
| U-Net member 2 | `notebooks/02_unet_experiments.ipynb` | U-Net runs, prediction figures and demo preparation |
| FNO member 1 | `notebooks/03_fno_model_and_training.ipynb` | Official FNO wrapper, configuration, training and checkpoints |
| FNO member 2 | `notebooks/00_shared_data_and_training.ipynb` | Dataset, split, normalisation and shared trainer |
| FNO member 3 | `notebooks/04_evaluation_and_comparison.ipynb` | Metrics, timing, CSV output and resolution comparison |

`notebooks/05_run_complete_project.ipynb` is the integration notebook. No member
should create a separate model-specific data loader, loss, trainer or evaluator.

## Directory layout

```text
data/
  raw/              downloaded Zenodo files (ignored by Git)
  processed/        split indices and normaliser state (ignored by Git)
notebooks/
  00_shared_data_and_training.ipynb
  01_unet_model.ipynb
  02_unet_experiments.ipynb
  03_fno_model_and_training.ipynb
  04_evaluation_and_comparison.ipynb
  05_run_complete_project.ipynb
results/
  checkpoints/      model checkpoints (ignored by Git)
  histories/        training CSV files (ignored by Git)
  metrics/          evaluation CSV files (ignored by Git)
  figures/          plots (ignored by Git)
tests/
  00_smoke_test_shared.ipynb
  01_smoke_test_unet.ipynb
  02_smoke_test_fno.ipynb
  03_smoke_test_evaluation.ipynb
```

## Environment setup

1. Create a project virtual environment.
2. Use the official PyTorch installation selector for a Windows CUDA build:
   <https://pytorch.org/get-started/locally/>.
3. Install the remaining packages:

```powershell
python -m pip install -r requirements.txt
```

4. Verify the notebook kernel:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # Must be True for final training.
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
```

The FNO dependency is installed as `neuraloperator` and imported as `neuralop`.
The fallback FNO in notebook 03 exists only for interface smoke tests and must not
be used for reported results.

## Recommended execution order

1. Run `tests/00_smoke_test_shared.ipynb`.
2. Run `tests/01_smoke_test_unet.ipynb`.
3. Run `tests/02_smoke_test_fno.ipynb`.
4. Run `tests/03_smoke_test_evaluation.ipynb`.
5. Run `tests/04_smoke_test_unet_experiments.ipynb` (notebook 02 on synthetic data, in a
   temporary folder).
6. Run `notebooks/05_run_complete_project.ipynb` in its default smoke mode.
7. Inspect the real dataset keys and update only the configuration passed to
   `make_pt_loaders`.
8. Run a 1,000-sample pilot before the full experiment.

## Running the U-Net experiments (notebook 02)

Set `RUN_MODE` in section 1 of `notebooks/02_unet_experiments.ipynb`. Each stage refuses to
overwrite saved runs.

| `RUN_MODE` | What it does |
|---|---|
| `"off"` | Loads the code only (default). |
| `"check"` | Trains base 4 for 2 epochs on the real data to confirm it runs. Saves nothing. |
| `"tune"` | Trains base 4, 6 and 8 with training seed 42 and chooses by validation error. |
| `"repeat"` | Trains the chosen size with training seeds 42, 43 and 44. |
| `"results"` | Draws the figures from the saved runs. |

The data split uses split seed 42 and stays fixed. Only the training seed changes between
repeats. To repeat a different size, for example the one closest to the FNO, set
`REPEAT_CONFIG = "unet_base4"` and `REPEAT_LABEL = "unet_base4"`.

Other files: `notebooks/06_demo.ipynb` is the live demo, `docs/unet_report_section.md` is the
U-Net report text, `docs/demo_script.md` explains the demo and backup video, and
`scripts/package_unet_checkpoints.py` zips the trained U-Net files to share them.

## Fair-comparison rules

- Use exactly the same split indices for U-Net and FNO.
- Fit global input/output normalisation on training samples only.
- Downsample 128x128 to 64x64 using `[::2, ::2]`.
- Use the same relative-L2 loss, optimiser, schedule, epochs and batch size.
- Give each model the same tuning budget.
- Evaluate both checkpoints through notebook 04.
- Time both models on the same device with GPU synchronisation.
- Report parameter counts and all compute limitations.

## Current test status

The four smoke tests in `tests/` and notebook 05 in its default smoke mode pass on
both GPU and CPU. They use small synthetic data, so they check the code and not the
accuracy of the models.

The real dataset is in use. Its tensor keys are confirmed: `x` is the forcing (input)
and `y` is the vorticity (output). The final U-Net and FNO were each trained on the
real data with three seeds (42, 43 and 44) and tested on the 64x64 and 128x128 grids.

The U-Net experiments in notebook 02 were run on a CPU. Their results, including the base 8
and base 4 comparison, are in `docs/unet_report_section.md`.

The final results are in section 5 of `report_notes.md`, and their limitations are in
section 6. Git ignores the dataset, checkpoints and result files. You need a copy of
them to run the real evaluation in notebooks 04 and 05 or to redraw the figures.
