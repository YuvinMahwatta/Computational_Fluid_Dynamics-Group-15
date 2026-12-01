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
5. Run `notebooks/05_run_complete_project.ipynb` in its default smoke mode.
6. Inspect the real dataset keys and update only the configuration passed to
   `make_pt_loaders`.
7. Run a 1,000-sample pilot before the full experiment.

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

The synthetic data pipeline, U-Net shapes, FNO interface, relative-L2 evaluation,
timing and complete integration flow have CPU smoke tests. Real-data training is
blocked until the dataset is downloaded and its actual tensor keys are confirmed.
