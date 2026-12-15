# U-Net vs Fourier Neural Operator for 2D Navier-Stokes

| | |
|---|---|
| **Course** | CM4604 Research Trends, Group 15 |
| **Task** | Predict the vorticity field of 2D incompressible Navier-Stokes flow (Reynolds number 500, time T = 5) from its forcing field |
| **Models** | A periodic U-Net (historic) and a Fourier Neural Operator, FNO (recent), plus an extra Poseidon foundation model |
| **Status** | U-Net and FNO: done. Poseidon: seed 42 fine-tuned and tested; full evaluation (notebook 08) ready to run. Backup demo video: pending |
| **Everything runs from** | Jupyter notebooks in `notebooks/` |

## What this project does

Both models get a forcing field and predict the vorticity field, which shows how much the fluid
spins at each point. Both are trained on a 64 x 64 grid and then tested on 64 x 64 and on a
finer 128 x 128 grid **without retraining**. The main question is which model still works on the
finer grid. All models share one data, training and evaluation pipeline, so the comparison is fair.

## Team and contributions

Each person has one page in [`docs/modules/`](docs/README.md) with the same layout: what they
built, how to run it, results and limitations.

| Person | Role | What they did | Notebook | Page | Status |
|---|---|---|---|---|---|
| Yuvin Mahawatta | FNO member 2: shared data and training | Built the shared pipeline: saved split, 64 x 64 downsampling, normaliser, data loaders, loss, and the trainer with checkpoints and resume | `00` | [00](docs/modules/00_shared_data_and_training.md) | Done |
| Onara Gamage | U-Net member 1; extra model | Built the periodic U-Net with its checks and three sizes near the FNO's size. Wrote the Poseidon foundation-model notebook | `01`, `07` | [01](docs/modules/01_unet_model.md), [07](docs/modules/07_poseidon_foundation_model.md) | `01` done, `07` seed 42 done |
| Senuli Wickramage | U-Net member 2; Poseidon evaluation | Ran the U-Net experiments (tuning, three seeds, figures), and built the demo, a test and the checkpoint packaging script. Built the Poseidon evaluation, which reuses notebook 04 | `02`, `06`, `08` | [02](docs/modules/02_unet_experiments.md), [08](docs/modules/08_poseidon_evaluation.md) | `02` done, video pending; `08` code done, to run on the RTX laptop |
| Praveen Lakshitha | FNO member 1 | Built the official FNO with a GPU fix, tuned it and trained it with three seeds. Ran the Poseidon seed 42 fine-tuning on the RTX laptop | `03`, `07` | [03](docs/modules/03_fno_model_and_training.md) | Done |
| Hashan Kumara | FNO member 3: evaluation and integration | Built the evaluation (error, timing, figures), the integration notebook, the data scripts and the report notes | `04`, `05` | [04](docs/modules/04_evaluation_and_comparison.md), [05](docs/modules/05_integration_tests_and_scripts.md) | Done |

No member should create a separate model-specific data loader, loss, trainer or evaluator.

## Results at a glance

Real data, mean of three seeds, 1,000 / 200 / 200 samples, 20 epochs. Lower error is better.
The full table, how it was measured and all limitations are in [`report_notes.md`](report_notes.md).

| | U-Net (base 4) | FNO |
|---|---|---|
| Relative L2 error, 64 x 64 | 0.1489 | **0.1289** |
| Relative L2 error, 128 x 128 | 0.5246 | **0.1289** |
| Parameters | 122,021 | 131,961 |

The FNO's error does not change on the finer grid, but the U-Net's rises sharply. A wider U-Net
(base 8, 486,409 parameters) reaches 0.1006 on 64 x 64 but still 0.5156 on 128 x 128. Those runs
were trained on a CPU and are described in [02](docs/modules/02_unet_experiments.md). Poseidon-T
(seed 42 only, trained on 128 x 128) reached 0.0581 on the 128 x 128 test, at 35.3 ms per sample
and 20.7 million parameters (see [07](docs/modules/07_poseidon_foundation_model.md)).

## Quick start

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

5. Get the dataset and put the two `.pt` files directly in `data/raw/`
   (see [`data/README.md`](data/README.md)).

The FNO dependency is installed as `neuraloperator` and imported as `neuralop`. The fallback FNO
in notebook 03 exists only for interface smoke tests and must not be used for reported results.
Notebook 07 needs its own environment, described in `requirements-poseidon.txt`.

### Recommended execution order

1. Run `tests/00_smoke_test_shared.ipynb`.
2. Run `tests/01_smoke_test_unet.ipynb`.
3. Run `tests/02_smoke_test_fno.ipynb`.
4. Run `tests/03_smoke_test_evaluation.ipynb`.
5. Run `tests/04_smoke_test_unet_experiments.ipynb`.
6. Run `tests/05_smoke_test_poseidon_evaluation.ipynb`.
7. Run `notebooks/05_run_complete_project.ipynb` in its default smoke mode.
8. Check the real dataset (see [`data/README.md`](data/README.md)).
9. Run a 1,000-sample pilot before the full experiment.

## Repository layout

```text
README.md             this page
report_notes.md       how the models are compared, results and limitations
data/
  README.md           the dataset page
  raw/                downloaded dataset files (ignored by Git)
  processed/          split indices and normaliser state (ignored by Git)
docs/
  README.md           documentation guide and the standard page format
  TEMPLATE.md         blank module page
  modules/            one page per notebook: 00, 01, 02, 03, 04, 05, 07, 08
  unet_report_section.md, demo_script.md, results/, figures/
notebooks/
  00_shared_data_and_training.ipynb
  01_unet_model.ipynb
  02_unet_experiments.ipynb
  03_fno_model_and_training.ipynb
  04_evaluation_and_comparison.ipynb
  05_run_complete_project.ipynb
  06_demo.ipynb
  07_poseidon_foundation_model.ipynb
  08_poseidon_evaluation.ipynb
tests/                smoke tests 00 to 05 (synthetic data, they check the code only)
scripts/              package_unet_checkpoints.py
make_synthetic_ns.py  practice data in the real format (not the real data)
compare_data.py       compares real and synthetic data
requirements.txt, requirements-poseidon.txt
results/              checkpoints, histories, metrics, figures (all ignored by Git)
app/, configs/, src/  empty placeholders
```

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

Smoke tests 00 to 04 in `tests/` and notebook 05 in its default smoke mode pass on both GPU and
CPU. Smoke test 05 (Poseidon evaluation) has been run on CPU only. They use small synthetic data,
so they check the code and not the accuracy of the models.

The real dataset is in use. Its tensor keys are confirmed: `x` is the forcing (input) and `y` is
the vorticity (output). The final U-Net and FNO were each trained on the real data with three
seeds (42, 43 and 44) and tested on the 64x64 and 128x128 grids.

Git ignores the dataset, checkpoints and result files. You need a copy of them to run the real
evaluation in notebooks 04 and 05, to run the demo in notebook 06 or to redraw the figures. The
U-Net checkpoints can be packed with `scripts/package_unet_checkpoints.py`.

## More documentation

Start at the [documentation guide](docs/README.md). It lists every page, who owns it and its
status, and explains the standard format so new pages stay consistent.
