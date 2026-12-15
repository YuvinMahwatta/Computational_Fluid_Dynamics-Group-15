# 05 - Integration, tests and helper scripts

| | |
|---|---|
| **Owner** | Shared. Notebook 05 and the two data scripts are by Hashan Kumara; the smoke tests were written by several members |
| **Files** | `notebooks/05_run_complete_project.ipynb`, `tests/`, `make_synthetic_ns.py`, `compare_data.py`, `scripts/package_unet_checkpoints.py` |
| **Status** | Done - every smoke test and notebook 05 run without errors |
| **Depends on** | Notebooks 00, 01, 03 and 04 |
| **Used by** | Everyone, before running a real experiment |

## What this does

This page covers the parts that tie the project together and prove that it works: the
integration notebook, the smoke tests, and the small scripts around the data and the
checkpoints. The smoke tests use **synthetic** data and tiny models, so they check the code, not
the accuracy of the models.

## What each person did

| Person | Contribution |
|---|---|
| Hashan Kumara | Notebook 05 (smoke mode and real mode); `make_synthetic_ns.py`; `compare_data.py`; the evaluation smoke test |
| Praveen Lakshitha | The first version of the notebook pipeline and smoke tests; the FNO smoke test and its loader fix |
| Onara Gamage | Fixes that let notebooks 02 and 05 and the U-Net smoke test load from VS Code |
| Yuvin Mahawatta | The shared-pipeline smoke test |
| Senuli Wickramage | The U-Net experiments and Poseidon evaluation smoke tests; `scripts/package_unet_checkpoints.py` |

## How to run

Run these in order. Each should finish without an error.

1. `tests/00_smoke_test_shared.ipynb`
2. `tests/01_smoke_test_unet.ipynb`
3. `tests/02_smoke_test_fno.ipynb`
4. `tests/03_smoke_test_evaluation.ipynb`
5. `tests/04_smoke_test_unet_experiments.ipynb`
6. `tests/05_smoke_test_poseidon_evaluation.ipynb`
7. `notebooks/05_run_complete_project.ipynb` with `SMOKE_MODE = True` (the default).

For real results set `SMOKE_MODE = False` in notebook 05. This runs Step 10 of notebook 04: it
loads the trained checkpoints and tests them on the real data. It does not train.

### The smoke tests

| Test | Checks | Covers |
|---|---|---|
| `00_smoke_test_shared` | Loader shapes, split, normaliser, loss and trainer | [00](00_shared_data_and_training.md) |
| `01_smoke_test_unet` | U-Net output shape at 64 and 128 | [01](01_unet_model.md) |
| `02_smoke_test_fno` | FNO interface and shapes | [03](03_fno_model_and_training.md) |
| `03_smoke_test_evaluation` | Error, timing and the comparison table | [04](04_evaluation_and_comparison.md) |
| `04_smoke_test_unet_experiments` | A U-Net run saves its files, reloads, is seeded and is not overwritten | [02](02_unet_experiments.md) |
| `05_smoke_test_poseidon_evaluation` | Every step of the Poseidon evaluation, with stand-in models: record checks, low-data runs, tables and the five figures | [08](08_poseidon_evaluation.md) |

### The helper scripts

Run these from the project folder.

| Script | What it does | Command |
|---|---|---|
| `make_synthetic_ns.py` | Makes practice Navier-Stokes data with the same format as the real data. **Not the real data.** | `python make_synthetic_ns.py --train 1200 --test 200` |
| `compare_data.py` | Compares real and synthetic data, and solves the real forcing with our solver to check it | `python compare_data.py` |
| `scripts/package_unet_checkpoints.py` | Zips the trained U-Net files with a checksum list, to share them (checkpoints are not in Git) | `python scripts/package_unet_checkpoints.py --label unet` |

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | Synthetic data made in memory (smoke tests) | Not saved |
| Input | `synthetic_ns_*_128.pt` (only for `compare_data.py`) | `data/raw/` |
| Output | Zip of checkpoints, run records and histories | `results/` or the `--out` folder |

## Results

All five smoke tests and notebook 05 in smoke mode pass on a CPU. The smoke run of notebook 05
trains two tiny models for one epoch and prints four result rows (2 models x 2 grids). Its errors
are about 1.0 because the models are too small to learn, which is expected and not a result.

## Limitations

- The smoke tests do not measure accuracy, and synthetic results must never be reported.
- Notebook 05 uses a test-only FNO in smoke mode. Its numbers must never be reported.
- The real mode needs the checkpoints, which are shared outside Git.

## Related files

- Fair-comparison rules and run order: [main README](../../README.md)
- Dataset page: [`data/README.md`](../../data/README.md)
