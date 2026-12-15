# Dataset: Navier-Stokes forcing to vorticity

| | |
|---|---|
| **Owner** | Praveen Lakshitha wrote the first version; the loader is by Yuvin Mahawatta |
| **Files** | `data/raw/nsforcing_train_128.pt`, `data/raw/nsforcing_test_128.pt` (not in Git) |
| **Status** | Done - file format and tensor keys confirmed on the real files |
| **Depends on** | Nothing. This is the raw input of the whole project |
| **Used by** | `notebooks/00_shared_data_and_training.ipynb`, which every other notebook loads |

## What this is

A 2D incompressible Navier-Stokes benchmark with periodic edges (Reynolds number 500). The
**input** `x` is a forcing field, the push applied to the fluid. The **output** `y` is the
vorticity field at time T = 5, which shows how much the fluid spins at each point. Each field
is an image-like grid. The data comes from the neuraloperator benchmark
(Kossaifi et al., arXiv:2310.00120).

## Get the data

1. Download `nsforcing_128.tgz` (1.45 GB) from the Zenodo record
   <https://zenodo.org/records/12825163>. This is the record the official `neuralop` package
   (version 2.0.0) uses for its Navier-Stokes dataset.
2. Extract it so that both `.pt` files sit **directly** in `data/raw/`:

```powershell
mkdir data\raw
tar -xzf nsforcing_128.tgz -C data\raw nsforcing_train_128.pt nsforcing_test_128.pt
```

The archive also holds two small `._*` files made on a Mac. Naming the two files, as above,
skips them. Git ignores `data/`, so none of this is committed.

## What is inside (checked on the real files)

| File | Key | Shape | Type | Meaning |
|---|---|---|---|---|
| `nsforcing_train_128.pt` | `x` | 10,000 x 128 x 128 | float32 | Forcing (input) |
| `nsforcing_train_128.pt` | `y` | 10,000 x 128 x 128 | float32 | Vorticity (output) |
| `nsforcing_test_128.pt` | `x` | 2,000 x 128 x 128 | float32 | Forcing (input) |
| `nsforcing_test_128.pt` | `y` | 2,000 x 128 x 128 | float32 | Vorticity (output) |

Each file is a Python dictionary with the keys `x` and `y`. There is no channel dimension in the
files. The loader adds one, so models see `[batch, 1, height, width]`. In the first 200 samples
the forcing lies roughly between -0.7 and 0.6 and the vorticity between -3.0 and 3.0.

## How the project uses it

| Step | Rule |
|---|---|
| Training grid | 64 x 64, taken with `[::2, ::2]` from the 128 x 128 fields |
| Test grids | 64 x 64 and 128 x 128, with no retraining |
| Training and validation | 1,000 and 200 samples, chosen from the 10,000 by a shuffle with **split seed 42** |
| Test | The first 200 of the 2,000 test samples |
| Normalisation | Mean and standard deviation fitted on the training samples only |

These rules are in notebook 00, and every model uses them. Do not write a separate loader.

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | The two `.pt` files above | `data/raw/` |
| Output | `split_seed42_train1000_val200_test200.json` (sample numbers) | `data/processed/` |
| Output | `normalizer_seed42_train1000.json` (the four normalisation numbers) | `data/processed/` |

The `data/processed/` files are made the first time notebook 00 runs. They are not committed.

## Limitations

- Only 1,000 of the 10,000 training samples and 200 of the 2,000 test samples are used.
- One problem type: 2D flow with periodic edges, one Reynolds number and one final time.
- `make_synthetic_ns.py` makes practice data in the same format. It is **not** the real data.
  Results on it must never be reported.

## Related files

- Shared pipeline: [`notebooks/00_shared_data_and_training.ipynb`](../notebooks/00_shared_data_and_training.ipynb)
- Module page: [`docs/modules/00_shared_data_and_training.md`](../docs/modules/00_shared_data_and_training.md)
- Real-versus-synthetic comparison: [`compare_data.py`](../compare_data.py)
