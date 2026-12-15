# 00 - Shared data and training

| | |
|---|---|
| **Owner** | Yuvin Mahawatta (FNO member 2, shared data and training owner) |
| **Files** | `notebooks/00_shared_data_and_training.ipynb`, `tests/00_smoke_test_shared.ipynb` |
| **Status** | Done - checks pass on the real data |
| **Depends on** | The two dataset files in `data/raw/` (see [`data/README.md`](../../data/README.md)) |
| **Used by** | Every other notebook loads it with `execute_notebook` |

## What this does

This is the one pipeline that both the U-Net and the FNO use. It loads the data, makes the
train, validation and test split, downsamples to 64 x 64, normalises, computes the loss and runs
the training loop. Because everyone calls the same code, the two models are treated exactly the
same way, which is what makes the comparison fair.

## What Yuvin did

- **Dataset inspection** (section 2): file keys, shapes, types and value ranges, with plots of
  input against output.
- **Saved split** (section 3): shuffles the 10,000 training samples with a fixed seed and saves the
  sample numbers as JSON, so every run and every model gets the same samples.
- **Downsampling dataset** (section 4): `FieldDataset` takes `[::2, ::2]` to go from 128 x 128 to
  64 x 64.
- **Normaliser** (section 5): `FieldNormalizer` is fitted on the training samples only and saved.
- **Loaders** (section 6): `make_pt_loaders` builds the train, validation, `test_64` and `test_128`
  loaders.
- **Loss and evaluation** (section 7): `relative_l2_per_sample` and `evaluate_model`, in physical
  units.
- **Trainer** (section 8): `train_model` with Adam, a cosine schedule, a best-validation
  checkpoint, a last-epoch checkpoint and resume. `save_history_csv` writes the curves.
- **Helpers for other notebooks** (section 9): synthetic loaders, `TensorPairDataset` and
  `time_inference`.

## How to run

1. Put the dataset in `data/raw/` and select the project's Python environment.
2. Open the notebook and **Run All**. The checks run only when the notebook is opened directly.
   Other notebooks load it silently with `execute_notebook`.
3. Check the last cells print `Loader checks passed` and `Loss and evaluation checks passed`.

Use it from another notebook like this:

```python
loaders, normalizer, split = make_pt_loaders(train_file, test_file, cfg)  # returns THREE values
history = train_model(model, loaders, normalizer, cfg, checkpoint_path)
```

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | `nsforcing_train_128.pt`, `nsforcing_test_128.pt` | `data/raw/` |
| Output | Split file `split_seed42_train1000_val200_test200.json` | `data/processed/` |
| Output | Normaliser file `normalizer_seed42_train1000.json` | `data/processed/` |
| Output | Best and last checkpoints from `train_model` | `results/checkpoints/` |
| Output | Training history CSV from `save_history_csv` | `results/histories/` |

## Results

There are no model results here. The built-in checks give:

| Check | Result |
|---|---|
| Loader shapes for 1,000 / 200 / 200 samples, batch 4 | `train` 250 batches, `val` 50, `test_64` 50, `test_128` 100 (batch 2) |
| Loss on known values | identical fields give 0, 1.1 x the field gives 0.1, zeros give 1 |
| A model that predicts zero | mean error 1.0 |
| Saved split and normaliser | match the files on disk |

## Limitations

- **One seed key does two jobs.** `make_pt_loaders` reads `cfg["seed"]` to choose the split, and
  `train_model` reads the same key as the training seed. To repeat training with new seeds on
  the **same** split, call `make_pt_loaders` once with the split seed, then pass a different
  `seed` to `train_model` (notebooks 02 and 03 do this).
- `DEFAULT_CONFIG` has `epochs = 10`. The reported U-Net and FNO runs override it to 20.
- Only the first 200 of the 2,000 test samples are used.

## Related files

- Dataset page: [`data/README.md`](../../data/README.md)
- Smoke test: [`tests/00_smoke_test_shared.ipynb`](../../tests/00_smoke_test_shared.ipynb)
- Fair-comparison rules: [main README](../../README.md#fair-comparison-rules)
