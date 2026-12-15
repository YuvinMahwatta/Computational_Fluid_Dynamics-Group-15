# 08 - Poseidon evaluation

| | |
|---|---|
| **Owner** | Senuli Wickramage |
| **Files** | `notebooks/08_poseidon_evaluation.ipynb`, `tests/05_smoke_test_poseidon_evaluation.ipynb` |
| **Status** | Code complete and tested on stand-in models; ready to run on Praveen's seed 42 checkpoint on the RTX laptop |
| **Depends on** | Notebooks 00 (data, trainer), 04 (evaluation functions) and 07 (Poseidon model and checkpoints) |
| **Used by** | The report, for the Era 5 (Poseidon) results |

## What this does

This notebook evaluates Poseidon-T, the newest model in the project, the **same way notebook 04
evaluates the U-Net and the FNO**. It copies no evaluation code: it loads notebook 04 and calls
its functions, so all three models are measured identically. It also adds two checks that only
make sense for a foundation model: whether the pretraining helps, and how well it does with less
training data.

## What Senuli did

- **Same evaluation as notebook 04:** the same 200 test samples (split seed 42), relative L2 error
  in physical units, time per sample with batch size 1, and parameter counts. The team trained
  Poseidon with seed 42 only; the code also combines seeds 43 and 44 if they are trained. The result rows have the same columns as notebook 04, so Hashan's
  `combine_seeds`, `save_comparison_csv` and `print_comparison` are reused unchanged.
- **Safety checks:** every run record must use split seed 42, the 128 x 128 grid and 200
  validation and test samples. The normaliser in each checkpoint must match the data.
- **Three-model table:** Poseidon next to the U-Net and FNO results from notebook 04, on the
  128 x 128 test. A `trained_on` column shows that the U-Net and FNO were trained on 64 x 64.
  It warns if times come from different laptops.
- **Pretrained vs from scratch:** compares the fine-tuned model with the same model trained from
  random weights (notebook 07's `RUN_FROM_SCRATCH` run).
- **Optional low-data runs:** fine-tunes on the first 100 or 250 of the same training samples,
  with the validation and test samples unchanged.
- **Five figures:** error at 128 x 128, error against model size, pretrained vs scratch curves,
  error against training samples, and one test sample with predictions and error maps.
- **Smoke test** (`tests/05`): runs every step with tiny stand-in models and synthetic data in a
  temporary folder, so it works without Poseidon, the real data or a GPU.

## How to run

On the RTX laptop, in the Poseidon environment (`requirements-poseidon.txt`):

1. Train in notebook 07 first. Done: Praveen's seed 42 run, saved as
   `poseidon_t_rerun_20261215_134148_seed42` (notebook 08 already uses this name). Optional:
   `RUN_FROM_SCRATCH = True` for the from-scratch run.
2. Optional: `RUN_LOW_DATA_TRAINING = True` in notebook 08 for the low-data runs.
3. Copy notebook 04's `results/metrics/real_combined.csv` and `results/metrics/real_examples/` to
   the same laptop, for the three-model table and figure.
4. Set `RUN_EVALUATION = True` and run the notebook.
5. Set the switches back to `False`, save, and commit the notebook with its outputs. Never commit
   checkpoints.

To check the code anywhere, run `tests/05_smoke_test_poseidon_evaluation.ipynb`.

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | Poseidon checkpoints and run records from notebook 07 | `results/checkpoints/`, `results/histories/` |
| Input | U-Net and FNO results from notebook 04 (optional) | `results/metrics/real_combined.csv`, `results/metrics/real_examples/` |
| Output | Per seed, per sample and combined results | `results/metrics/poseidon_*.csv` |
| Output | Three-model table on 128 x 128 | `results/metrics/poseidon_vs_unet_fno_128.csv` |
| Output | Five figures | `results/figures/poseidon_*.png` |

## Results

**Not run yet.** Notebook 08 still has to be run on the RTX laptop, where Praveen's checkpoint is.
The smoke test numbers come from stand-in models and mean nothing. Notebook 07's own test of the
seed 42 run gave a relative L2 error of 0.0581 on the 128 x 128 test (see
[07](07_poseidon_foundation_model.md)).

## Limitations

- **Compared on 128 x 128 only.** Poseidon was trained on that grid, while the U-Net and FNO had to
  generalise from 64 x 64. A lower Poseidon error there does not show better resolution transfer.
- **About 160 times more parameters,** and pretrained on other flow data. It is a comparison of
  accuracy against cost, not of equal-sized models.
- **One seed only** (42), so there is no spread across training runs for Poseidon, while the
  U-Net and FNO results are means of three seeds.
- A different learning rate (0.0001) and no tuning, as in notebook 07.
- The low-data runs keep the normaliser fitted on all 1,000 training samples.
- Times can only be compared when all models were timed on the same laptop.

## Related files

- The model and training: [07 Poseidon foundation model](07_poseidon_foundation_model.md)
- The evaluation it reuses: [04 Evaluation and comparison](04_evaluation_and_comparison.md)
- The shared pipeline: [00 Shared data and training](00_shared_data_and_training.md)
