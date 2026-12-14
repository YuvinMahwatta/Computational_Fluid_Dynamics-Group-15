# 07 - Poseidon foundation model (extra implementation)

| | |
|---|---|
| **Owner** | Onara Gamage |
| **Files** | `notebooks/07_poseidon_foundation_model.ipynb`, `requirements-poseidon.txt` |
| **Status** | In progress - code written and a quick test passed; the full runs and results are pending |
| **Depends on** | Notebooks 00 and 04, a separate Python environment, and a GPU |
| **Used by** | The report, as an extra "newest era" model beside the U-Net and FNO |

## What this does

This notebook adds a third, newer kind of model: a PDE **foundation model**. Poseidon
(Herde et al., 2024) was pretrained on many different flow problems and can then be fine-tuned
on a new task with a little data. The notebook fine-tunes the smallest version, **Poseidon-T**
(20,742,962 parameters), on our forcing-to-vorticity task, using the same data, split, loss,
trainer and evaluation as the U-Net and FNO.

## What Onara did

- **Wrapper:** builds Poseidon-T for one input channel, one output channel and no time input. The
  first layer, the last layer and the normalisation layers are replaced and trained from the
  start, and the pretrained attention layers are kept. `model(x)` behaves like the other
  models, so the shared trainer works unchanged.
- **Same data:** `make_pt_loaders` with split seed 42 gives the same 1,000 / 200 / 200 samples.
  Only `train_resolution` is set to 128.
- **Fine-tuning and evaluation** with the shared `train_model` and evaluator, saving the time,
  parameters, device and library versions of each run like the FNO runs.
- **From-scratch option:** the same model with random weights, to check how much the pretraining
  helps.
- **Separate environment:** `requirements-poseidon.txt`, because Poseidon pins old library
  versions that would break the main environment.
- **Honesty notes** about what is different (below) and the licences of the reused code.

## How to run

1. Create the separate environment as described at the top of `requirements-poseidon.txt`. Do not
   install it into the main `.venv`.
2. In the Settings cell, run one stage at a time on the GPU laptop:
   1. `RUN_TRAINING = True`: fine-tune for each seed in `TRAINING_SEEDS` (about 22 minutes per seed).
   2. `RUN_TRAINING = False`, `RUN_EVALUATION = True`: test the saved checkpoint on the 200 test
      samples.
   3. Optional: `RUN_FROM_SCRATCH = True` with steps 1 and 2.
3. Set all three flags back to `False`, save **without running again** so the outputs stay, and
   commit.

## Inputs and outputs

| | Item | Where |
|---|---|---|
| Input | The two dataset files | `data/raw/` |
| Input | Pretrained weights `camlab-ethz/Poseidon-T` | Downloaded from Hugging Face (CC BY-NC 4.0) |
| Output | Fine-tuned checkpoints, histories and run records | `results/` (not in Git) |

## Results

**No results yet.** The results table in the notebook is still empty. The quick test (100
samples, 1 epoch) passed. The full 20-epoch fine-tuning, the evaluation and the timing have not
been run and saved.

## Limitations

These are also written in the notebook and must be repeated in the report:

- **Not a resolution-transfer test.** Poseidon is fine-tuned and tested on 128 x 128, its
  pretraining grid. The U-Net and FNO were trained on 64 x 64.
- **About 160 times bigger** than the U-Net and FNO, and pretrained on a lot of extra data.
- **A different learning rate** (0.0001, as usual for fine-tuning) from the 0.001 used by the others.
- **No tuning:** one Poseidon setting only, while the U-Net and FNO had up to three.
- **Smallest model, 20 epochs.** In the test run the validation error was still falling.
- Times are comparable with the other models only if all are timed on the same laptop.
- The Poseidon code has no licence file, so it is used for academic coursework only, with citation.

## Related files

- Evaluation functions it reuses: [04 Evaluation](04_evaluation_and_comparison.md)
- The other two models: [01 U-Net](01_unet_model.md) and [03 FNO](03_fno_model_and_training.md)
- Reference: Herde, M. et al. (2024) Poseidon: Efficient Foundation Models for PDEs. NeurIPS 2024.
