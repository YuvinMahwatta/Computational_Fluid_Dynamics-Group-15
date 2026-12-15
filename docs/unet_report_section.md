# Report section: U-Net method, configurations and experiments

| | |
|---|---|
| **Owner** | Senuli Wickramage (U-Net member 2) |
| **Files** | `docs/unet_report_section.md`, `notebooks/02_unet_experiments.ipynb` |
| **Status** | Done - text for the report, based on real results |
| **Depends on** | The trained U-Net runs from notebook 02 and the FNO numbers in `report_notes.md` |
| **Used by** | The written report |

All numbers come from `notebooks/02_unet_experiments.ipynb` (real data). The FNO numbers are
copied from `report_notes.md` for comparison. The module page is
[`modules/02_unet_experiments.md`](modules/02_unet_experiments.md).

## 1. The U-Net in simple terms

The U-Net treats the forcing field like an image and predicts the vorticity field, which has
the same size. It has two halves:

- The **encoder** applies 3x3 filters and halves the grid step by step (64 -> 32 -> 16 -> 8 -> 4),
  so deeper layers see larger flow patterns.
- The **decoder** doubles the grid back up. **Skip connections** copy the encoder output of
  each level into the decoder, so small details are not lost.

Two choices suit this problem. **Circular padding** wraps the edges of the field around,
because the flow domain is periodic (the right edge continues from the left edge). **Batch
normalisation and ReLU** follow every convolution. The model is in
`notebooks/01_unet_model.ipynb`.

## 2. Configurations tried

All three have 4 levels. Only the width (base channels) changes, so the model size is the only
thing being tuned.

| Configuration | Base channels | Parameters |
|---|---:|---:|
| unet_base4 | 4 | 122,021 |
| unet_base6 | 6 | 273,919 |
| unet_base8 | 8 | 486,409 |

For comparison, the FNO candidates had 64,377 to 144,565 parameters, and the chosen FNO has
131,961.

## 3. How the experiments were run

The U-Net used the same data pipeline, loss, optimiser and schedule as the FNO.

| Setting | Value |
|---|---|
| Data split | split seed 42: 1,000 train / 200 validation / 200 test samples |
| Training grid | 64 x 64 (every second point of the 128 x 128 data) |
| Test grids | 64 x 64 and 128 x 128, with no retraining |
| Loss | relative L2 error in physical units |
| Optimiser | Adam, learning rate 0.001, cosine schedule |
| Batch size, epochs | 4, 20 |
| Normalisation | fitted on the training samples only |

The **split seed** (which samples are used) is kept fixed. Only the **training seed** (starting
weights and batch order) changes between repeats. Notebook 02 builds the data loaders once with
split seed 42 and calls `seed_everything(seed)` before building each model. Without this,
changing the seed would also change the data split.

**Steps.** (1) Train base 4, 6 and 8 with training seed 42 and choose by **validation** error.
The test set was not used to choose. (2) Train the chosen size with seeds 42, 43 and 44.
(3) Test the best-validation checkpoint of each run on both grids.

## 4. Tuning results (training seed 42)

| Configuration | Best validation error | Best epoch |
|---|---:|---:|
| base 4 | 0.1405 | 20 |
| base 6 | 0.1108 | 20 |
| **base 8** | **0.1020** | 20 |

All curves went down with no NaN values, and the validation error stayed close to the training
error, so there was no sign of overfitting. The best epoch was the last one for every size, so
all three may still improve with more epochs.

## 5. Final results (3 seeds, mean +/- sample standard deviation)

| | U-Net base 8 | U-Net base 4 | FNO |
|---|---:|---:|---:|
| Parameters | 486,409 | 122,021 | 131,961 |
| Test error, 64 x 64 | 0.1006 +/- 0.0013 | 0.1485 +/- 0.0224 | 0.1289 +/- 0.0036 |
| Test error, 128 x 128 | 0.5156 +/- 0.0080 | 0.5236 +/- 0.0061 | 0.1289 +/- 0.0036 |
| Change from 64 to 128 | +0.4151 +/- 0.0067 | +0.3751 +/- 0.0260 | 0.0000 |

Per seed (42, 43, 44), test error on 64 x 64: base 8 = 0.1005, 0.0993, 0.1019;
base 4 = 0.1381, 0.1742, 0.1332. On 128 x 128: base 8 = 0.5150, 0.5080, 0.5239;
base 4 = 0.5194, 0.5208, 0.5307.

The base 4 results agree with the earlier GPU runs in `report_notes.md` (0.1489 and 0.5246).
This is a useful check that both used the same split and settings.

## 6. What we observed

- **On the training grid, a wider U-Net is better and steadier.** Base 8 is clearly better than
  base 4 and varies very little between seeds. Base 4 varies more, and its seed 43 is the worst
  run (0.1742).
- **Base 8 is more accurate than the FNO on 64 x 64** (0.101 against 0.129), but it has about 3.7
  times as many parameters. Base 4 has a similar size to the FNO and is less accurate.
- **On 128 x 128 every U-Net fails in the same way.** The error is about 0.52 for both sizes, so
  adding width does not fix it. The FNO's error does not change.
- **The prediction figures** (`results/figures/unet_3_*` and `unet_4_*`) show the large vortices
  in about the right places on 128 x 128, but with the wrong shape and strength.
- **A likely reason, which we did not test:** the 3x3 filters are learned in grid cells. On the
  finer grid each cell is half the size, so the filters cover half the physical area and the
  network sees the flow at a scale it was not trained on.

## 7. Limitations

- **Model size is not matched in the main U-Net result.** The validation winner (base 8) is much
  larger than the FNO. We report both base 8 and base 4 so the reader can see the effect.
- **Tuning was small.** Only three widths were tried, with one seed and one depth. The U-Net
  was not tuned for the learning rate or the number of epochs.
- **Training ran on a CPU** (Intel laptop). The FNO was trained on an RTX 4060 Laptop GPU, so
  the training times cannot be compared. The accuracy results do not depend on the device.
- **20 epochs only.** The best epoch was the last one in every tuning run, so both models may be
  slightly under-trained.
- **1,000 training samples** were used, although the training file has 10,000, and only 200 of the
  2,000 test samples were used.
- **Three seeds** give only a rough idea of the spread between training runs.
- **The 128 x 128 result is a test without retraining.** It does not show how well a U-Net would
  work if it were trained on 128 x 128.
- **Inference times** are measured in notebook 04 on one computer, not in this section.
