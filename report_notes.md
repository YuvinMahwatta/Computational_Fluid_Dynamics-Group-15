# Report notes: how we compare the U-Net and the FNO

| | |
|---|---|
| **Owner** | Hashan Kumara (FNO member 3, evaluation and integration) |
| **Files** | `report_notes.md`, `notebooks/04_evaluation_and_comparison.ipynb` |
| **Status** | Done - final real-data results are in section 5 |
| **Depends on** | The trained U-Net and FNO checkpoints and notebook 04 |
| **Used by** | The written report |

## What this does

These notes explain our evaluation method in simple English: how we measure error, time and
model size, why the comparison is fair, the final results and the limitations. The method is in
`notebooks/04_evaluation_and_comparison.ipynb`. Section 5 holds the final results on the real
data.

**The task:** both models get a force field and predict the vorticity field (how much the
fluid spins at each point). Both are trained on a 64 x 64 grid and tested on 64 x 64 and
128 x 128 grids.

## 1. How we measure relative L2 error

For each test sample, we compare the prediction with the true answer:

$$\text{relative } L_2 = \frac{\lVert \text{prediction} - \text{target} \rVert_2}{\lVert \text{target} \rVert_2}$$

In words: the size of the mistake divided by the size of the true answer.

- **0** means a perfect prediction.
- **About 1** means no better than predicting zero everywhere.
- Lower is better.

The steps are:

1. Run the model on every test sample.
2. Change the prediction and the target back to physical units.
3. Calculate one error for each sample.
4. Report the mean and the standard deviation of these errors.

As a check, we send a "perfect model" through the same code. Its error must be exactly 0.

We report two different standard deviations, and they must not be mixed up:

| Name in the code | What it shows |
|---|---|
| `rel_l2_std` | How much the error changes between test samples, for one trained model |
| `rel_l2_std_across_seeds` | How much the mean error changes between training runs |

## 2. How we measure inference time

Inference time is how long a trained model takes to make one prediction. We report it in
milliseconds per sample.

1. **One sample at a time.** The batch size is 1 for both models and both grids.
2. **Warm-up first.** The model runs 5 times before timing, because the first runs are often slower.
3. **Wait for the GPU.** The GPU works in the background, so we wait for it to finish before
   we start and stop the timer.
4. **Repeat.** One trial is the average of 20 runs. We do 5 trials and report their mean and
   standard deviation.

We time only the model itself. Loading the data, normalising it and training are not included.
We also save the name of the device, because times from different computers cannot be compared.

## 3. How we count parameters

Parameters are counted as trainable real numbers. A complex weight counts as two.

This matters because the FNO has complex weights, and each one stores two real numbers (a real
part and an imaginary part). Counting it as one would make the FNO look smaller than it is.
The U-Net has only real weights, so this rule does not change its count.

## 4. Why the comparison is fair

**Both models are measured by the same code:**

- They use the same error formula, timer and parameter count.
- They are tested on the same samples. The code also checks that the 64 and 128 test sets
  contain the same samples in the same order, and stops if they do not.
- For each run, we test the weights with the lowest validation error, not the last epoch.
- The code checks that each checkpoint was trained with the same normalisation as the test data.
- Several training seeds are combined, so one lucky or unlucky run does not decide the result.
- The code refuses to combine times from different devices, or synthetic and real results.

**Both models are designed to be trained in the same way:**

- They share the same data loader, normalisation, loss, optimiser and learning-rate schedule.
- Both final models used the same training settings (see section 5).
- The tuning was not equal: we tried three FNO settings but only one U-Net setting (see section 6).

**The team must still check these points, because the code does not enforce them:**

- [ ] Both models use the same training and validation samples. The FNO notebook keeps the data
      split fixed when the training seed changes. The U-Net runs must use the same fixed split.
- [ ] Both models use the same number of training samples, epochs, batch size and seeds.
- [ ] Settings are chosen with validation data only, never with test data.
- [ ] All final times are measured on one agreed computer.
- [ ] The report gives the parameter count of both models. The U-Net candidates use base channels
      4, 6 and 8 (122,021, 273,919 and 486,409 parameters). The FNO candidates have 64,377,
      131,961 and 144,565 parameters. The team should pick a final U-Net and a final FNO that
      are close in size.

## 5. Final results on the real data

| | U-Net | FNO |
|---|---|---|
| Settings | 4 base channels, 4 levels | 12 x 12 modes, 16 channels, 3 layers |
| Relative L2 error, 64 x 64 | 0.1489 ± 0.0245 | **0.1289 ± 0.0036** |
| Relative L2 error, 128 x 128 | 0.5246 ± 0.0058 | **0.1289 ± 0.0036** |
| Change from 64 to 128 | +0.3757 ± 0.0291 | 0.0000 ± 0.0000 |
| Parameters | 122,021 | 131,961 |
| Time per sample, 64 x 64 | 3.55 ± 0.13 ms | **3.02 ± 0.15 ms** |
| Time per sample, 128 x 128 | 3.65 ± 0.15 ms | **2.80 ± 0.04 ms** |
| Training time per run | 108.7 ± 5.8 s | 40.6 ± 1.6 s |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

How to read the table:

- The errors, the change and the training time are the mean of three training runs (seeds 42, 43
  and 44). The number after ± is the sample standard deviation across the three seeds.
- The change is the 128 error minus the 64 error. A positive number means the error is larger on
  the 128 grid. The FNO change is smaller than 0.00001.
- The times per sample are the average of 3 evaluation runs with batch size 1, all on this one
  laptop. Each run uses all three seeds. The number after ± is the sample standard deviation across
  the 3 runs. All the values are in `results/metrics/real_timing_runs.csv`.

Both models used the same data split (split seed 42), 1,000 training samples, 200 validation
samples, 200 test samples, batch size 4, 20 epochs and a learning rate of 0.001. They were trained
only on the 64 x 64 grid.

What the results show:

- **On 64 x 64, the FNO has a slightly lower mean error.** It was better for seeds 42 and 43. For
  seed 44 the two models were almost equal (U-Net 0.1320, FNO 0.1326).
- **On 128 x 128, the FNO is much better.** Its error stays the same, but the U-Net error rises to
  about 0.52. A likely reason is that the U-Net filters cover a smaller area of the flow on the finer
  grid. We did not test this reason.
- **The U-Net changes more between training runs on 64 x 64.** Its errors were 0.138, 0.177 and 0.132.
- **The FNO was faster on this laptop.** It took about 15% less time per sample on 64 x 64 and 23%
  less on 128 x 128. It was faster in all 3 runs on both grids.

## 6. Limitations

**Limits of the final comparison**

- **Tuning was not equal.** We tried 3 FNO settings and kept the one with the lowest validation
  error. We trained only 1 U-Net setting, chosen because its size is close to the FNO. A tuned U-Net
  might do better.
- **We used only 1,000 training samples**, but the training file has 10,000. With more data, the
  errors and the gap between the models could change.
- **We trained for only 20 epochs.** Longer training could change the results.
- **Three seeds are few.** The difference on 64 x 64 is small compared with how much the U-Net
  changes between seeds, so it is not strong evidence that the FNO is better on that grid.
- **We tested only 200 of the 2,000 samples** in the test file.
- **Both models were trained only on 64 x 64.** The U-Net result on 128 x 128 does not show how well
  it would work if it were trained on 128 x 128.
- **The times per sample are only for one laptop and batch size 1.** The 3 runs were close to each
  other, but earlier single runs on the same laptop gave different times (2.4 to 3.9 ms for the FNO
  on 64 x 64). Another computer or a larger batch size could change which model is faster.
- **Training time is also for one laptop GPU.** It includes the validation after each epoch.

**About the code and the synthetic results**

- Notebook 04 also runs on synthetic data. Those results show that the code works. They do not show
  which model is better, so they must not be reported.
- The first FNO results on 128 x 128 were wrong because of an inverse FFT problem on the GPU. This is
  fixed in notebook 03. The GPU and the CPU now give the same errors for both models.
- Notebook 04 now runs from start to finish with the updated notebook 00. Sections 1 and 2 match
  the error and timing functions in that version.
- If the official `neuralop` package is missing, the code can use a simple test-only FNO. Its
  results must never be reported.

**Limits of the synthetic data in notebook 04**

- It is made from simple waves, not from a fluid simulation.
- Its 64 grid is every second point of its 128 grid, so the two line up. But the waves are too
  simple to show how well a model works at a new resolution of real flow.

**Limits of the method**

- Relative L2 gives one number for the whole field. It can hide large mistakes in small areas.
- We test only two grid sizes, so we cannot make claims about other resolutions.
- The dataset covers one type of problem: 2D flow with repeating edges, one Reynolds number and
  one final time. The results may not apply to other flows.
- A few seeds give only a rough idea of how much training runs differ.
- Times depend on the computer and the batch size. Larger batches could change which model is faster.
- We do not time a traditional solver, so we cannot say how much faster the models are than one.

## Related files

- Module page for the evaluation notebook: [`docs/modules/04_evaluation_and_comparison.md`](docs/modules/04_evaluation_and_comparison.md)
- Results of the other U-Net sizes (base 6 and base 8) and the CPU runs: [`docs/unet_report_section.md`](docs/unet_report_section.md)
- The dataset: [`data/README.md`](data/README.md)
