# Report notes for U-Net, FNO and Poseidon-T

| | |
|---|---|
| **Owner** | Hashan Kumara (FNO member 3, evaluation and integration) |
| **Results** | [Notebook 08](notebooks/08_poseidon_evaluation.ipynb) contains the final tables and plots. |
| **Inputs** | Notebook 04 evaluates U-Net and FNO. Notebook 07 evaluates Poseidon-T at both fine-tuning resolutions. |
| **Used by** | The written report and comparison dashboard |

## Research question

Given a forcing field, each model predicts the vorticity field at time T = 5 for periodic 2D
Navier-Stokes flow at Reynolds number 500. We test whether the same weights still predict
accurately when the input grid changes from 64×64 to 128×128. We also compare two ways to
produce a 128×128 output from each checkpoint trained or fine-tuned on the coarse grid.

Section 5 reports direct predictions and computation costs. Section 6 reports the paired
interpolation experiment. Both use the same 200 held-out cases.

## 1. How we measure relative L2 error

For each test sample, we compare the predicted vorticity with the solver output in physical units.

$$\text{relative } L_2 = \frac{\lVert \text{prediction} - \text{target} \rVert_2}{\lVert \text{target} \rVert_2}$$

This is the size of the prediction error divided by the size of the target field.

- **0** means a perfect prediction.
- **1** is the relative error of predicting zero everywhere for a nonzero target.
- Lower is better.

### Aggregating the errors

1. Run the model on every test sample.
2. Change the prediction and the target back to physical units.
3. Calculate one error for each sample.
4. Average over 200 cases for each training seed. Report the mean and sample standard deviation (SD) of the three seed means.

As a check, we send a "perfect model" through the same code. Its error must be exactly 0.

The data files distinguish two sources of variation.

| Name in the code | What it shows |
|---|---|
| `rel_l2_std` | How much the error changes between test samples, for one trained model |
| `rel_l2_std_across_seeds` or `std_across_seeds` | How much the mean error changes between training runs |

## 2. How we measure inference time

Inference time is how long a trained model takes to make one prediction. We report it in
milliseconds per sample.

1. **One sample at a time.** We time the first test case at batch size 1 for each model and grid.
2. **Warm-up first.** The model runs 5 times before timing, because the first runs are often slower.
3. **Wait for the GPU.** The GPU works in the background, so we wait for it to finish before
   we start and stop the timer.
4. **Repeat.** One trial is the average of 20 runs. We do 5 trials and report their mean and
   standard deviation.

Notebook 08 reports the mean of the three per-seed inference times on the NVIDIA GeForce
RTX 4060 Laptop GPU. The timer covers the forward pass, including Poseidon's internal resampling.
Data loading, normalisation and the separate output interpolation in section 6 fall outside the timer.

## 3. How we count parameters

Parameters are counted as trainable real numbers. A complex weight counts as two.

This matters because the FNO has complex weights, and each one stores two real numbers (a real
part and an imaginary part). Counting it as one would make the FNO look smaller than it is.
The U-Net has only real weights, so this rule does not change its count.

## 4. Experimental design and model selection

The shared pipeline fixes the split at seed 42 and varies the training seed across 42, 43 and 44.
Each run uses 1,000 training cases, 200 validation cases and the first 200 cases from the separate
test file. We keep every second row and column of each original 128×128 field to form the aligned
64×64 field. The normaliser uses only training data at the training grid.

All runs use relative L2 loss, Adam, cosine learning-rate decay, batches of four and 20 epochs.
We evaluate the checkpoint with the lowest validation error for each run. The three model
families differ in capacity and training history.

- **U-Net.** We tried 4, 6 and 8 base channels. Base 8 had the lowest validation error. We used
  the four-level, base-4 model for the main comparison because its 122,021 parameters are closest
  to the FNO's 131,961. The separate CPU experiment in notebook 02 reports 0.1006 at 64×64 and
  0.5156 at 128×128 for base 8 (486,409 parameters). A wider U-Net can therefore change the
  ranking against FNO at the training grid.
- **FNO.** We tried three configurations. The validation winner used 12×12 Fourier modes, 16
  hidden channels and three layers. Both U-Net and FNO started with a learning rate of 0.001.
- **Poseidon-T.** We fine-tuned pretrained weights at a learning rate of 0.0001. Poseidon-T
  has about 157 times as many parameters as FNO. For a 64×64 input, it uses Fourier resampling
  around its internal 128×128 forward pass. The separate 128×128 fine-tuning runs provide a
  reference for how the training grid affects the results.

## 5. Direct predictions and computation costs

### Accuracy

The bold values mark the lowest errors among the models trained or fine-tuned on 64×64 data. We use the same weights
on both test grids. The final row shows Poseidon-T fine-tuned on 128×128 data, where the
128×128 test measures performance on its fine-tuning grid.

| Model | Training or fine-tuning grid | Relative L2 at 64×64 | Relative L2 at 128×128 | Change, 128 minus 64 |
|---|---:|---:|---:|---:|
| U-Net (base 4) | 64×64 | 0.14738 ± 0.02384 | 0.52250 ± 0.00203 | +0.37512 ± 0.02369 |
| FNO | 64×64 | 0.12886 ± 0.00363 | **0.12886 ± 0.00363** | −2.24e−06 ± 1.79e−06 |
| Poseidon-T | 64×64 | **0.05421 ± 0.00141** | 0.50228 ± 0.09763 | +0.44807 ± 0.09678 |
| Poseidon-T (reference) | 128×128 | 0.05392 ± 0.00184 | 0.05690 ± 0.00226 | +0.00297 ± 0.00186 |

For each seed we subtract the 64×64 mean error from the 128×128 mean error. The last column
reports the mean and sample SD of these paired differences. A positive value means higher error
on the finer grid.

**Poseidon-T had the lowest mean error at 64×64 and FNO had the lowest at 128×128** among
the three models trained or fine-tuned on the coarse grid. FNO's two means look identical at
five decimals. The small decrease is visible in the change column. Poseidon-T had the largest
variation across seeds on the direct 128×128 test after fine-tuning on the coarse grid. Its
three mean errors were 0.50877, 0.59651 and 0.40157.

### Cost on the RTX 4060 Laptop GPU

| Model | Training or fine-tuning grid | Parameters | 64×64 ms/sample | 128×128 ms/sample | Training or fine-tuning seconds/run |
|---|---:|---:|---:|---:|---:|
| U-Net (base 4) | 64×64 | 122,021 | 3.879 | 3.502 | 85.9 ± 2.9 |
| FNO | 64×64 | 131,961 | 2.798 | 2.926 | 41.0 ± 0.9 |
| Poseidon-T | 64×64 | 20,742,962 | 37.873 | 36.206 | 693.4 ± 8.2 |
| Poseidon-T (reference) | 128×128 | 20,742,962 | 36.665 | 35.896 | 1,158.7 ± 10.9 |

The inference columns come from notebook 08. FNO had the lowest mean latency on both grids.
The final column uses `training_seconds` from the matching run histories and reports the mean
± sample SD across seeds, including validation after each epoch. Poseidon-T's cost covers
fine-tuning only. The original pretraining cost is outside this experiment.

## 6. Interpolation experiment

Can we obtain a more accurate fine field by predicting at the training resolution first?
Notebook 08, steps 7–9, evaluates all nine checkpoints trained or fine-tuned at 64×64.
For every seed and case we compare both predictions with the same original 128×128 solver field.

1. **Direct 128×128.** Feed the original forcing field to the checkpoint.
2. **Resize 64 → 128.** Feed the downsampled forcing field to the same checkpoint. Decode
   the 64×64 prediction to physical units, then use periodic bilinear interpolation to fill
   the missing points. The edges wrap around and the original coarse values stay at even indices.

The change below is **resized error minus direct 128×128 error**. Negative values favour
resizing. We show six decimals to make the small difference for FNO visible.

| Model | Direct 128×128 | Resize 64 → 128 | Paired change ± SD | Cases improved by resizing |
|---|---:|---:|---:|---:|
| U-Net | 0.522499 ± 0.002027 | 0.147015 ± 0.023745 | −0.375484 ± 0.023599 | 200 / 200 |
| FNO | **0.128856 ± 0.003634** | 0.128849 ± 0.003638 | −0.000007 ± 0.000006 | 90 / 200 |
| Poseidon-T | 0.502281 ± 0.097631 | **0.053477 ± 0.001193** | −0.448804 ± 0.096819 | 200 / 200 |

For the last column we first average each case's paired differences over seeds, then count
the cases with a negative mean. Resizing helped every case for U-Net and Poseidon-T. FNO's
two methods were nearly tied. Its slight mean improvement over all cases reflects the sizes
of the differences as well as how often resizing helped.

**How much detail does resizing lose?** We also downsampled the true vorticity and interpolated
it back to 128×128. Its mean relative L2 against the original field was **0.007990**. This check
uses the known answer and measures the error introduced by resampling alone. Much of the field
structure survives on the coarse grid for these cases. A low resized error provides limited
evidence about recovering fine details in more complex flows.

The direct test measures how well a checkpoint handles finer inputs. The resize experiment
measures how accurately the model and interpolator together produce a fine output from a coarse
input. Both the input and output processing change, so the comparison cannot isolate the cause
of the direct-transfer errors.

### Result files

Notebook 08 writes the direct results to `results/metrics/three_model_comparison.csv` and
`results/metrics/three_model_resolution_change.csv`. Its `results/metrics/interpolation/` folder
holds the following outputs.

| File | Contents |
|---|---|
| `summary.csv` | Three model summaries with across-seed SDs and case counts |
| `per_seed.csv` | Nine rows, one per model and training seed |
| `per_sample.csv` | 1,800 paired rows covering three models, three seeds and 200 cases |
| `{model}_seed{seed}.npz` | Nine archives with all case errors and matched fields for IDs 0–3 |

## 7. Limitations

- **Scope.** The experiment covers two resolutions, a single periodic 2D flow benchmark, one
  Reynolds number and one final time. A field-wide relative L2 can hide local errors. The
  example maps in notebook 08 show where those errors occur.
- **Sample and training budgets.** We used 1,000 of 10,000 training-file cases for fitting and
  200 of 2,000 test cases for evaluation. More data or longer training could change the rankings.
  Three seeds give a limited estimate of run-to-run variation.
- **Model selection.** The U-Net comparison prioritises a similar parameter count to FNO.
  Poseidon-T has substantially more capacity and external pretraining. These results describe
  the chosen configurations and cannot establish which architecture is universally best.
- **Timing.** Latency depends on the hardware and batch size. The experiment covers one laptop
  GPU at batch size one. A speed-up over a numerical solver would require a matched solver timing.

### Implementation checks

Notebook 03 corrects an inverse FFT issue that affected early GPU results at 128×128. The
benchmark uses the official `neuralop` FNO. The fallback model and synthetic wave tests
serve only to check the pipeline. Notebook 08 checks the original direct scores against
the benchmark before reporting the interpolation results.

## Related files

- [Dataset and split](data/README.md)
- [U-Net tuning and separate CPU experiments](notebooks/02_unet_experiments.ipynb)
- [FNO and periodic interpolation](notebooks/03_fno_model_and_training.ipynb)
- [Baseline evaluation and timing](notebooks/04_evaluation_and_comparison.ipynb)
- [Poseidon-T fine-tuning and evaluation](notebooks/07_poseidon_foundation_model.ipynb)
- [Three-model comparison and interpolation plots](notebooks/08_poseidon_evaluation.ipynb)
