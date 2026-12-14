# Report notes: how we compare the U-Net and the FNO

These notes explain our evaluation method in simple English. They contain no results.
The method is in `notebooks/04_evaluation_and_comparison.ipynb`.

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
- Each model has three candidate settings to try.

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

## 5. Limitations

**Current status**

- Notebook 04 has only been run on synthetic data. Those results show that the code works. They
  do not show which model is better, so they must not be reported.
- Notebook 04 now runs from start to finish with the updated notebook 00. Sections 1 and 2 match
  the error and timing functions in that version.
- The real-data comparison is not done yet. It must use the data split made with seed 42 for both
  models.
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
