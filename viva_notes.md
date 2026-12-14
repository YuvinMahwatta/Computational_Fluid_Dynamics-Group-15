# Viva notes: evaluation and integration

My part is notebook 04 (evaluation and comparison) and notebook 05 (running the whole project).

**Status now:** the code works, but the real-data comparison is not done yet. Update question 10
when the real results are ready.

## 1. What was your part of the project?

I wrote the code that compares the U-Net and the FNO. Notebook 04 measures the error, the
prediction time and the number of parameters of both models, then saves the results.

Notebook 05 joins all the parts together. It has two modes:

- **Smoke mode (default):** a quick test with small synthetic data.
- **Real mode:** loads the trained models and tests them on the real data. It does not train.

## 2. What is relative L2 error, and why did you use it?

It is the size of the mistake divided by the size of the true answer. 0 is perfect. About 1 is no
better than predicting zero everywhere.

We divide by the true answer so that samples with strong and weak flow can be compared. We
calculate it in physical units, after undoing the normalisation.

## 3. How did you measure inference time?

I time one sample at a time, for both models and both grids. I do 5 trials and report the mean and
standard deviation. In each trial, the model runs 5 times as a warm-up, then 20 timed runs are
averaged.

The GPU works in the background, so the code waits for it to finish before it stops the timer.
Without this, the time would look too short. Loading data and training are not included.

## 4. Why does a complex weight count as two parameters?

The FNO has complex weights. Each one stores two real numbers: a real part and an imaginary part.
Counting it as one would make the FNO look smaller than it is. The U-Net has only real weights, so
its count does not change.

## 5. How do you make sure the comparison is fair?

Both models use the same test samples, error formula, timer and parameter count. They also share
the same data loader, loss and training function.

The code cannot check everything. The team must make sure that both models use the same data split,
number of epochs and batch size, and that the final models are close in size.

## 6. Why do you test on both 64 x 64 and 128 x 128 grids?

The models are trained only on the 64 grid. Testing on 128 shows if they still work on a finer grid
that they did not see in training.

The code checks that both test sets have the same samples in the same order. So a change in error
comes from the grid, not from different samples.

**If they ask how the models can do this:** the FNO learns weights for wave patterns (Fourier
modes), and these can be used on different grids. The U-Net can also run on 128, but its small
filters then cover a smaller area of the flow, so its error may change.

## 7. Why do you use three training seeds?

One training run can be lucky or unlucky. For the real data we use training seeds 42, 43 and 44 and
report the mean error. There are two standard deviations:

- **Across test samples:** how much the error changes between samples, for one trained model.
- **Across seeds:** how much the mean error changes between training runs.

The data split always uses seed 42, so every run uses the same samples.

## 8. Which saved model do you test, and how do you load it safely?

I test the weights with the lowest validation error, not the ones from the last epoch. The test data
is not used to choose them.

The code builds the model with the same settings as in training, then loads the weights. It stops
if the model size is wrong, if a file is missing, or if the model was trained with a different
normalisation.

## 9. How do you know your evaluation code is correct?

- A perfect model goes through the same code, and its error must be exactly 0.
- The smoke tests check that the results have the right number of rows and no invalid errors.
- The full process was run on synthetic data, from training to saved results.
- The real mode was tested with temporary untrained models. This checks the code, not the accuracy.

## 10. Which model is better, and what are the limits of your work?

We cannot say yet, because the trained models have not been compared on the real test data. The
synthetic results only show that the code works. They are simple waves, not real fluid flow.

Even with real results, there are limits:

- We test one type of flow, one final time and only two grid sizes.
- Three seeds give only a rough idea of how much training runs differ.
- One error number can hide large mistakes in small areas.
- Times depend on the computer. We also did not time a traditional solver, so we cannot say how much
  faster the models are than one.
