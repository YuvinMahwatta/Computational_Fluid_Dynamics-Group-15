# U-Net, Fourier Neural Operator and Poseidon-T for 2D Navier-Stokes

| | |
|---|---|
| **Course** | CM4604 Research Trends, Group 15 |
| **Task** | Predict the vorticity field of 2D incompressible Navier-Stokes flow (Reynolds number 500, time T = 5) from its forcing field |
| **Models** | Periodic U-Net, Fourier Neural Operator (FNO) and the pretrained Poseidon-T foundation model |
| **Status** | Three-seed benchmark and interpolation experiment complete. Backup demo video pending. |
| **Results** | [Notebook 08](notebooks/08_poseidon_evaluation.ipynb) contains the tables and seven plots. |

## What this project does

We predict how much the fluid spins at each point from the force applied to the fluid.
We train U-Net and FNO and fine-tune Poseidon-T on 64×64 fields. We then ask two questions.

1. How well does each checkpoint handle a finer 128×128 input without retraining?
2. Can we get a more accurate 128×128 field by predicting at 64×64 and resizing the output?

We also fine-tune Poseidon-T at 128×128 to measure how the choice of training grid affects its results.

## Team and contributions

Each notebook explains its own steps in markdown cells and short comments above the code.

| Person | Role | What they did | Notebook | Status |
|---|---|---|---|---|
| Yuvin Mahawatta | FNO member 2: shared data and training | Built the shared pipeline: saved split, 64 x 64 downsampling, normaliser, data loaders, loss, and the trainer with checkpoints and resume | `00` | Done |
| Onara Gamage | U-Net member 1 and Poseidon-T implementation | Built and checked three U-Net sizes. Wrote the Poseidon foundation-model notebook | `01`, `07` | Done |
| Senuli Wickramage | U-Net member 2 and Poseidon-T evaluation | Ran the U-Net experiments (tuning, three seeds, figures), and built a test and the checkpoint packaging script. Built notebook 08, which compares the U-Net, FNO and Poseidon from the saved results | `02`, `08` | Done |
| Praveen Lakshitha | FNO member 1 | Integrated the official FNO, fixed the GPU FFT issue, tuned and trained it. Fine-tuned Poseidon-T on both grids with three seeds and added the interpolation experiment | `03`, `07`, `08` | Done |
| Hashan Kumara | FNO member 3: evaluation and integration | Built the evaluation (error, timing, figures), the integration notebook, the data scripts and the report notes | `04`, `05` | Done |

All three models use the shared data and training code in notebook 00 and evaluation helpers in notebook 04.

## Results at a glance

**FNO had the lowest error on direct 128×128 inputs. Poseidon-T had the lowest error when
we resized the 64×64 predictions.** Both findings refer to models trained or fine-tuned on 64×64 data.

We used 1,000 training, 200 validation and 200 held-out test cases, with 20 epochs per run.
The tables report mean relative L2 error ± sample standard deviation across training seeds
42, 43 and 44. Lower is better.

### Direct predictions

| Model | Training or fine-tuning grid | Test at 64×64 | Test at 128×128 | Parameters |
|---|---:|---:|---:|---:|
| U-Net (base 4) | 64×64 | 0.14738 ± 0.02384 | 0.52250 ± 0.00203 | 122,021 |
| FNO | 64×64 | 0.12886 ± 0.00363 | **0.12886 ± 0.00363** | 131,961 |
| Poseidon-T | 64×64 | **0.05421 ± 0.00141** | 0.50228 ± 0.09763 | 20,742,962 |
| Poseidon-T (reference) | 128×128 | 0.05392 ± 0.00184 | 0.05690 ± 0.00226 | 20,742,962 |

The bold values compare the first three rows. We used base 4 because it is closest to FNO in
size. Base 8 won U-Net validation. The reference run tests Poseidon-T on its fine-tuning grid
at 128×128. FNO's mean error fell by about 0.00000224, so both scores round to 0.12886.

For Poseidon-T, 64×64 refers to the grid used for fine-tuning on this task. The model was
pretrained at 128×128 and internally resamples 64×64 inputs to 128×128. The main comparison
therefore measures transfer to a finer input grid **without further training on this task**.

### Interpolation experiment

For the same nine 64×64 checkpoints, we compared direct fine-grid inference with predicting on
the coarse grid and resizing the output by periodic bilinear interpolation. Both paths use the
original 128×128 target. Six decimals show the small FNO difference.

| Model | Direct 128×128 | Resize 64 → 128 | Resized − direct | Cases improved by resizing |
|---|---:|---:|---:|---:|
| U-Net | 0.522499 ± 0.002027 | 0.147015 ± 0.023745 | −0.375484 | 200 / 200 |
| FNO | **0.128856 ± 0.003634** | 0.128849 ± 0.003638 | −0.000007 | 90 / 200 |
| Poseidon-T | 0.502281 ± 0.097631 | **0.053477 ± 0.001193** | −0.448804 | 200 / 200 |

We counted a case as improved when resizing lowered its error averaged across the three seeds.
As a reference, resizing the **true** 64×64 vorticity with the same periodic bilinear method
gave a mean error of 0.007990. This measures how much detail that method loses on these cases.
Other interpolation methods can give different errors.

See [notebook 08, steps 7–9](notebooks/08_poseidon_evaluation.ipynb) for the paired errors and field
maps, and [the report notes](report_notes.md) for timings, model selection and limitations.

## Quick start

1. Create a project virtual environment.
2. Use the official PyTorch installation selector for a Windows CUDA build:
   <https://pytorch.org/get-started/locally/>.
3. Install the remaining packages:

```powershell
python -m pip install -r requirements.txt
```

4. Verify the notebook kernel:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # Must be True for final training.
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
```

5. Get the dataset and put the two `.pt` files directly in `data/raw/`
   (see [`data/README.md`](data/README.md)).

The FNO dependency is installed as `neuraloperator` and imported as `neuralop`. The fallback FNO
in notebook 03 exists only for interface smoke tests and must not be used for reported results.
Notebook 07 and the Poseidon checkpoint evaluation in notebook 08 use the separate environment
described in `requirements-poseidon.txt`.

### Recommended execution order

1. Run `tests/00_smoke_test_shared.ipynb`.
2. Run `tests/01_smoke_test_unet.ipynb`.
3. Run `tests/02_smoke_test_fno.ipynb`.
4. Run `tests/03_smoke_test_evaluation.ipynb`.
5. Run `tests/04_smoke_test_unet_experiments.ipynb`.
6. Run `tests/05_smoke_test_poseidon_evaluation.ipynb`.
7. Run `notebooks/05_run_complete_project.ipynb` in its default smoke mode.
8. Check the real dataset (see [`data/README.md`](data/README.md)).
9. Run a 1,000-sample pilot before the full experiment.

## Repository layout

```text
README.md             this page
report_notes.md       how the models are compared, results and limitations
data/
  README.md           the dataset page
  raw/                downloaded dataset files (ignored by Git)
  processed/          split indices and normaliser state (ignored by Git)
notebooks/
  00_shared_data_and_training.ipynb
  01_unet_model.ipynb
  02_unet_experiments.ipynb
  03_fno_model_and_training.ipynb
  04_evaluation_and_comparison.ipynb
  05_run_complete_project.ipynb
  07_poseidon_foundation_model.ipynb
  08_poseidon_evaluation.ipynb
tests/                smoke tests 00 to 05 (synthetic data, they check the code only)
scripts/              package_unet_checkpoints.py
make_synthetic_ns.py  practice data in the real format (not the real data)
compare_data.py       compares real and synthetic data
requirements.txt, requirements-poseidon.txt
results/              checkpoints, histories, metrics, figures (all ignored by Git)
app/app.py            Streamlit dashboard comparing the three eras
app/data/             saved results the dashboard reads (kept in Git)
.streamlit/           dashboard theme
configs/, src/        empty placeholders
```

## Comparison protocol

- Fix the data split at seed 42. Fit input and output normalisation on training samples only.
- Keep every second row and column (`[::2, ::2]`) for the coarse grid. Score both grids on the same cases.
- Use relative L2 loss, Adam, cosine learning-rate decay, 20 epochs and batches of four.
- Compare the base-4 U-Net and FNO at similar parameter counts. Poseidon-T uses external pretraining, a larger model and a smaller fine-tuning learning rate.
- Measure inference with batch size one and GPU synchronisation on the same RTX 4060 Laptop GPU.

### Reproduce notebook 08

Open [notebook 08](notebooks/08_poseidon_evaluation.ipynb) to view the saved outputs. To redraw
all seven figures from the dashboard handoff, extract the ZIP locally, set `METRICS_DIR` in
step 2 to the extracted `results/metrics` folder and run all cells with `INTERPOLATION_RUN = "saved"`.
The four benchmark CSVs and nine interpolation NPZs supply the data for this mode.

To recompute the experiment from the original test file and saved checkpoints, follow step 7.
Set `INTERPOLATION_RUN` to `"baselines"` in `.venv` and then `"poseidon"` in `.venv-poseidon`.
Run through step 7 in each kernel. Switch back to `"saved"` and run all cells.
The experiment writes `summary.csv`, `per_seed.csv` and `per_sample.csv` under `results/metrics/interpolation/`.

## Dashboard

The Streamlit dashboard in [`app/app.py`](app/app.py) compares the three models across nine tabs.
It reads the saved results and does not need the dataset, checkpoints or a GPU.

Open **Resize vs direct** to compare the two ways of predicting a 128×128 field on the same
200 test cases. This tab always compares both paths, regardless of the test-grid switch.
It reads nine `.npz` files from `results/metrics/interpolation/`, one for each model and seed.
If any are missing, the tab lists the required files and the other tabs remain available.

1. Install the packages with `python -m pip install -r requirements.txt` (this includes Streamlit).
2. The dashboard data (about 18 MB of saved results) is already in `app/data/`, so no extra download
   is needed. To use a different copy, put it in one of these folders. The app checks them in this order:
   - the folder named by the `DASHBOARD_DATA_DIR` environment variable
   - `app/data/`
   - `~/Documents/Group15_dashboard_data/`
3. From the repository root, run:

```powershell
streamlit run app/app.py
```

The dashboard opens at <http://localhost:8501>. Run it from the repository root so that the theme in
`.streamlit/config.toml` is applied.

## Current test status

Smoke tests 00 to 04 in `tests/` and notebook 05 in its default smoke mode pass on both GPU and
CPU. Smoke test 05 checks notebook 08 using synthetic results. In a separate check, notebook 08
reproduced all seven figures and the comparison tables from the extracted dashboard bundle.

The benchmark uses `x` for forcing and `y` for vorticity. Git ignores the dataset, checkpoints
and generated results. Evaluating the trained models in notebooks 04 and 05 requires the real
data and the matching checkpoints. The U-Net checkpoints can be packaged with
`scripts/package_unet_checkpoints.py`.

## More documentation

The [dataset guide](data/README.md) describes the raw files and split.
The [report notes](report_notes.md) explain the evaluation and its limitations.
