# Demo and backup video guide

| | |
|---|---|
| **Owner** | Senuli Wickramage (U-Net member 2) with Hashan Kumara (FNO member 3) |
| **Files** | `docs/demo_script.md`, `notebooks/06_demo.ipynb` |
| **Status** | In progress - the guide is written, the backup video is not recorded yet |
| **Depends on** | The data, and the U-Net and FNO checkpoints |
| **Used by** | The live demo and the backup video |

The demo uses `notebooks/06_demo.ipynb`. It trains nothing, so it takes well under a minute.

## Before the demo (do this once, not on stage)

1. Extract the data so `data/raw/nsforcing_train_128.pt` and `nsforcing_test_128.pt` exist.
2. Put the trained files in the project folder (extract the checkpoint zips, see below):
   - U-Net: `results/checkpoints/unet_seed42.pt` and `results/histories/unet_seed42.json`
   - FNO: `results/checkpoints/fno_v1_repeat_more_modes_seed42.pt` and the matching `.json`
     in `results/histories/`
3. Open `notebooks/06_demo.ipynb`, select the project's Python environment and **Run All**.
   Check the output says `Models: U-Net (...), FNO (...)`. If it says
   `FNO checkpoint not found`, the FNO files are missing and only the U-Net is shown.
4. Run it once on the actual demo computer. A GPU is not needed.

To share the U-Net files, run `python scripts/package_unet_checkpoints.py` (creates a zip with
a checksum list) and extract the zip into the project folder.

## What to say (about 3 minutes)

1. **The task (20 s).** "The input is a force field. The output is the vorticity, which shows
   how the fluid spins. Normally a slow solver computes it. Here two networks predict it."
2. **The two models (30 s).** "The U-Net, from about 2016, treats the field like an image.
   The FNO, from about 2020, works with Fourier modes of the whole field."
3. **Top row, 64 x 64 (45 s).** "Both were trained on this grid. Left to right: the forcing,
   the true vorticity, the two predictions, then the error maps. Both find the main vortices.
   Dark error maps mean a small error." Quote the numbers in the figure title.
4. **Bottom row, 128 x 128 (60 s).** "Now the same trained weights on a grid with four times
   as many points, with no retraining. The FNO prediction looks the same. The U-Net's error
   map is much brighter." Point out the printed error values.
5. **Why (25 s).** "The U-Net's filters are measured in grid cells. On the finer grid each
   cell covers half the distance, so the network sees the flow at a new scale. The FNO uses
   physical frequencies, so the grid size matters less. We did not test this reason directly."

## Live changes

- Change `SAMPLE` in the second cell (0 to 199) and run the last cell to show another sample.
- Change `SEED` to 43 or 44 if those checkpoints are present, to show the run-to-run spread.

## Backup video

Record the screen while running `06_demo.ipynb` from the top, with the narration above.
Keep it under 4 minutes. Save it outside Git (for example on the group Drive) because
videos must not be committed. Check that the video shows the output of `Models: ...` and both
rows of the figure.

## If something goes wrong

| Problem | What to do |
|---|---|
| `FileNotFoundError` for the data | The two `.pt` files are not directly in `data/raw`. |
| `Checkpoint was trained with a different normaliser` | The data split differs. Use split seed 42 and 1,000 / 200 / 200 samples. |
| Notebook is slow | Close other programs. The demo took about 25 seconds on a CPU (U-Net only; the FNO adds a little). |
| Anything else | Play the backup video, and show the saved figures in `results/figures/`. |
