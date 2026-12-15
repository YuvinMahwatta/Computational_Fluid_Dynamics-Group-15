# U-Net result tables

| | |
|---|---|
| **Owner** | Senuli Wickramage (U-Net member 2) |
| **Files** | `unet_runs.csv`, `unet_test_error_per_seed.csv`, `unet_base4_test_error_per_seed.csv` |
| **Status** | Done - final real-data runs |
| **Depends on** | `notebooks/02_unet_experiments.ipynb` |
| **Used by** | The report text in [`../unet_report_section.md`](../unet_report_section.md) |

Copied from `results/metrics/` (which Git ignores) so the report writers can use them.
Produced by `notebooks/02_unet_experiments.ipynb` on real data (split seed 42, 1,000 / 200 / 200
samples, batch 4, 20 epochs, learning rate 0.001), trained on a CPU.

| File | Content |
|---|---|
| `unet_runs.csv` | Every saved U-Net run: size, parameters, seeds, best validation error and epoch, training time, device. Includes the three tuning runs and the final runs of both sizes. |
| `unet_test_error_per_seed.csv` | Test error on 64 x 64 and 128 x 128 for the final base 8 U-Net (`unet_seed42/43/44`). |
| `unet_base4_test_error_per_seed.csv` | The same for the base 4 U-Net (`unet_base4_seed42/43/44`). |

`rel_l2_mean` is the mean relative L2 error over the 200 test samples. `rel_l2_std` is the
spread across test samples for one model. The spread across training seeds is computed from
the three rows of each file. Summary tables are in `docs/unet_report_section.md`.
