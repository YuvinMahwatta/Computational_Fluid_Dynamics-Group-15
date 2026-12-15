# Documentation guide

| | |
|---|---|
| **Purpose** | One place to find what each team member built, how to run it and what it showed |
| **Audience** | Team members, markers and anyone running the project for the first time |
| **Start here** | The [team and contributions table](../README.md#team-and-contributions) in the main README |

## Module pages (one per notebook, same layout)

| Page | Notebook | Owner | Status |
|---|---|---|---|
| [00 Shared data and training](modules/00_shared_data_and_training.md) | `00_shared_data_and_training.ipynb` | Yuvin Mahawatta | Done |
| [01 U-Net model](modules/01_unet_model.md) | `01_unet_model.ipynb` | Onara Gamage | Done |
| [02 U-Net experiments and demo](modules/02_unet_experiments.md) | `02_unet_experiments.ipynb`, `06_demo.ipynb` | Senuli Wickramage | Done, backup video pending |
| [03 FNO model and training](modules/03_fno_model_and_training.md) | `03_fno_model_and_training.ipynb` | Praveen Lakshitha | Done |
| [04 Evaluation and comparison](modules/04_evaluation_and_comparison.md) | `04_evaluation_and_comparison.ipynb` | Hashan Kumara | Done |
| [05 Integration, tests and scripts](modules/05_integration_tests_and_scripts.md) | `05_run_complete_project.ipynb`, `tests/`, helper scripts | Shared | Done |
| [07 Poseidon foundation model](modules/07_poseidon_foundation_model.md) | `07_poseidon_foundation_model.ipynb` | Onara Gamage | Seed 42 done |
| [08 Poseidon evaluation](modules/08_poseidon_evaluation.md) | `08_poseidon_evaluation.ipynb` | Senuli Wickramage | Code done, to run on the RTX laptop |

## Other documents

| File | What it is |
|---|---|
| [`../data/README.md`](../data/README.md) | The dataset: files, tensor keys, shapes, split and where to get it |
| [`../report_notes.md`](../report_notes.md) | How the models are compared, final results and limitations (Hashan Kumara) |
| [`unet_report_section.md`](unet_report_section.md) | Report text for the U-Net: method, tuning, results, limitations |
| [`demo_script.md`](demo_script.md) | Live demo and backup video guide |
| [`results/`](results/README.md) | U-Net result tables (CSV) copied from the ignored `results/` folder |
| [`figures/`](figures/) | U-Net figures (PNG) |

## The standard format

Every module page has the same top block and the same headings in the same order, so any
page can be read the same way. Copy [`TEMPLATE.md`](TEMPLATE.md) to start a new one.

1. **Quick facts table:** owner, files, status, depends on, used by.
2. **What this does:** two to four plain sentences.
3. **What the owner did:** the concrete things this person built, as a list.
4. **How to run:** numbered steps.
5. **Inputs and outputs:** a table of what goes in and what is written.
6. **Results:** real numbers only, or the words "No results yet".
7. **Limitations:** what the results do not show.
8. **Related files:** links.

### Writing rules

- **Plain English.** Short sentences. Explain a term the first time it appears.
- **Real results only.** Give the source of every number (notebook, file or report section).
  Never copy synthetic-data results into a results table.
- **Say who did what.** Use names, not "we", in the owner and "did" sections.
- **Status words are fixed:** *Done*, *In progress*, *Pending*. Add one line saying why.
- **Link, do not copy.** Point to the notebook or file instead of pasting its content.
- **Do not commit** datasets, checkpoints or videos. Say where they are shared instead.
