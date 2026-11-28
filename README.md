# Training Protocols and Recurrent Model Rankings in Long-Horizon Forecasting

**Muhammed Nehan Poovan Kulathil and Ahmed Nagi**  
College of Engineering and Information Technology, Ajman University, United Arab Emirates  
BAI301 · Deep and Reinforcement Learning · Fall 2026

**Repository:** https://github.com/mnehan67/bai301-recurrent-forecasting

## Overview

How much does the choice of training protocol affect the ranking of recurrent forecasting models? This experimental study evaluates **vanilla RNN, LSTM, GRU, and Echo State Network (ESN)** models when they must predict 100 future time steps from 100 past observations. It investigates truncated backpropagation through time (TBPTT), gradient clipping, and observed-versus-predicted feedback, together with forecasting error, GPU memory, and measured fitting time.

The work uses two univariate tasks: a simulated **Mackey–Glass** chaotic sequence (50,000 recorded observations) and a real **hourly electricity-load aggregate** built from 321 customer streams (26,304 observations). Both are partitioned chronologically, and scaling is fitted using the training split only.

**Research question.** Can a recurrent architecture be ranked independently of its training feedback policy and the forecast horizon? The results are an empirical case study, not a claim of a new recurrent architecture or universal forecasting superiority.

## Study design and results

| Component | Study setting |
|---|---|
| Recurrent architectures | Vanilla RNN, LSTM, GRU; separately fitted ESN reservoir/readout |
| Neural training factors | TBPTT 20 / 50 / full; clipping off / norm 1; feedback always / scheduled / never |
| Main experiment | 324 neural fits + 18 ESN fits = **342** total |
| Original random seeds | 42, 123, 2026 |
| Published comparison methods | N-HiTS and PatchTST, independently tuned for the study's univariate tasks |
| Five-seed follow-up | 60 fits at seeds 42, 123, 2026, 1701, and 3255 |
| Primary metric | Test normalized root mean squared error (NRMSE), lower is better |
| Additional evidence | Lead-specific errors; exploratory factorial tests; run-level ESN failures; fitting time and GPU allocation |

The three-seed validation-selected ESN achieves **0.0186 ± 0.0031** NRMSE on Mackey–Glass; the selected GRU achieves **0.3587 ± 0.0339** on the electricity aggregate. In the five-seed comparison on electricity, **PatchTST reaches 0.2152 ± 0.0108**, compared with **0.2311 ± 0.0066** for N-HiTS. Four of nine original electricity ESN fits record extremely large yet finite rollout errors.

The key finding is that **training feedback interacts with architecture**, and a favorable one-step ranking can fail to persist over a 100-step autonomous rollout. The statistical tests are exploratory because the evaluation uses only two sequences and multiple overlapping forecast origins.

## Repository contents

| Location | Contents |
|---|---|
| [`notebooks/BAI301_Final_Submission_EXECUTED.ipynb`](notebooks/BAI301_Final_Submission_EXECUTED.ipynb) | Executed RTX 5070 Ti study notebook with saved outputs; primary record of the final course submission |
| [`notebooks/BAI301_Final_Submission_ORIGINAL.ipynb`](notebooks/BAI301_Final_Submission_ORIGINAL.ipynb) | Unmodified uploaded original notebook, preserved for provenance |
| [`results/final_executed/`](results/final_executed/) | Final-study result-table exports and measured figures |
| [`results/final_executed/all_342_fits_display_export.csv`](results/final_executed/all_342_fits_display_export.csv) | Main experiment, including the ESN sweep |
| [`results/final_executed/followup_60_fits_display_export.csv`](results/final_executed/followup_60_fits_display_export.csv) | Five-seed follow-up comparison |
| [`scripts/audit_final_results.py`](scripts/audit_final_results.py) | Standard-library checks of the exported result rows and statuses |
| [`paper/final_course/`](paper/final_course/) | IEEE-style course report and manuscript source |
| [`paper/bonus_nca/`](paper/bonus_nca/) | Springer Nature *Neural Computing and Applications* working manuscript and assets |
| [`docs/PROVENANCE.md`](docs/PROVENANCE.md) | Distinction between original and updated outputs |
| [`docs/BASELINE_SELECTION.md`](docs/BASELINE_SELECTION.md) | Baseline selection, comparability and limitations |
| [`environment/requirements-reported.txt`](environment/requirements-reported.txt) | Versions reported from the execution (not a complete environment lockfile) |
| [`requirements-lock.txt`](requirements-lock.txt) | 62 pinned packages for the final notebook and its Jupyter kernel |
| [`environment-details.txt`](environment-details.txt) | Python, PyTorch, CUDA, GPU, and driver versions, plus how the environment was captured |

The earlier **Kaggle T4×2** experiment and its logs remain in the historical notebook, configuration, and results folders. Those earlier selected-model scores are **not** interchangeable with the final RTX 5070 Ti results described above.

## Inspection and reproduction

The repository can be inspected without a GPU. From its root directory:

```bash
python scripts/audit_final_results.py
```

This audit checks the **342 main rows**, the **60 follow-up rows**, seeds and model coverage, and the four severe electricity ESN cases. It is **not** an independent retraining verification.

To reproduce the final experiment, the executed notebook may be restarted and run from a clean Jupyter kernel in a CUDA-capable Python 3.12 environment. The original study was performed on an NVIDIA RTX 5070 Ti (16 GiB), Windows 11, with PyTorch 2.9.1+cu128 and CUDA 12.8. Internet access is needed for the Monash electricity data download. The recorded end-to-end execution took approximately **2.13 hours** on that system; runtime may vary.

### Windows setup

With 64-bit Python 3.12.10 installed, run these commands in PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name bai301-repro --display-name "Python (BAI301)"
```

Open `notebooks/BAI301_Final_Submission_EXECUTED.ipynb` in Jupyter, select **Python (BAI301)** as the kernel, then choose **Restart Kernel and Run All Cells**.

To run from PowerShell after setup, use the command below. It saves the new output to `notebooks/BAI301_RERUN.ipynb`.

```powershell
.\.venv\Scripts\jupyter-execute.exe --kernel_name=bai301-repro --timeout=-1 --output=BAI301_RERUN notebooks/BAI301_Final_Submission_EXECUTED.ipynb
```

Figure-generation code is included in the executed notebook; the corresponding archived plots appear under `results/final_executed/figures/`. The source data are either generated (Mackey–Glass) or obtained from the original cited public dataset. The repository does **not** redistribute the raw third-party electricity archive.

### Reproducibility boundary

The lockfile pins 62 packages selected from a `pip freeze --all` captured after the experiment using the same Python interpreter as the final run. A full package snapshot from before the run is unavailable. The archived CSVs were exported from the notebook’s displayed tables and may contain rounded values. Fresh runs can also produce different ESN scores because the spectral-radius calculation uses an independent random starting point.

## Interpretation and limitations

- **Task scope:** Mackey–Glass is simulated; electricity is one aggregated real-world series, not 321 independent test cases.
- **Model comparison:** The gradient-trained models and ESN readout use different supervised workloads. ESN fitting time is therefore descriptive, not proof of universally greater compute efficiency.
- **Baseline scope:** N-HiTS and PatchTST are recognized published approaches, tuned independently here; they are not established as the uniquely strongest methods for this custom aggregate and evaluation protocol.
- **Uncertainty:** Five-seed intervals measure variability across model initialization on fixed time-series test windows. They are not confidence intervals over independent cities, facilities, or datasets.
- **Failure diagnosis:** Extreme finite ESN errors warrant further numerical/stability investigation before attributing their cause to a general dynamical mechanism.

## References and data source

The papers and reference lists in `paper/` cite the original RNN, LSTM, GRU, ESN and forecasting methods. The electricity series comes from the [Monash Time Series Forecasting Archive](https://doi.org/10.5281/zenodo.4656140). This repository is the companion research record for the course paper; the Springer manuscript is a working publication-oriented draft rather than evidence of journal acceptance.

## Attribution

The research was conducted by Muhammed Nehan Poovan Kulathil and Ahmed Nagi. OpenAI ChatGPT/Codex assisted with some code, data visualization, editorial drafting and LaTeX preparation, as disclosed in the notebook and manuscripts. The authors retain responsibility for the experimental design, calculations and conclusions.
