# CS 591 Project 3 — SGD Optimizer & Neural Network

**Team:** _Name, Student ID, graduate/undergraduate_ · _Name, Student ID, graduate/undergraduate_

| Part | What it does | Script |
| --- | --- | --- |
| 1 | Hand-written Gradient Descent and mini-batch SGD fitting polynomials to 100 (X, Y) points | `part1/part1_gd_sgd.py` |
| 2 | 1D CNN in TensorFlow that detects 5 heart-condition classes from raw 12-lead ECGs (PTB-XL), with an MLP baseline and an optimizer study | `part2/part2_ptbxl_ecg.py` |

```text
p3-neural-networks/
├── README.md
├── requirements.txt
├── .gitignore
├── part1/
│   ├── part1_gd_sgd.py
│   ├── Part1_x_y_Values.txt        provided data (100 points)
│   └── results/                    created by the script
├── part2/
│   ├── part2_ptbxl_ecg.py
│   └── results_part2/              created by the script (metrics, plots, cnn1d.keras)
└── data/                           NOT in git or the submission (see "Get the data")
    ├── ptb-xl/                     PTB-XL v1.0.3, contains ptbxl_database.csv
    └── ptbxl_100hz_cache.npz       created on the first Part 2 run (~1 GB)
```

## Setup (Windows, PowerShell, once)

Run these in a PowerShell terminal (VS Code: **Terminal → New Terminal**) from the `p3-neural-networks` folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Every new terminal needs `.venv\Scripts\Activate.ps1` before running the scripts; `(.venv)` at the start of the prompt shows it is active.

## Part 1 — GD and SGD curve fitting

```powershell
python part1\part1_gd_sgd.py
```

Takes about a minute and writes everything to `part1/results/`.

- **Model:** `Y = w0·s^(n-1) + … + w(n-2)·s + w(n-1)` with `s = (X − 5) / 5`. X runs 0–10, so raw X⁵ reaches 100,000 and GD at learning rate 0.01 diverges. Rescaling to −1…1 fixes that, and centring also makes the powers far less correlated, so GD converges much faster than with `X / 10`. Every equation and plot is converted back to the original X units.
- **Optimizers:** full-batch GD (one update per epoch) and mini-batch SGD (batch size 10, reshuffled each epoch, 10 updates per epoch). Both start from zero weights and run for 2,000 epochs.
- **Experiments:**
  - 3, 4, 5 and 6 features at learning rate 0.01. Three features is required; the extra counts are for the "two feature counts larger than 3" bonus.
  - 4 features at learning rates 0.1 and 0.001, for the "two other learning rates" bonus.

| File | Contents |
| --- | --- |
| `<run>_weights.csv` | Weights, the same weights in X units, MSE and the equation for **every epoch**. |
| `<run>_all_epochs.png` | The fitted curve of **every epoch** on one plot, coloured by epoch, with the equation at four snapshot epochs. |
| `<run>_curves.png` | Curves at selected epochs, each titled with its equation. |
| `*_3feat_lr0.01_per_epoch/`, `*.gif` | One image per epoch for the first 30 epochs, and an animation of the 3-feature runs. |
| `loss_curves.png`, `summary.csv` | MSE per epoch for each feature count, and final MSE against the closed-form least-squares optimum. |

## Part 2 — 1D CNN on PTB-XL ECGs

### Get the data (1.7 GB, once)

The dataset is not in this repo or the submission; anyone can download it free from PhysioNet. From the `p3-neural-networks` folder:

```powershell
mkdir data
curl.exe -L --retry 5 -o data\ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
Expand-Archive data\ptb-xl.zip -DestinationPath data
Rename-Item data\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl
Test-Path data\ptb-xl\ptbxl_database.csv     # should print True
```

- If the expanded folder has a slightly different name, check it with `dir data` and rename that folder instead.
- _"End of Central Directory record could not be found"_ means the download was cut off. Resume it with `curl.exe -L -C - --retry 5 -o data\ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/`, or download it in a browser.
- If PTB-XL is already somewhere else on your computer, skip the download and add `--data-dir "C:\path\to\ptb-xl"` to the commands below.

### Run

```powershell
python part2\part2_ptbxl_ecg.py                     # train MLP baseline + CNN, evaluate on fold 10
python part2\part2_ptbxl_ecg.py --optimizer-study   # CNN with SGD / SGD+momentum / Adam
python part2\part2_ptbxl_ecg.py --evaluate-only     # re-score the saved models, no training
```

- **Data loading:** the first run reads 21,388 WFDB records, which takes a few minutes, and caches them to `data/ptbxl_100hz_cache.npz`. Later runs load the cache in seconds.
- **Training time:** on a laptop CPU, the main run takes tens of minutes. The optimizer study trains the CNN 6 times, so allow a few hours, or shorten it with `--study-epochs 10`.
- **Grader shortcut:** `--evaluate-only` reproduces the test results from the saved `cnn1d.keras` without retraining. It still needs the downloaded data.

### Method

- **Input:** 100 Hz signal, 1,000 time steps × 12 leads. Each lead is normalized with the mean and standard deviation of the training folds only.
- **Labels:** the 5 diagnostic superclasses NORM, MI, STTC, CD and HYP. A record can have several, so this is multi-label with 5 sigmoid outputs and binary cross-entropy. The 411 records with no superclass are dropped.
- **Split:** the dataset authors' recommended split. Folds 1–8 train, fold 9 validates and fold 10 tests. The script prints the size of each. No patient appears in two sets.
- **CNN:** 5 blocks of Conv1D → BatchNorm → ReLU → MaxPool → Dropout, then global average pooling, Dense(64) and Dense(5, sigmoid).
- **Baseline:** an MLP on the flattened raw signal.
- **Training:** Adam at 1e-3, batch size 64, up to 30 epochs. Early stopping on validation AUC (patience 6) restores the best weights; the learning rate halves when validation loss stalls.
- **Metrics:** ROC AUC per class and macro AUC, the standard PTB-XL metric, plus F1 per class. F1 thresholds are chosen per class on fold 9, then applied unchanged to fold 10. F1 at 0.5 is reported as well.
- **Optimizer study:** the same CNN, seed and data with plain SGD, SGD with momentum 0.9 and Adam, each at learning rates 0.01 and 0.001. It runs up to 15 epochs with no learning-rate schedule, so only the optimizer changes between runs. This links back to the hand-written update rule of Part 1.

| File | Contents |
| --- | --- |
| `test_results.json` | Fold-10 metrics for both models: macro AUC, macro F1 at 0.5 and tuned, thresholds, and per-class AUC and F1. |
| `training_curves.png`, `history_*.csv` | Training and validation loss and AUC per epoch. |
| `confusion_<model>.png` | Per-class confusion matrices on fold 10. |
| `cnn1d.keras` | The trained CNN, ~3.5 MB. `mlp_baseline.keras` (~37 MB) is git-ignored. |
| `optimizer_study/` | `optimizer_study.csv` (best validation AUC and test AUC/F1 per setting), the curves plot and the per-run histories. |

**Reference point:** the published PTB-XL benchmark reaches 0.93 macro AUC on this task (resnet1d_wang; Strodthoff et al., 2021).

## Submission

The report PDF must start with each member's name, student ID and graduate/undergraduate status. Zip the report and the code, without `data/` or `.venv/`, from the `p3-neural-networks` folder:

```powershell
Compress-Archive -Path report.pdf, README.md, requirements.txt, part1, part2 -DestinationPath Leader_First_Last_P3.zip
```

Replace `Leader_First_Last` with the team leader's name. The peer review form is submitted separately.

## Sources and acknowledgements

- Wagner, P. et al. "PTB-XL, a large publicly available electrocardiography dataset." _Scientific Data_ 7, 154 (2020). Data: PhysioNet, <https://physionet.org/content/ptb-xl/1.0.3/> (CC BY 4.0).
- Goldberger, A. et al. "PhysioBank, PhysioToolkit, and PhysioNet." _Circulation_ 101(23), e215–e220 (2000).
- Strodthoff, N. et al. "Deep learning for ECG analysis: benchmarks and insights from PTB-XL." _IEEE Journal of Biomedical and Health Informatics_ 25(5), 1519–1528 (2021). Benchmark code: <https://github.com/helme/ecg_ptbxl_benchmarking>
- The PTB-XL loading code follows `example_physionet.py`, which ships with the dataset.
