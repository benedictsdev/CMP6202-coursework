# CMP6202 - Predicting student dropout and academic success

Individual coursework for **CMP6202 Artificial Intelligence and Machine Learning**.
A three-class classification study (**Dropout / Enrolled / Graduate**) on 4,424 higher-education students.

## What is in this repository

| Path | Purpose |
|---|---|
| `CMP6202_coursework.ipynb` | The full analysis: EDA, split, baseline, seven classifiers, evaluation, cross-validation, bootstrap, tuning, feature engineering. Saved **with outputs**, so it can be read without running it. |
| `data/data 2.csv` | The raw dataset (semicolon-separated). |
| `scripts/make_report_figures.py` | Redraws every figure in the report from the notebook's saved results. |
| `results/` | CSV tables written by the notebook (section 12) and read by the figure script. |
| `figures/` | The figures used in the report. |
| `requirements.txt` | Library versions used. |

Running the notebook also saves the trained model as `student_outcome_model.joblib` (about 24 MB). It is listed in `.gitignore` and is not stored in the repository.

## Dataset

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository, doi:10.24432/C5MC89.
Creators: Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís Baptista (Polytechnic Institute of Portalegre).
Licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**, which permits academic use and redistribution with attribution.
Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
Paper describing the data: Realinho et al. (2022), *Data* 7(11), 146, doi:10.3390/data7110146.

## How to reproduce

### Option A - Google Colab
1. Upload `data 2.csv` to `MyDrive/CMP6202/datasets/` in Google Drive.
2. Open `CMP6202_coursework.ipynb` in Colab and choose **Runtime > Run all** (about 2-4 minutes).

### Option B - local machine
```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CMP6202_coursework.ipynb   # or open it in Jupyter and Run All
python scripts/make_report_figures.py                   # redraws figures/ from results/
```
Run everything from the repository root (the notebook reads `data/` and writes `results/` relative to it).

## Reproducibility notes
- Every random process uses `random_state=42` (train/test split, cross-validation folds, forests, random search, bootstrap).
- The split is **stratified 80 / 20** (3,539 training and 885 test students) and is made **before** any scaling or model fitting.
- Scalers are learned on training data only (inside pipelines during cross-validation) to avoid data leakage.
- The test set is used only to report final numbers; model choices use cross-validation on the training set.
- The notebook produced identical results on Python 3.12.3 (pandas 3.0.6, numpy 2.5.4) and Python 3.13.18 (pandas 3.0.5, numpy 2.5.3) with scikit-learn 1.9.1.
