# Diabetes classification pipeline

One script (`run_pipeline.py`) that reads the raw Excel file, cleans it, makes exploratory
plots, tunes a Random Forest and an XGBoost classifier on two train/test splits (80/20 and
70/30), draws the evaluation plots and prints the results table.

## Install

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

macOS only: if importing `xgboost` fails with a `libomp` error, run `brew install libomp`.

## Run

The Excel file is read from the repository root; otherwise point to it with `--data` (default: `../MLNN_assignment_data_2026A.xlsx`, the file in the repository root) and run:

```bash
python run_pipeline.py
```

Or point to a different file / output folder:

```bash
python run_pipeline.py --data path/to/data.xlsx --output-dir results
```

It takes about 3 minutes on a 2-core machine (the Random Forest grid search is the slow part).
Everything is seeded (`RANDOM_SEED = 42`), so repeated runs give the same numbers.

## Output (written to `output/` by default)

| File | Contents |
|---|---|
| `plots/01_class_balance.png` … `04_features_by_class.png` | exploratory plots |
| `plots/05_confusion_matrices.png` | test-set confusion matrix for each model and split |
| `plots/06_xgboost_rounds.png` | XGBoost train vs test log loss and F1 per boosting round |
| `plots/07_random_forest_trees.png` | Random Forest train vs test F1 vs number of trees |
| `plots/08_feature_importance.png` | feature importance for each model and split |
| `model_results.csv` | accuracy, precision, recall, F1 per model and split (also printed) |
| `best_params.json` | best hyper-parameters found by cross-validation |
| `overfitting_diagnostics.csv` | train vs test scores and a bootstrap interval for test F1 |
| `cleaned_data.csv` | cleaned data with missing values filled by the median |
| `cleaned_data_unimputed.csv` | cleaned data with missing values left empty |
| `change_log.csv` | every cleaning change and how many cells it touched |

## What the pipeline does

1. **Cleaning.** Numbers stored as text are converted rather than dropped: unit suffixes
   (`116 mg/dL`), quotes (`"0.627"`), decimal commas (`43,1`) and the word `zero`. Placeholders
   (`?`, `missing`, `null`, `N/A`, `None`), the `-999` code, impossible ages and zeros in
   glucose / blood pressure / skin thickness / insulin / BMI become missing. The target
   (`Outcome / Target`) is mapped from its 12 spellings to 0/1. Exact duplicate rows are
   removed; no other rows are dropped.
2. **Imputation.** Missing values are filled with the column median. For the models this is
   done *inside* each cross-validation fold (a scikit-learn `Pipeline`), so no information from
   the test set leaks into training. `cleaned_data.csv` and the exploratory plots use a
   median-filled copy for convenience.
3. **Tuning.** 5-fold stratified cross-validation on the training data. The classes are
   65% / 35%, so the tuning metric is the F1 score of the positive class, not accuracy.
   Random Forest uses a full grid search; XGBoost uses 100 random-search candidates.
4. **Evaluation.** Final scores come from the held-out test set, used once.

## Things you can change

All settings are constants at the top of `run_pipeline.py`: the random seed, the split ratios
(`TEST_SPLITS`), the number of CV folds, the tuning metric (`TUNING_METRIC`), the XGBoost search
size, and which columns treat 0 as missing (`ZERO_MEANS_MISSING`). The hyper-parameter ranges
are in `make_searches`.
