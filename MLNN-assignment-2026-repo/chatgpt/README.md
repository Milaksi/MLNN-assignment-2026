# MLNN Classification Project – Final Pipeline

This project runs an end-to-end classification workflow using the supplied Excel dataset.

## 1. Files

Keep these files in the same folder:

- `final_classification_pipeline.py` – complete Python pipeline.
- `../MLNN_assignment_data_2026A.xlsx` – original Excel dataset.

The script reads the original workbook, including its blank first row and header row.

## 2. Requirements

- Python 3.10 or newer
- Internet access for installing packages

Recommended: create a virtual environment.

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install pandas numpy matplotlib scikit-learn xgboost openpyxl joblib
```

If PowerShell blocks activation, run the commands from Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install pandas numpy matplotlib scikit-learn xgboost openpyxl joblib
```

## 3. Run the pipeline

From the folder containing the script and Excel file:

```bash
python final_classification_pipeline.py
```

Or specify input and output paths:

```bash
python final_classification_pipeline.py --input "../MLNN_assignment_data_2026A.xlsx" --output classification_output
```

Optional settings:

```bash
python final_classification_pipeline.py --n-iter 12 --cv-folds 5
```

The default run uses 8 randomized parameter combinations and stratified 3-fold cross-validation. Increasing these values may improve the search but will take longer.

## 4. What the script does

1. Reads the original Excel workbook.
2. Extracts numeric values from text containing units, removes quotation marks, and converts decimal commas.
3. Standardises target labels to `0` (Negative) and `1` (Positive).
4. Treats the documented zero codes and invalid values as missing.
5. Does not drop rows.
6. Creates exploratory plots: class balance, feature distributions, correlation matrix, and feature means by class.
7. Creates stratified 80/20 and 70/30 train/test splits.
8. Tunes Random Forest and XGBoost using stratified cross-validation and positive-class F1.
9. Fits median imputation inside each model pipeline. This prevents the test set and validation folds from influencing their imputation medians.
10. Evaluates accuracy, precision, recall, F1 and ROC-AUC.
11. Saves confusion matrices, XGBoost loss curves, Random Forest tree-count curves, feature importance charts, result tables and fitted models.

## 5. Output folder

After running, the `classification_output` folder contains:

```text
classification_output/
├── cleaned_data_before_model_imputation.xlsx
├── correlation_matrix.csv
├── model_results.csv
├── best_parameters.csv
├── feature_importance.csv
├── classification_results.xlsx
├── plots/
│   ├── class_balance.png
│   ├── feature_distributions.png
│   ├── correlation_matrix.png
│   ├── features_by_class.png
│   ├── random_forest_confusion_matrix_80_20.png
│   ├── random_forest_confusion_matrix_70_30.png
│   ├── xgboost_confusion_matrix_80_20.png
│   ├── xgboost_confusion_matrix_70_30.png
│   ├── random_forest_tree_curve_80_20.png
│   ├── random_forest_tree_curve_70_30.png
│   ├── xgboost_loss_curve_80_20.png
│   ├── xgboost_loss_curve_70_30.png
│   └── feature importance charts for each model and split
└── models/
    ├── random_forest_80_20.joblib
    ├── random_forest_70_30.joblib
    ├── xgboost_80_20.joblib
    └── xgboost_70_30.joblib
```

## 6. Notes for the report

- Positive-class F1 is used for hyperparameter tuning because the class distribution is not balanced.
- Recall is also important if identifying positive cases is the priority.
- The 80/20 and 70/30 results are based on separate stratified splits with the same random seed.
- Feature importance describes how the fitted tree models use features; it does not demonstrate causation.
- The zero-as-missing rules are dataset-specific assumptions and should be explained in the report.
- EDA correlation plots use median-filled values for display only. Predictive model imputation is fitted only on the relevant training folds.
- The test set is used for evaluation and for the requested diagnostic curves. For a final unbiased estimate, keep a final holdout untouched until all model and hyperparameter choices have been made.
