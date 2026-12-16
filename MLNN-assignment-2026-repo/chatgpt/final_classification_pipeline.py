"""
MLNN Classification Project - End-to-End Pipeline
-------------------------------------------------
Reads the original Excel workbook, cleans the mixed-format values,
performs exploratory data analysis, tunes Random Forest and XGBoost,
evaluates both models on stratified 80/20 and 70/30 splits, and saves
plots, tables, and fitted-model artefacts.

Run:
    python final_classification_pipeline.py --input "../MLNN_assignment_data_2026A.xlsx"

The script expects the original workbook layout where row 1 is blank
and row 2 contains the column headings. It also accepts a workbook
whose first sheet already has headers in its first row.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
TARGET_COLUMN = "Outcome / Target"
POSITIVE_LABEL = 1
MISSING_TOKENS = {"", "?", "missing", "na", "n/a", "null", "none", "nan"}


def parse_numeric_value(value):
    """Extract a numeric value from strings such as '116 mg/dL' or '43,1'."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().strip('"').strip("'")
    if text.lower() in MISSING_TOKENS:
        return np.nan
    if text.lower() == "zero":
        return 0.0

    # Decimal commas are used in this dataset; convert before extracting.
    text = text.replace(",", ".")
    match = re.search(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)", text.replace(" ", ""))
    return float(match.group()) if match else np.nan


def load_and_clean_excel(input_path: Path):
    """Read either the original two-row-header workbook or a normal table."""
    raw = pd.read_excel(input_path, sheet_name=0, header=None)

    # Original supplied workbook: first row blank, second row contains headings.
    if len(raw) >= 2 and raw.iloc[0].isna().all():
        headers = raw.iloc[1].astype(str).str.strip().tolist()
        data = raw.iloc[2:].copy()
        data.columns = headers
    else:
        data = pd.read_excel(input_path, sheet_name=0)
        data.columns = [str(column).strip() for column in data.columns]

    data = data.dropna(how="all").reset_index(drop=True)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Could not find target column '{TARGET_COLUMN}'. "
            f"Columns found: {list(data.columns)}"
        )

    # Convert all predictor columns to numeric values.
    feature_columns = [column for column in data.columns if column != TARGET_COLUMN]
    numeric_data = pd.DataFrame(index=data.index)
    for column in feature_columns:
        numeric_data[column] = data[column].map(parse_numeric_value)

    # Dataset-specific invalid/missing-value codes documented during inspection.
    zero_sentinel_columns = [
        "glucose_level (mg/dL)",
        "Blood Pressure",
        "SKIN_THICKNESS",
        "Insulin (mu U/ml)",
        "BMI",
    ]
    for column in zero_sentinel_columns:
        if column in numeric_data.columns:
            numeric_data.loc[numeric_data[column] == 0, column] = np.nan

    if "Blood Pressure" in numeric_data.columns:
        numeric_data.loc[numeric_data["Blood Pressure"] == -999, "Blood Pressure"] = np.nan

    if "Age" in numeric_data.columns:
        numeric_data.loc[numeric_data["Age"].isin([-25, 500]), "Age"] = np.nan

    # Standardise target labels. Unknown labels are errors, not silently discarded.
    target_aliases = {
        "0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
        "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1,
    }
    target_text = data[TARGET_COLUMN].astype(str).str.strip().str.lower()
    target = target_text.map(target_aliases)
    if target.isna().any():
        bad_values = sorted(target_text[target.isna()].unique().tolist())
        raise ValueError(f"Unrecognised target labels: {bad_values}")

    cleaned = numeric_data.copy()
    cleaned[TARGET_COLUMN] = target.astype(int)
    return cleaned, feature_columns


def save_eda_plots(data: pd.DataFrame, feature_columns: list[str], output_dir: Path):
    """Save class balance, feature distributions, correlation, and class comparison."""
    eda_dir = output_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    target = data[TARGET_COLUMN]
    class_counts = target.value_counts().sort_index()

    # Class balance.
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Negative (0)", "Positive (1)"]
    values = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    bars = ax.bar(labels, values)
    ax.set_title("Class Balance: Outcome / Target", fontsize=15, weight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of records")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value, f"{value} ({value/len(data):.1%})",
                ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(eda_dir / "class_balance.png", dpi=180)
    plt.close(fig)

    # Feature distributions.
    fig, axes = plt.subplots(4, 2, figsize=(13, 15))
    for axis, column in zip(axes.flat, feature_columns):
        axis.hist(data[column].dropna(), bins=25, edgecolor="black")
        axis.set_title(f"Distribution of {column}", fontsize=11, weight="bold")
        axis.set_xlabel(column)
        axis.set_ylabel("Frequency")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Input Feature Distributions", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(eda_dir / "feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Correlation matrix. Median imputation here is only for descriptive EDA;
    # model imputation is fitted separately inside each training fold.
    eda_values = data[feature_columns].copy()
    eda_values = eda_values.fillna(eda_values.median())
    corr_data = eda_values.copy()
    corr_data[TARGET_COLUMN] = target
    corr = corr_data.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr.columns, fontsize=9)
    ax.set_title("Pearson Correlation Matrix", fontsize=15, weight="bold")
    for row in range(len(corr.columns)):
        for col in range(len(corr.columns)):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center",
                    va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(eda_dir / "correlation_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Standardised class means so features with different units can be compared.
    means = data.groupby(TARGET_COLUMN)[feature_columns].mean()
    overall_mean = eda_values.mean()
    overall_std = eda_values.std(ddof=0).replace(0, np.nan)
    standardised_means = (means - overall_mean) / overall_std

    fig, ax = plt.subplots(figsize=(13, 6))
    positions = np.arange(len(feature_columns))
    width = 0.36
    ax.bar(positions - width/2, standardised_means.loc[0, feature_columns],
           width, label="Negative (0)")
    ax.bar(positions + width/2, standardised_means.loc[1, feature_columns],
           width, label="Positive (1)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(feature_columns, rotation=35, ha="right")
    ax.set_title("Standardised Feature Means by Class", fontsize=15, weight="bold")
    ax.set_xlabel("Input feature")
    ax.set_ylabel("Standardised mean (z-score)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(eda_dir / "features_by_class.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return corr


def make_model_pipelines(class_ratio: float):
    """Create imputation + classifier pipelines and parameter search spaces."""
    rf_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_parameters = {
        "classifier__n_estimators": [100, 150, 250, 350],
        "classifier__max_depth": [None, 8, 15, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__class_weight": [None, "balanced"],
    }

    xgb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist",
        )),
    ])
    xgb_parameters = {
        "classifier__n_estimators": [80, 100, 150, 200],
        "classifier__max_depth": [2, 3, 4],
        "classifier__learning_rate": [0.03, 0.05, 0.07, 0.1],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__min_child_weight": [1, 3],
        "classifier__scale_pos_weight": [1.0, round(class_ratio, 3)],
    }
    return rf_pipeline, rf_parameters, xgb_pipeline, xgb_parameters


def calculate_metrics(model_name, split_name, y_true, predictions, probabilities):
    return {
        "Split": split_name,
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
    }


def save_confusion_matrix(y_true, predictions, model_name, split_name, plot_dir):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, predictions, labels=[0, 1]),
        display_labels=["Negative (0)", "Positive (1)"],
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{model_name} Confusion Matrix ({split_name})", weight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    fig.savefig(plot_dir / f"{safe_name}_confusion_matrix_{split_name}.png", dpi=180)
    plt.close(fig)


def save_feature_importance(pipeline, feature_columns, model_name, split_name, plot_dir):
    classifier = pipeline.named_steps["classifier"]
    importances = pd.Series(classifier.feature_importances_, index=feature_columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(importances.index, importances.values)
    ax.set_title(f"{model_name} Feature Importance ({split_name})", weight="bold")
    ax.set_xlabel("Importance score")
    ax.set_ylabel("Input feature")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    fig.savefig(plot_dir / f"{safe_name}_feature_importance_{split_name}.png", dpi=180)
    plt.close(fig)
    return importances


def save_xgboost_loss_curve(best_pipeline, X_train, y_train, X_test, y_test, split_name, plot_dir):
    """Fit best XGBoost configuration with eval_set for train/test log-loss curves."""
    imputer = clone(best_pipeline.named_steps["imputer"])
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    classifier = clone(best_pipeline.named_steps["classifier"])
    classifier.set_params(eval_metric="logloss")
    classifier.fit(
        X_train_imputed, y_train,
        eval_set=[(X_train_imputed, y_train), (X_test_imputed, y_test)],
        verbose=False,
    )
    history = classifier.evals_result()
    train_loss = history["validation_0"]["logloss"]
    test_loss = history["validation_1"]["logloss"]
    rounds = np.arange(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds, train_loss, label="Training log-loss", linewidth=2)
    ax.plot(rounds, test_loss, label="Test log-loss", linewidth=2)
    ax.set_title(f"XGBoost Training vs Test Log-Loss ({split_name})", weight="bold")
    ax.set_xlabel("Boosting round (number of trees)")
    ax.set_ylabel("Log-loss (lower is better)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / f"xgboost_loss_curve_{split_name}.png", dpi=180)
    plt.close(fig)


def save_random_forest_tree_curve(best_pipeline, X_train, y_train, X_test, y_test,
                                  split_name, plot_dir):
    """Plot train/test F1 as the number of Random Forest trees changes."""
    base_classifier = best_pipeline.named_steps["classifier"]
    imputer = clone(best_pipeline.named_steps["imputer"])
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    tree_counts = [10, 25, 50, 75, 100, 150, 200, 300, 400]
    train_scores, test_scores = [], []

    for tree_count in tree_counts:
        model = clone(base_classifier).set_params(n_estimators=tree_count)
        model.fit(X_train_imputed, y_train)
        train_scores.append(f1_score(y_train, model.predict(X_train_imputed), zero_division=0))
        test_scores.append(f1_score(y_test, model.predict(X_test_imputed), zero_division=0))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tree_counts, train_scores, marker="o", label="Training F1")
    ax.plot(tree_counts, test_scores, marker="o", label="Test F1")
    ax.axvline(base_classifier.n_estimators, linestyle="--",
               label=f"Selected: {base_classifier.n_estimators} trees")
    ax.set_title(f"Random Forest F1 vs Number of Trees ({split_name})", weight="bold")
    ax.set_xlabel("Number of trees (n_estimators)")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / f"random_forest_tree_curve_{split_name}.png", dpi=180)
    plt.close(fig)


def run_pipeline(input_path: Path, output_dir: Path, n_iter: int, cv_folds: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)

    data, feature_columns = load_and_clean_excel(input_path)
    X = data[feature_columns]
    y = data[TARGET_COLUMN]

    print("\nDATASET SUMMARY")
    print(f"Records: {len(data)} | Features: {len(feature_columns)}")
    print("Class counts:")
    print(y.value_counts().sort_index().rename(index={0: "Negative (0)", 1: "Positive (1)"}))
    print(f"Missing predictor values before model imputation: {int(X.isna().sum().sum())}")
    print("Rows dropped: 0")

    # Save a transparent cleaned copy. Missing predictor values remain missing here;
    # imputation happens inside the model pipelines to avoid train/test leakage.
    cleaned_export = data.copy()
    cleaned_export.to_excel(output_dir / "cleaned_data_before_model_imputation.xlsx", index=False)

    correlation = save_eda_plots(data, feature_columns, plot_dir)
    correlation.to_csv(output_dir / "correlation_matrix.csv")

    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())
    class_ratio = negative_count / positive_count
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    result_rows = []
    parameter_rows = []
    all_importances = []

    for split_name, test_size in [("80_20", 0.20), ("70_30", 0.30)]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )
        rf_pipe, rf_space, xgb_pipe, xgb_space = make_model_pipelines(class_ratio)

        searches = [
            ("Random Forest", rf_pipe, rf_space),
            ("XGBoost", xgb_pipe, xgb_space),
        ]

        for model_name, pipeline, parameter_space in searches:
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=parameter_space,
                n_iter=n_iter,
                scoring="f1",
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                refit=True,
                verbose=0,
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_

            predictions = best_model.predict(X_test)
            probabilities = best_model.predict_proba(X_test)[:, 1]
            result_rows.append(calculate_metrics(
                model_name, split_name.replace("_", "/"),
                y_test, predictions, probabilities
            ))
            parameter_rows.append({
                "Split": split_name.replace("_", "/"),
                "Model": model_name,
                "Best_CV_F1": search.best_score_,
                "Best_parameters": json.dumps(search.best_params_, sort_keys=True),
            })

            safe_name = model_name.lower().replace(" ", "_")
            joblib.dump(best_model, model_dir / f"{safe_name}_{split_name}.joblib")
            save_confusion_matrix(y_test, predictions, model_name, split_name, plot_dir)
            importance = save_feature_importance(
                best_model, feature_columns, model_name, split_name, plot_dir
            )
            importance.name = f"{model_name}_{split_name}"
            all_importances.append(importance)

            if model_name == "XGBoost":
                save_xgboost_loss_curve(
                    best_model, X_train, y_train, X_test, y_test, split_name, plot_dir
                )
            else:
                save_random_forest_tree_curve(
                    best_model, X_train, y_train, X_test, y_test, split_name, plot_dir
                )

            print(f"Finished {model_name} on {split_name.replace('_', '/')}.")

    results = pd.DataFrame(result_rows)
    parameters = pd.DataFrame(parameter_rows)
    importance_table = pd.concat(all_importances, axis=1).reset_index(names="Feature")

    print("\nTEST-SET RESULTS")
    print(results.round(4).to_string(index=False))
    print("\nBEST HYPERPARAMETERS")
    print(parameters.to_string(index=False))

    results.to_csv(output_dir / "model_results.csv", index=False)
    parameters.to_csv(output_dir / "best_parameters.csv", index=False)
    importance_table.to_csv(output_dir / "feature_importance.csv", index=False)

    with pd.ExcelWriter(output_dir / "classification_results.xlsx") as writer:
        results.to_excel(writer, sheet_name="Test_Results", index=False)
        parameters.to_excel(writer, sheet_name="Best_Parameters", index=False)
        importance_table.to_excel(writer, sheet_name="Feature_Importance", index=False)
        data.to_excel(writer, sheet_name="Cleaned_Data", index=False)

    print(f"\nAll outputs saved in: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="End-to-end classification project pipeline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "MLNN_assignment_data_2026A.xlsx",
        help="Path to the original Excel dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("classification_output"),
        help="Folder where plots, results and models will be saved.",
    )
    parser.add_argument("--n-iter", type=int, default=8,
                        help="RandomizedSearchCV combinations per model and split.")
    parser.add_argument("--cv-folds", type=int, default=3,
                        help="Number of stratified CV folds.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Excel file not found: {args.input}\n"
            "Place it beside this script or pass its path using --input."
        )
    run_pipeline(args.input, args.output, args.n_iter, args.cv_folds)


if __name__ == "__main__":
    main()
