#!/usr/bin/env python3
"""
Diabetes classification pipeline
================================

Runs the whole analysis from the raw Excel file to the final results:

    1. Load the Excel sheet and clean it (text -> numbers, placeholders -> missing,
       impossible values -> missing, duplicates removed, target encoded as 0/1).
    2. Exploratory plots (class balance, feature distributions, correlations,
       features by class).
    3. Train a Random Forest and an XGBoost classifier on two stratified
       train/test splits (80/20 and 70/30). Hyper-parameters are tuned with
       5-fold cross-validation on the *training* data only.
    4. Evaluation plots (confusion matrices, XGBoost loss/F1 per boosting round,
       Random Forest F1 per number of trees, feature importance).
    5. Print and save the results table, best parameters and an
       overfitting (train vs test) table.

Usage
-----
    python run_pipeline.py
    python run_pipeline.py --data path/to/file.xlsx --output-dir results
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so the script also works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# =============================================================================
# Configuration
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = SCRIPT_DIR.parent / "MLNN_assignment_data_2026A.xlsx"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"

RANDOM_SEED = 42
TEST_SPLITS = {"80/20": 0.20, "70/30": 0.30}   # label -> fraction used for testing
CV_FOLDS = 5
# The classes are 65% / 35%, so plain accuracy is misleading (always predicting
# "negative" scores 65%). We tune on the F1 score of the positive (minority) class.
TUNING_METRIC = "f1"
XGB_SEARCH_ITERATIONS = 100      # random-search candidates for XGBoost
RF_CURVE_MAX_TREES = 500         # length of the Random Forest "F1 vs trees" curve
BOOTSTRAP_ROUNDS = 2000          # for the test-set F1 confidence interval

TARGET = "outcome"
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree_func", "age"]
INTEGER_FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
                    "insulin", "age"]
# A value of 0 is physiologically impossible for these, so it means "not recorded".
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
SENTINEL_VALUE = -999            # code used for "missing" in some cells
VALID_AGE_RANGE = (0, 110)       # ages outside this are data-entry errors

# Words in the raw column headers -> clean column names.
HEADER_KEYWORDS = [("pregnan", "pregnancies"), ("gluc", "glucose"),
                   ("blood", "blood_pressure"), ("skin", "skin_thickness"),
                   ("insulin", "insulin"), ("bmi", "bmi"),
                   ("pedigree", "diabetes_pedigree_func"),
                   ("outcome", TARGET), ("target", TARGET)]

# Text that stands for "no value".
MISSING_TOKENS = {"", "?", "missing", "null", "n/a", "na", "none", "nan"}
# A number with optional unit suffix, e.g. "116 mg/dL", "28.1 kg/m2", "43,1".
NUMBER_PATTERN = re.compile(
    r"^(-?\d+(?:[.,]\d+)?)\s*(mg/dl|mmhg|kg/m2|kg/m²|mm|mu u/ml)?$", re.IGNORECASE)
# Every spelling of the target found in the data -> 0 / 1.
TARGET_LABELS = {"0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
                 "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1}

# Plot appearance
COLOR_NEGATIVE, COLOR_POSITIVE = "#3b6fb6", "#d9622b"
COLOR_TRAIN, COLOR_TEST = "#2a7f62", "#7b3fa0"
FEATURE_LABELS = {
    "pregnancies": "Pregnancies (count)", "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)", "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m²)",
    "diabetes_pedigree_func": "Diabetes pedigree function", "age": "Age (years)"}


def short_name(feature):
    """'Glucose (mg/dL)' -> 'Glucose' (used for titles and tick labels)."""
    return FEATURE_LABELS[feature].split(" (")[0]


def set_plot_style():
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False})


def save_figure(fig, path, **kwargs):
    fig.savefig(path, dpi=200, **kwargs)
    plt.close(fig)
    print(f"  saved {path.name}")


# =============================================================================
# 1. Loading and cleaning
# =============================================================================
def load_raw_table(path):
    """Read the sheet as text-like cells. The header is the first non-empty row."""
    sheet = pd.read_excel(path, header=None, dtype=object,
                          keep_default_na=False, na_values=[])
    has_content = sheet.apply(lambda row: any(str(v).strip() != "" for v in row), axis=1)
    header_position = int(has_content.idxmax())
    table = sheet.iloc[header_position + 1:].copy()
    table.columns = [str(c) for c in sheet.iloc[header_position]]
    return table[has_content.iloc[header_position + 1:]]    # drop fully blank rows


def standardise_column_names(table):
    """Map the messy headers (spaces, units, capitals) to clean snake_case names."""
    renames = {}
    for column in table.columns:
        name = column.strip().lower()
        if name == "age":
            renames[column] = "age"
            continue
        for keyword, clean_name in HEADER_KEYWORDS:
            if keyword in name:
                renames[column] = clean_name
                break
    missing = set(FEATURES + [TARGET]) - set(renames.values())
    if missing:
        raise ValueError(f"Could not find columns for: {sorted(missing)}")
    return table.rename(columns=renames)[FEATURES + [TARGET]], renames


def parse_number(value, column, log):
    """Turn one cell into a float (or NaN) and record which fix was applied."""
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)
    text = str(value).strip()
    if text.lower() in MISSING_TOKENS:
        log[column][f"placeholder text '{text}' -> missing"] += 1
        return np.nan
    if text.lower() == "zero":
        log[column]["word 'zero' -> 0"] += 1
        return 0.0
    if len(text) >= 2 and text[0] == text[-1] == '"':           # "0.627" -> 0.627
        text = text[1:-1].strip()
        log[column]["quoted number -> number"] += 1
    match = NUMBER_PATTERN.match(text)
    if not match:
        raise ValueError(f"Cannot interpret {value!r} in column {column!r}")
    number, unit = match.groups()
    if unit:
        log[column][f"unit suffix '{unit}' removed"] += 1
    if "," in number:                                           # 43,1 -> 43.1
        log[column]["decimal comma -> decimal point"] += 1
        number = number.replace(",", ".")
    return float(number)


def parse_target(value):
    """Map all spellings (1, '1', 'Yes', ' true ', 'Pos', ...) to 0 / 1."""
    key = str(int(value)) if isinstance(value, (int, float)) else str(value).strip().lower()
    if key not in TARGET_LABELS:
        raise ValueError(f"Unknown target label {value!r}")
    return TARGET_LABELS[key]


def clean_dataset(table):
    """Return the cleaned data (missing values still NaN), a change log and the dropped rows."""
    log = defaultdict(Counter)                                  # column -> change -> count
    table, renames = standardise_column_names(table)

    data = pd.DataFrame(index=table.index)
    for feature in FEATURES:
        data[feature] = table[feature].map(lambda v, f=feature: parse_number(v, f, log))
    data[TARGET] = table[TARGET].map(parse_target)
    log[TARGET]["text/boolean/padded label -> 0/1"] = int(
        sum(not isinstance(v, int) for v in table[TARGET]))

    # Sentinel codes and impossible values become missing (they are not real numbers).
    for feature in FEATURES:
        is_sentinel = data[feature] == SENTINEL_VALUE
        if is_sentinel.any():
            log[feature][f"{SENTINEL_VALUE} sentinel -> missing"] = int(is_sentinel.sum())
            data.loc[is_sentinel, feature] = np.nan
    low, high = VALID_AGE_RANGE
    bad_age = (data["age"] < low) | (data["age"] > high)
    if bad_age.any():
        values = ", ".join(str(int(v)) for v in data.loc[bad_age, "age"])
        log["age"][f"impossible age ({values}) -> missing"] = int(bad_age.sum())
        data.loc[bad_age, "age"] = np.nan
    for feature in ZERO_MEANS_MISSING:
        is_zero = data[feature] == 0
        log[feature]["physiologically impossible 0 -> missing"] = int(is_zero.sum())
        data.loc[is_zero, feature] = np.nan

    # Exact duplicate rows add no information and would leak between train and test.
    is_duplicate = data.duplicated(keep="first")
    dropped_excel_rows = [int(i) + 1 for i in data.index[is_duplicate]]  # 1-based sheet rows
    data = data[~is_duplicate].reset_index(drop=True)
    return data, log, renames, dropped_excel_rows


def impute_with_median(data, log):
    """Fill remaining gaps with each column's median (the target is not used).

    This copy is for the cleaned-data file and the EDA plots. The models do NOT use
    it: they impute again inside each cross-validation fold to avoid leakage.
    """
    imputed = data.copy()
    medians = {}
    for feature in FEATURES:
        median = imputed[feature].median()
        if feature in INTEGER_FEATURES:
            median = float(round(median))
        medians[feature] = median
        n_missing = int(imputed[feature].isna().sum())
        if n_missing:
            log[feature][f"imputed with median ({median:g})"] = n_missing
        imputed[feature] = imputed[feature].fillna(median)
    for feature in INTEGER_FEATURES:
        imputed[feature] = imputed[feature].astype(int)
    return imputed, medians


def build_change_log(log, renames, dropped_excel_rows):
    rows = [{"column": column, "change": change, "cells affected": count}
            for column in FEATURES + [TARGET] for change, count in log[column].items()]
    rows.append({"column": "(all)", "cells affected": len(dropped_excel_rows),
                 "change": "exact duplicate rows removed (sheet rows "
                           + ", ".join(map(str, dropped_excel_rows)) + ")"})
    for old, new in renames.items():
        if old != new:
            rows.append({"column": new, "change": f"column renamed from {old!r}",
                         "cells affected": None})
    # "Int64" keeps counts as whole numbers even though the rename rows have no count
    return pd.DataFrame(rows).astype({"cells affected": "Int64"})


# =============================================================================
# 2. Exploratory plots
# =============================================================================
def plot_class_balance(data, path):
    counts = data[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    bars = ax.bar(["Negative (0)", "Positive (1)"], counts.values,
                  color=[COLOR_NEGATIVE, COLOR_POSITIVE], width=0.6)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n + 8, f"{n}  ({n / len(data):.1%})",
                ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set(title="Class balance of the diabetes outcome", xlabel="Outcome class",
           ylabel="Number of patients")
    fig.tight_layout()
    save_figure(fig, path)


def plot_feature_distributions(data, path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, feature in zip(axes.ravel(), FEATURES):
        is_count = feature == "pregnancies"
        sns.histplot(data[feature], discrete=is_count, bins="auto" if is_count else 30,
                     color="#4a5a78", edgecolor="white", ax=ax)
        median = data[feature].median()
        ax.axvline(median, color="#c0392b", ls="--", lw=1.8, label=f"median = {median:g}")
        ax.set(title=short_name(feature), xlabel=FEATURE_LABELS[feature],
               ylabel="Number of patients")
        ax.legend(frameon=False, fontsize=11)
    fig.suptitle(f"Distribution of each input feature (n = {len(data)})", fontsize=15, y=1.0)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")


def plot_correlation_matrix(data, path):
    columns = FEATURES + [TARGET]
    names = [short_name(c).replace("Diabetes pedigree function", "Pedigree func.")
             if c in FEATURES else "Outcome" for c in columns]
    correlation = data[columns].corr()
    upper_triangle = np.triu(np.ones_like(correlation, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(correlation, mask=upper_triangle, annot=True, fmt=".2f",
                annot_kws={"size": 12}, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.8, xticklabels=names, yticklabels=names,
                cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
    ax.set_title("Correlation matrix of features and outcome")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    save_figure(fig, path)


def plot_features_by_class(data, path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    palette = {0: COLOR_NEGATIVE, 1: COLOR_POSITIVE}
    for ax, feature in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=data, x=TARGET, y=feature, hue=TARGET, palette=palette,
                    legend=False, width=0.55, fliersize=3, ax=ax)
        means = data.groupby(TARGET)[feature].mean()
        ax.scatter([0, 1], means.values, marker="D", s=55, color="white",
                   edgecolor="black", zorder=5, label="mean")
        ax.set_xticks([0, 1], ["Negative", "Positive"])
        ax.set(title=short_name(feature), xlabel="Outcome class",
               ylabel=FEATURE_LABELS[feature])
    axes[0, 0].legend(frameon=False, fontsize=11, loc="upper left")
    fig.suptitle("Feature values by outcome class (box = quartiles, diamond = mean)",
                 fontsize=15, y=1.0)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")


# =============================================================================
# 3. Models, tuning and evaluation
# =============================================================================
def make_pipeline(model):
    """Median imputation + model. Fitting the pipeline imputes with *training* medians only."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def make_searches(positive_weight, cv):
    """One hyper-parameter search per model, both optimising TUNING_METRIC."""
    random_forest = GridSearchCV(
        make_pipeline(RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1)),
        param_grid={"model__n_estimators": [200, 500],
                    "model__max_depth": [None, 5, 10],
                    "model__min_samples_leaf": [1, 3, 5],
                    "model__max_features": ["sqrt", 0.5],
                    "model__class_weight": [None, "balanced"]},
        scoring=TUNING_METRIC, cv=cv, n_jobs=-1)
    xgboost = RandomizedSearchCV(
        make_pipeline(XGBClassifier(random_state=RANDOM_SEED, n_jobs=1, tree_method="hist",
                                    eval_metric="logloss", importance_type="gain")),
        param_distributions={"model__n_estimators": randint(100, 600),
                             "model__max_depth": randint(2, 7),
                             "model__learning_rate": uniform(0.01, 0.19),
                             "model__subsample": uniform(0.6, 0.4),
                             "model__colsample_bytree": uniform(0.6, 0.4),
                             "model__min_child_weight": randint(1, 8),
                             "model__gamma": uniform(0, 2),
                             "model__scale_pos_weight": [1.0, round(positive_weight, 2)]},
        n_iter=XGB_SEARCH_ITERATIONS, scoring=TUNING_METRIC, cv=cv, n_jobs=-1,
        random_state=RANDOM_SEED)
    return {"Random Forest": random_forest, "XGBoost": xgboost}


def tune_and_evaluate(data):
    """Tune both models on both splits. Returns the results table, best parameters and fits."""
    features, target = data[FEATURES], data[TARGET]
    positive_weight = (target == 0).sum() / (target == 1).sum()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    results, best_params, fitted = [], {}, {}
    for split_name, test_fraction in TEST_SPLITS.items():
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=test_fraction, stratify=target,
            random_state=RANDOM_SEED)
        for model_name, search in make_searches(positive_weight, cv).items():
            started = time.time()
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_            # already refitted on all training data
            y_pred = pipeline.predict(X_test)
            results.append({
                "Split": split_name, "Model": model_name,
                "Train n": len(X_train), "Test n": len(X_test),
                "CV F1 (best)": round(search.best_score_, 3),
                "Accuracy": round(accuracy_score(y_test, y_pred), 3),
                "Precision": round(precision_score(y_test, y_pred), 3),
                "Recall": round(recall_score(y_test, y_pred), 3),
                "F1": round(f1_score(y_test, y_pred), 3)})
            best_params[f"{model_name} | {split_name}"] = {
                key.replace("model__", ""): (value.item() if hasattr(value, "item") else value)
                for key, value in search.best_params_.items()}
            fitted[(model_name, split_name)] = {
                "pipeline": pipeline, "X_train": X_train, "X_test": X_test,
                "y_train": y_train.to_numpy(), "y_test": y_test.to_numpy(),
                "pred_train": pipeline.predict(X_train), "pred_test": y_pred}
            print(f"  {model_name} {split_name}: tuned in {time.time() - started:.0f}s")
    return pd.DataFrame(results), best_params, fitted


def overfitting_table(fitted, results):
    """Train vs test scores plus a bootstrap 95% interval for the test F1."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for (model_name, split_name), fit in fitted.items():
        y_test, pred_test = fit["y_test"], fit["pred_test"]
        boot_f1 = []
        for _ in range(BOOTSTRAP_ROUNDS):
            idx = rng.integers(0, len(y_test), len(y_test))
            boot_f1.append(f1_score(y_test[idx], pred_test[idx], zero_division=0))
        low, high = np.percentile(boot_f1, [2.5, 97.5])
        cv_f1 = results[(results.Model == model_name) & (results.Split == split_name)]["CV F1 (best)"].iloc[0]
        rows.append({
            "Model": model_name, "Split": split_name,
            "Train acc": accuracy_score(fit["y_train"], fit["pred_train"]),
            "Test acc": accuracy_score(y_test, pred_test),
            "Train recall": recall_score(fit["y_train"], fit["pred_train"]),
            "Test recall": recall_score(y_test, pred_test),
            "Train F1": f1_score(fit["y_train"], fit["pred_train"]),
            "Test F1": f1_score(y_test, pred_test),
            "Test F1 95% CI low": low, "Test F1 95% CI high": high, "CV F1": cv_f1})
    return pd.DataFrame(rows).round(3)


# =============================================================================
# 4. Evaluation plots
# =============================================================================
def imputed_arrays(fit):
    """Training/test features after the pipeline's (train-fitted) imputer."""
    imputer = fit["pipeline"].named_steps["impute"]
    return imputer.transform(fit["X_train"]), imputer.transform(fit["X_test"])


def plot_confusion_matrices(fitted, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))
    for row, model_name in enumerate(["Random Forest", "XGBoost"]):
        for col, split_name in enumerate(TEST_SPLITS):
            fit = fitted[(model_name, split_name)]
            counts = confusion_matrix(fit["y_test"], fit["pred_test"])
            share = counts / counts.sum(axis=1, keepdims=True)    # share of each actual class
            ax = axes[row, col]
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{counts[r, c]}\n({share[r, c]:.0%} of row)",
                            ha="center", va="center", fontsize=12, fontweight="bold",
                            color="white" if share[r, c] > 0.55 else "black")
            ax.set_xticks([0, 1], ["Negative", "Positive"])
            ax.set_yticks([0, 1], ["Negative", "Positive"])
            ax.set(xlabel="Predicted class", ylabel="Actual class",
                   title=f"{model_name} – {split_name} split (test n = {counts.sum()})")
            for spine in ax.spines.values():
                spine.set_visible(True)
    fig.suptitle("Confusion matrices on the held-out test sets", fontsize=17)
    fig.tight_layout()
    save_figure(fig, path)


def plot_xgboost_rounds(fitted, path):
    """Train vs test log loss and F1 after every boosting round (diagnostic only)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    for row, split_name in enumerate(TEST_SPLITS):
        fit = fitted[("XGBoost", split_name)]
        X_train, X_test = imputed_arrays(fit)
        y_train, y_test = fit["y_train"], fit["y_test"]
        model = clone(fit["pipeline"].named_steps["model"])      # same tuned parameters
        model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)],
                  verbose=False)
        history = model.evals_result()
        train_loss = np.array(history["validation_0"]["logloss"])
        test_loss = np.array(history["validation_1"]["logloss"])
        rounds = np.arange(1, len(train_loss) + 1)
        best_round = int(test_loss.argmin()) + 1

        ax = axes[row, 0]
        ax.plot(rounds, train_loss, color=COLOR_TRAIN, lw=2.2, label="Train")
        ax.plot(rounds, test_loss, color=COLOR_TEST, lw=2.2, label="Test")
        ax.axvline(best_round, color="grey", ls=":", lw=1.8,
                   label=f"lowest test loss (round {best_round})")
        ax.set(title=f"XGBoost log loss – {split_name} split", xlabel="Boosting round",
               ylabel="Log loss (lower is better)")
        ax.legend(frameon=False, fontsize=11)

        checkpoints = np.arange(1, len(rounds) + 1, 5)
        f1_by_round = {name: [] for name in ("Train", "Test")}
        for k in checkpoints:
            for name, X, y in (("Train", X_train, y_train), ("Test", X_test, y_test)):
                prob = model.predict_proba(X, iteration_range=(0, k))[:, 1]
                f1_by_round[name].append(f1_score(y, (prob > 0.5).astype(int)))
        ax = axes[row, 1]
        ax.plot(checkpoints, f1_by_round["Train"], color=COLOR_TRAIN, lw=2.2, label="Train")
        ax.plot(checkpoints, f1_by_round["Test"], color=COLOR_TEST, lw=2.2, label="Test")
        ax.set(title=f"XGBoost F1 (positive class) – {split_name} split",
               xlabel="Boosting round", ylabel="F1 score (higher is better)")
        ax.legend(frameon=False, fontsize=11, loc="lower right")
    fig.suptitle("XGBoost: training vs test performance across boosting rounds", fontsize=17)
    fig.tight_layout()
    save_figure(fig, path)


def plot_forest_tree_curve(fitted, path):
    """F1 as the forest grows, using the first k trees of one 500-tree forest."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, split_name in zip(axes, TEST_SPLITS):
        fit = fitted[("Random Forest", split_name)]
        X_train, X_test = imputed_arrays(fit)
        y_train, y_test = fit["y_train"], fit["y_test"]
        tuned_trees = fit["pipeline"].named_steps["model"].n_estimators
        forest = clone(fit["pipeline"].named_steps["model"])
        forest.set_params(n_estimators=RF_CURVE_MAX_TREES).fit(X_train, y_train)
        # Running average of the individual trees' probabilities = forest of size k.
        sum_train = np.cumsum([t.predict_proba(X_train)[:, 1] for t in forest.estimators_], axis=0)
        sum_test = np.cumsum([t.predict_proba(X_test)[:, 1] for t in forest.estimators_], axis=0)
        sizes = np.arange(1, RF_CURVE_MAX_TREES + 1)
        f1_train = [f1_score(y_train, (sum_train[k - 1] / k > 0.5).astype(int)) for k in sizes]
        f1_test = [f1_score(y_test, (sum_test[k - 1] / k > 0.5).astype(int)) for k in sizes]
        ax.plot(sizes, f1_train, color=COLOR_TRAIN, lw=1.8, label="Train")
        ax.plot(sizes, f1_test, color=COLOR_TEST, lw=1.8, label="Test")
        ax.axvline(tuned_trees, color="grey", ls=":", lw=1.8,
                   label=f"tuned n_estimators = {tuned_trees}")
        ax.set(title=f"Random Forest – {split_name} split", xlabel="Number of trees",
               ylabel="F1 score (positive class)")
        ax.set_ylim(bottom=0.42)
        ax.legend(frameon=False, fontsize=11, loc="lower right")
    fig.suptitle("Random Forest: F1 vs number of trees (other parameters as tuned)", fontsize=17)
    fig.tight_layout()
    save_figure(fig, path)


def plot_feature_importance(fitted, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for row, model_name in enumerate(["Random Forest", "XGBoost"]):
        for col, split_name in enumerate(TEST_SPLITS):
            model = fitted[(model_name, split_name)]["pipeline"].named_steps["model"]
            importance = pd.Series(model.feature_importances_, index=FEATURES)
            importance = (importance / importance.sum()).sort_values()   # shares add up to 1
            ax = axes[row, col]
            ax.barh([short_name(f) for f in importance.index], importance.values, color="#4a5a78")
            for position, value in enumerate(importance.values):
                ax.text(value + 0.005, position, f"{value:.2f}", va="center", fontsize=11)
            ax.set_xlim(0, importance.max() * 1.18)
            ax.set_xlabel("Share of total importance "
                          + ("(impurity)" if row == 0 else "(gain)"))
            ax.set_title(f"{model_name} – {split_name} split")
    fig.suptitle("Feature importance of the tuned models", fontsize=17)
    fig.tight_layout()
    save_figure(fig, path)


# =============================================================================
# Main
# =============================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(description="Diabetes classification pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_FILE,
                        help="Excel file with the raw data (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="folder for plots and tables (default: %(default)s)")
    return parser.parse_args()


def main():
    args = parse_arguments()
    if not args.data.exists():
        raise SystemExit(f"Data file not found: {args.data}\n"
                         "Put the Excel file next to this script or pass --data PATH.")
    plots_dir = args.output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)

    # ---- 1. load and clean ---------------------------------------------------
    print("\n[1/4] Loading and cleaning the data")
    raw = load_raw_table(args.data)
    print(f"  read {len(raw)} rows x {raw.shape[1]} columns from {args.data.name}")
    cleaned, log, renames, dropped_rows = clean_dataset(raw)
    cleaned_filled, _ = impute_with_median(cleaned, log)
    change_log = build_change_log(log, renames, dropped_rows)
    cleaned_filled.to_csv(args.output_dir / "cleaned_data.csv", index=False)
    cleaned.to_csv(args.output_dir / "cleaned_data_unimputed.csv", index=False)
    change_log.to_csv(args.output_dir / "change_log.csv", index=False)
    balance = cleaned[TARGET].value_counts().sort_index()
    print(f"  {len(cleaned)} rows after removing {len(dropped_rows)} duplicates; "
          f"class 0 = {balance[0]}, class 1 = {balance[1]}")
    print("\nCleaning change log:")
    print(change_log.to_string(index=False))

    # ---- 2. exploratory plots (on the median-filled copy) ---------------------
    print("\n[2/4] Exploratory plots")
    plot_class_balance(cleaned_filled, plots_dir / "01_class_balance.png")
    plot_feature_distributions(cleaned_filled, plots_dir / "02_feature_distributions.png")
    plot_correlation_matrix(cleaned_filled, plots_dir / "03_correlation_matrix.png")
    plot_features_by_class(cleaned_filled, plots_dir / "04_features_by_class.png")

    # ---- 3. tune and evaluate (imputation happens inside the CV folds) --------
    print(f"\n[3/4] Tuning Random Forest and XGBoost ({CV_FOLDS}-fold CV, metric = {TUNING_METRIC})")
    results, best_params, fitted = tune_and_evaluate(cleaned)
    diagnostics = overfitting_table(fitted, results)
    results.to_csv(args.output_dir / "model_results.csv", index=False)
    diagnostics.to_csv(args.output_dir / "overfitting_diagnostics.csv", index=False)
    (args.output_dir / "best_params.json").write_text(json.dumps(best_params, indent=2))

    # ---- 4. evaluation plots ---------------------------------------------------
    print("\n[4/4] Evaluation plots")
    plot_confusion_matrices(fitted, plots_dir / "05_confusion_matrices.png")
    plot_xgboost_rounds(fitted, plots_dir / "06_xgboost_rounds.png")
    plot_forest_tree_curve(fitted, plots_dir / "07_random_forest_trees.png")
    plot_feature_importance(fitted, plots_dir / "08_feature_importance.png")

    # ---- results ---------------------------------------------------------------
    baseline = max(balance) / balance.sum()
    print("\n" + "=" * 90)
    print("RESULTS (test set, positive class = diabetes)")
    print("=" * 90)
    print(results.to_string(index=False))
    print(f"\nAlways predicting 'negative' would give accuracy {baseline:.3f}.")
    print("\nBest parameters:")
    for name, params in best_params.items():
        print(f"  {name}: {params}")
    print("\nTrain vs test (overfitting check):")
    print(diagnostics.to_string(index=False))
    print(f"\nAll files written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
