"""Loaders, labels and small helpers shared by all pages of the app."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
TARGET = "solved_later"

FEATURE_LABELS = {
    "minutes_left": "Minutes left in the round",
    "frac_left": "Fraction of the round left",
    "attempt_no": "Attempt number on this problem",
    "tests_passed": "Tests passed by the rejected submission",
    "run_time_ms": "Run time of the submission (ms)",
    "minutes_since_prev_attempt": "Minutes since the previous attempt",
    "minutes_since_first_attempt": "Minutes since the first attempt",
    "tests_passed_change": "Change in tests passed vs previous attempt",
    "same_verdict_as_prev": "Same verdict as the previous attempt (0/1)",
    "solved_so_far": "Problems solved so far in this round",
    "rejections_so_far": "Rejections so far in this round",
    "problem_points": "Problem score (points)",
    "problem_position": "Problem position in the round (0 = first, 1 = last)",
    "crowd_solvers": "Contestants who have solved the problem so far",
    "crowd_solve_share": "Share of active contestants who have solved it",
    "crowd_pass_rate": "Share of submissions on this problem that passed",
    "crowd_failed_users": "Other contestants who have failed it so far",
    "crowd_recovery_rate": "Share of those who failed it and have recovered",
    "rating": "Rating before the round",
    "hist_rounds": "Earlier rated rounds",
    "hist_solved_per_round": "Problems solved per earlier round",
    "hist_accept_rate": "Share of attempted problems solved in earlier rounds",
    "hist_failed_problems": "Problems failed at first try in earlier rounds",
    "hist_recovery_rate": "Recovery rate in earlier rounds",
    "days_since_last_round": "Days since the last round",
    "last_rating_change": "Rating change in the previous round",
    "verdict": "Rejection verdict",
    "language_family": "Programming language",
}
SPLIT_COLORS = {
    "history only": "#bdbdbd",  # grey
    "train": "#4c78a8",  # blue
    "validation": "#f58518",  # orange
    "test": "#e45756",  # red
}
OUTCOME_COLORS = {
    "not solved": "#e45756",  # red
    "solved later": "#4c78a8",  # blue
}


@st.cache_data
def load_metadata() -> dict:
    return json.loads((MODELS / "metadata.json").read_text())


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / f"{name}.csv")


@st.cache_data
def load_attempts() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "attempts.parquet")


@st.cache_data
def load_raw(name: str) -> pd.DataFrame:
    file_name = {
        "contests": "contests.csv",
        "problems": "problems.csv",
        "rating_changes": "rating_changes.csv.gz",
    }[name]
    return pd.read_csv(RAW / file_name)


@st.cache_resource
def load_model():
    with open(MODELS / "final_model.pkl", "rb") as file:
        return pickle.load(file)


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def number_format(columns, format):
    return {column: st.column_config.NumberColumn(format=format) for column in columns}


def share_by_group(frame, column, n_bins=10):
    """Share solved later per value of `column`; numbers are cut into bins first."""
    data = frame[[column, TARGET]].dropna()
    if column not in data.select_dtypes("number") or data[column].nunique() <= 12:
        groups = data[column]
    else:
        bins = pd.qcut(data[column], q=n_bins, duplicates="drop")
        groups = (
            data.groupby(bins, observed=True)[column]
            .transform("median")
            .astype(float)
            .round(2)
        )
    out = (
        data.groupby(groups, observed=True)[TARGET]
        .agg(share="mean", rows="size")
        .reset_index()
    )
    return out.rename(columns={out.columns[0]: column})


def evaluate(y_true, probability, threshold=0.5):
    """The same metrics as in the notebook, for one model's predicted probabilities."""
    predicted = (np.asarray(probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, probability),
        "PR-AUC": average_precision_score(y_true, probability),
        "Brier": brier_score_loss(y_true, probability),
        "Log loss": log_loss(y_true, probability, labels=[0, 1]),
        "Accuracy": accuracy_score(y_true, predicted),
        "Balanced acc.": balanced_accuracy_score(y_true, predicted),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall (TPR)": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity (TNR)": tn / (tn + fp) if tn + fp else np.nan,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
    }


def thin(*arrays, points=400):
    step = max(1, len(arrays[0]) // points)
    keep = np.arange(0, len(arrays[0]), step)
    if keep[-1] != len(arrays[0]) - 1:
        keep = np.append(keep, len(arrays[0]) - 1)
    return [np.asarray(a)[keep] for a in arrays]
