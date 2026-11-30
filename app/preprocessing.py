"""Preprocessing: every preparation step of the notebook, with its effect on the data."""

import numpy as np
import streamlit as st

from app import charts
from app.common import (
    SPLIT_COLORS,
    label,
    load_attempts,
    load_metadata,
    load_table,
    number_format,
)

meta = load_metadata()
attempts = load_attempts()
train = attempts.loc[attempts.split == "train"]

st.title("Preprocessing choices")
cleaning_tab, missing_tab, scaling_tab, split_tab = st.tabs(
    [
        "1. Cleaning",
        "2. Missing values",
        "3. Skew and scaling",
        "4. Train / validation / test",
    ],
    key="preprocessing_tab",
    on_change="rerun",
)

# Cleaning
if cleaning_tab.open:
    with cleaning_tab:
        st.markdown(
            "Each step removes or corrects rows for a stated reason. No step uses a fitted value, "
            "so doing them before the split cannot leak information."
        )
        log = load_table("cleaning_log")
        st.dataframe(
            log,
            hide_index=True,
            column_config=number_format(
                ["rows before", "rows after", "removed"], "localized"
            ),
            alt="The cleaning steps in order, with the rows before and after each step and the reason for it",
        )
        charts.bar(
            log,
            "step",
            "rows after",
            horizontal=True,
            title="Rows left after each step",
            y_name="rows left",
            alt="Rows left after each cleaning step, from 2.8 million raw submissions down to the modelling rows.",
        )
        st.info(
            "The API stores the *final* verdict. A submission judged on the full `TESTS` "
            "had passed the pretests, so during the round the contestant saw it as accepted, even if it failed later. "
            "These rows are corrected to 'passed' before any feature is computed. Compilation errors and submissions "
            "skipped on the pretests have no usable live result and are dropped.",
            title="Correcting the verdicts",
        )

# Missing values
if missing_tab.open:
    with missing_tab:
        st.markdown(
            "Missing values here are **structural**: a first attempt has no previous attempt, and a rate has no "
            "value when its denominator is zero. They are filled with the training median, and a 0/1 column "
            "records that the value was missing, so the model can still use that fact."
        )
        stats = load_table("feature_stats")
        missing = stats.loc[
            stats["missing %"] > 0, ["feature", "missing %"]
        ].sort_values("missing %", ascending=False)
        missing["feature"] = missing.feature.map(label)
        charts.bar(
            missing,
            "feature",
            "missing %",
            horizontal=True,
            title="Features with missing values",
            y_name="missing in the training rounds (%)",
            alt="Share of missing values per feature on the training rounds, for the features that have any.",
        )
        st.markdown(
            "Two hidden missing values were found in the raw data: a rating of `0` means the account has no "
            "rating yet, and `memory_bytes` is `0` for most submissions. The rating zeros are set to missing and "
            "the memory column is dropped. Rating is not in the chart above because a zero only occurs in a "
            "contestant's first round in the data, and those rows are outside the modelling population."
        )

# Skew and scaling
if scaling_tab.open:
    with scaling_tab:
        st.markdown(
            "Logistic regression and the neural network depend on the scale of their inputs. For them, "
            "right-skewed counts are log-transformed and every numeric feature is standardised. "
            "Gradient boosting splits on thresholds, so it gets the raw values."
        )
        feature = st.selectbox(
            "Feature",
            meta["numeric"],
            format_func=label,
            index=meta["numeric"].index("crowd_solvers"),
        )
        values = train[feature].dropna().sample(40_000, random_state=0).astype(float)
        use_log = feature in meta["log_features"]
        transformed = np.log1p(values) if use_log else values
        standardised = (transformed - transformed.mean()) / transformed.std()
        columns = st.columns(3)
        for column, data, title in zip(
            columns,
            [values, transformed, standardised],
            [
                "Raw",
                "After log1p" if use_log else "No log transform (not skewed)",
                "Standardised",
            ],
        ):
            with column:
                charts.histogram(
                    data,
                    title=f"{title} · skew {data.skew():.2f}",
                    height=320,
                    alt=f"Distribution of '{label(feature)}': {title.lower()}, with a skew of {data.skew():.2f}.",
                )
        st.caption(
            f"Log-transformed features: {', '.join(meta['log_features'])}. "
            "The medians, means and standard deviations are learned from training rows only, inside the model pipeline."
        )
        st.markdown(
            "Extreme values (for example 46 attempts on one problem) are real rare events and not errors, "
            "so no rows are removed as outliers."
        )

# Split
if split_tab.open:
    with split_tab:
        st.markdown(
            "Rows of one round share problems, crowd and contestants, so a random row split would leak. "
            "The split is **by whole round, in time order**: train on the past, test on the future."
        )
        rounds = load_table("round_summary")
        charts.bar(
            rounds,
            "round_no",
            "model_rows",
            color_by="split",
            colors=SPLIT_COLORS,
            tooltip=["name", "start_date", "solved_later", "split"],
            title="Modelling rows per round",
            x_name="round number (time order)",
            y_name="modelling rows",
            alt="Modelling rows in each round, coloured by training, validation and test rounds. The first three rounds have none.",
        )
        summary = attempts.groupby("split", sort=False).agg(
            rounds=("round_no", lambda s: f"{s.min()} to {s.max()}"),
            rows=("user_id", "size"),
            contestants=("user_id", "nunique"),
            solved_later=("solved_later", "mean"),
        )
        formats = number_format(["rows", "contestants"], "localized")
        formats.update(number_format(["solved_later"], "percent"))
        st.dataframe(
            summary,
            column_config=formats,
            alt="Rounds, rows, contestants and share solved later in the training, validation and test parts",
        )
