"""Data exploration: the raw tables, the modelling table and the correlations between features."""

import pandas as pd
import streamlit as st

from app import charts
from app.common import (
    FEATURE_LABELS,
    OUTCOME_COLORS,
    SPLIT_COLORS,
    TARGET,
    label,
    load_attempts,
    load_metadata,
    load_raw,
    load_table,
    number_format,
    share_by_group,
)

meta = load_metadata()
attempts = load_attempts()

st.title("Data exploration")
raw_tab, model_tab, correlation_tab = st.tabs(
    ["Raw data", "Modelling table", "Correlations"],
    key="explore_tab",
    on_change="rerun",
)

# Raw data
if raw_tab.open:
    with raw_tab:
        st.markdown(
            "The dataset is four tables from the official Codeforces API, joined on `contest_id`, "
            "`(contest_id, user_id)` and `(contest_id, problem_index)`."
        )
        rounds = load_table("round_summary")
        ratings = load_raw("rating_changes")
        problems = load_raw("problems")
        st.dataframe(
            pd.DataFrame(
                {
                    "table": ["contests", "problems", "rating_changes", "submissions"],
                    "one row is": [
                        "a round",
                        "a problem of a round",
                        "a rated participant in a round",
                        "a submission made during a live round",
                    ],
                    "rows": [
                        len(rounds),
                        len(problems),
                        len(ratings),
                        meta["rows"]["raw_submissions"],
                    ],
                }
            ),
            hide_index=True,
            column_config=number_format(["rows"], "localized"),
            alt="The four raw tables and their row counts",
        )

        charts.bar(
            rounds,
            "round_no",
            "submissions",
            color_by="split",
            colors=SPLIT_COLORS,
            tooltip=["name", "start_date", "participants", "duration_min", "split"],
            title="Submissions per round, and how each round is used",
            x_name="round number (time order)",
            y_name="submissions",
            alt="Submissions in each of the 45 rounds, coloured by how the round is used: history only, training, validation or test.",
        )

        left, right = st.columns(2)
        with left:
            verdicts = load_table("verdict_by_testset").set_index("verdict")
            verdicts = verdicts.loc[
                verdicts.sum(axis=1).sort_values(ascending=False).index
            ]
            st.markdown("**Final verdict by the test set it was judged on**")
            st.dataframe(
                verdicts.style.background_gradient(cmap="Blues", axis=None),
                column_config=number_format(verdicts.columns, "localized"),
                alt="Number of submissions for each final verdict, by the test set the submission was judged on",
            )
            st.caption(
                "A rejection on TESTS means the submission passed the pretests, so it looked accepted during the "
                "round. These rows are treated as passed when the live situation is reconstructed."
            )
        with right:
            show_zero = st.toggle("Show unrated accounts (rating 0)", value=True)
            values = (
                ratings.old_rating
                if show_zero
                else ratings.old_rating[ratings.old_rating != 0]
            )
            charts.histogram(
                values,
                bins=90,
                title="Rating before the round",
                x_name="rating before the round",
                y_name="participants",
                alt="Distribution of the rating before the round. Most ratings lie between 800 and 1600, with a spike at 0.",
            )
            st.caption(
                "The spike at 0 is a hidden missing value: an account that has no rating yet."
            )

        left, right = st.columns(2)
        with left:
            charts.bar(
                load_table("rounds_per_user"),
                "rounds",
                "participants",
                value_axis={"type": "log"},
                title="Attendance is very uneven (log scale)",
                x_name="rated rounds attended (of 45)",
                y_name="participants",
                alt="Number of participants by how many of the 45 rounds they attended. Most attended only one or two.",
            )
        with right:
            charts.scatter(
                problems[
                    ["points", "rating", "contest_id", "problem_index", "name", "tags"]
                ],
                "points",
                "rating",
                tooltip=["contest_id", "problem_index", "name", "tags"],
                title="Problem score vs difficulty rating",
                x_name="score, published before the round",
                y_name="difficulty rating, assigned after the round",
                alt="Difficulty rating of each problem against its score. Problems with a higher score are rated as harder.",
            )
            st.caption(
                "The difficulty rating does not exist while a round is running, so the model uses the score instead."
            )

# Modelling table
if model_tab.open:
    with model_tab:
        st.markdown(
            "One row is a **rejected submission on a not-yet-solved problem**. "
            "The target is whether the contestant solved that problem later in the same round."
        )
        splits = st.pills(
            "Rounds to show",
            ["train", "validation", "test"],
            selection_mode="multi",
            default=["train"],
        )
        view = attempts.loc[attempts.split.isin(splits)] if splits else attempts
        feature = st.selectbox("Feature", meta["features"], format_func=label)

        left, right = st.columns(2)
        sample = view.sample(min(len(view), 60_000), random_state=0)
        with left:
            by_outcome = {
                name: sample.loc[sample[TARGET] == value, feature]
                for name, value in [("not solved", 0), ("solved later", 1)]
            }
            charts.histogram(
                by_outcome,
                colors=[OUTCOME_COLORS[name] for name in by_outcome],
                title=f"Distribution by outcome (sample of {len(sample):,} rows)",
                x_name=label(feature),
                alt=f"Distribution of the feature '{label(feature)}', drawn separately for attempts that were and were not solved later.",
            )
        with right:
            shares = share_by_group(view, feature)
            numeric = pd.api.types.is_numeric_dtype(view[feature])
            binned = bool(numeric and view[feature].nunique() > 12)
            charts.bar(
                shares,
                feature,
                "share",
                percent=True,
                average=view[TARGET].mean(),
                tooltip=["rows"],
                title="Share solved later by group (dashed line: overall average)",
                x_name=label(feature) + (" (group median)" if binned else ""),
                y_name="share solved later",
                alt=f"Share solved later for groups of the feature '{label(feature)}', with the overall average as a dashed line.",
            )

        st.markdown("**Summary statistics (training rounds)**")
        stats = (
            load_table("feature_stats")
            .assign(feature=lambda d: d.feature.map(FEATURE_LABELS))
            .set_index("feature")
        )
        formats = number_format(stats.columns, "%.2f")
        formats.update(number_format(["count"], "localized"))
        st.dataframe(
            stats,
            column_config=formats,
            alt="Summary statistics of every numeric feature on the training rounds",
        )

        st.markdown("**Sample rows**")
        st.dataframe(
            view.head(200)[
                ["round_no", "user_id", "problem_index", *meta["features"], TARGET]
            ],
            hide_index=True,
            alt="The first 200 rows of the modelling table",
        )

# Correlations
if correlation_tab.open:
    with correlation_tab:
        st.markdown(
            "Spearman rank correlation on the training rounds. Rank correlation is used because most features "
            "are skewed counts whose relation to the outcome is monotone but not linear."
        )
        correlation = load_table("correlation").set_index("feature")
        charts.heatmap(
            correlation.round(2),
            colors=charts.RED_BLUE,
            low=-1,
            high=1,
            turn_labels=True,
            height=750,
            title="Spearman correlation between the numeric features and the target",
            alt="Correlation between every pair of numeric features. A few groups of features are strongly correlated with each other.",
        )

        with_target = (
            correlation.loc[correlation.index != TARGET, [TARGET]]
            .rename(columns={TARGET: "correlation"})
            .sort_values("correlation", ascending=False)
            .reset_index()
        )
        with_target["feature"] = with_target.feature.map(label)
        charts.bar(
            with_target,
            "feature",
            "correlation",
            horizontal=True,
            title="Correlation of each feature with the target",
            y_name="Spearman correlation with 'solved later'",
            alt="Correlation of each feature with the target. The time left has the strongest positive correlation.",
        )
