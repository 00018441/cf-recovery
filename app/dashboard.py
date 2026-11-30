"""Dashboard: headline numbers and the main patterns, with filters that apply to every chart in the first half."""

import pandas as pd
import streamlit as st

from app import charts
from app.common import (
    SPLIT_COLORS,
    TARGET,
    label,
    load_attempts,
    load_metadata,
    load_table,
)

meta = load_metadata()
attempts = load_attempts()
rounds = load_table("round_summary")
test_metrics = load_table("metrics_test").set_index("model")
final = meta["final_model"]

st.title("Will they recover?")
st.markdown(
    "During a live Codeforces round a contestant's submission is **rejected**. "
    "This project predicts, from what is known at that moment, whether they will get the same problem "
    "**accepted before the round ends**. Each row of the data is one rejected submission."
)

# Filters
# bind="query-params" keeps each filter in the page address, so a view can be shared
with st.sidebar:
    st.header("Dashboard filters")
    first, last = int(attempts.round_no.min()), int(attempts.round_no.max())
    round_range = st.slider(
        "Rounds (time order)",
        first,
        last,
        (first, last),
        key="rounds",
        bind="query-params",
    )
    rating_range = st.slider(
        "Rating before the round",
        0,
        2200,
        (0, 2200),
        step=50,
        key="rating",
        bind="query-params",
    )
    verdicts = st.multiselect(
        "Rejection verdict",
        sorted(attempts.verdict.unique()),
        placeholder="All verdicts",
        key="verdict",
        bind="query-params",
    )
    languages = st.pills(
        "Language",
        sorted(attempts.language_family.unique()),
        selection_mode="multi",
        key="language",
        bind="query-params",
        help="No selection means all languages.",
    )

view = attempts.loc[attempts.round_no.between(*round_range)]
view = view.loc[view.rating.clip(0, 2200).between(*rating_range)]
if verdicts:
    view = view.loc[view.verdict.isin(verdicts)]
if languages:
    view = view.loc[view.language_family.isin(languages)]
if view.empty:
    st.warning("No rejected submissions match these filters.", title="Nothing to show")
    st.stop()

# Headline numbers
overall_share = attempts[TARGET].mean()
difference = (view[TARGET].mean() - overall_share) * 100
per_round = (
    view.groupby(["round_no", "split"], observed=True)[TARGET]
    .agg(share="mean", rows="size")
    .reset_index()
)
with st.grid(5, min_column_width=160):
    st.metric(
        "Rounds",
        f"{view.round_no.nunique()} of {len(rounds)}",
        border=True,
        height="stretch",
        help="Rounds 1 to 3 have no modelling rows: nobody has three earlier rounds yet. They only feed the history features.",
    )
    st.metric(
        "Raw submissions",
        f"{meta['rows']['raw_submissions']:,}",
        border=True,
        height="stretch",
        help="All submissions made during the 45 live rounds, before cleaning.",
    )
    st.metric(
        "Rejected attempts",
        f"{len(view):,}",
        border=True,
        height="stretch",
        help="Rejected submissions on a not-yet-solved problem, by contestants with 3 or more earlier rounds.",
    )
    st.metric(
        "Contestants", f"{view.user_id.nunique():,}", border=True, height="stretch"
    )
    st.metric(
        "Solved later",
        f"{view[TARGET].mean():.1%}",
        f"{difference:+.1f} pts vs all" if len(view) < len(attempts) else None,
        border=True,
        height="stretch",
        chart_data=list(per_round.share),
        chart_type="line",
        help="Share of these rejected attempts that were followed by an accepted solution. The small line is the share in each round.",
    )

# Main patterns
left, right = st.columns(2, border=True)
with left:
    ten_minute_bin = (view.minutes_left // 10 * 10).astype(int)
    by_time = (
        view.groupby(ten_minute_bin)[TARGET]
        .agg(share="mean", rows="size")
        .rename_axis("bin")
        .reset_index()
    )
    charts.line(
        by_time,
        "bin",
        "share",
        percent=True,
        markers=True,
        title="Time left decides most of it",
        x_name="minutes left in the round (10-minute bins)",
        y_name="share solved later",
        alt="Share of rejected attempts solved later, by minutes left in the round. The share rises with the time left.",
    )
with right:
    by_attempt = (
        view.groupby(view.attempt_no.clip(upper=8).astype(int))[TARGET]
        .agg(share="mean", rows="size")
        .rename_axis("attempt")
        .reset_index()
    )
    by_attempt["attempt"] = by_attempt.attempt.astype(str).replace("8", "8+")
    charts.bar(
        by_attempt,
        "attempt",
        "share",
        percent=True,
        tooltip=["rows"],
        title="Every further rejection lowers the chance",
        x_name="attempt number on the problem",
        y_name="share solved later",
        alt="Share solved later by attempt number. The share falls with every further rejected attempt.",
    )

left, right = st.columns(2, border=True)
with left:
    charts.bar(
        per_round,
        "round_no",
        "share",
        percent=True,
        color_by="split",
        colors=SPLIT_COLORS,
        tooltip=["rows", "split"],
        title="The share solved later changes from round to round",
        x_name="round number",
        y_name="share solved later",
        alt="Share solved later in each round, coloured by training, validation and test rounds. It differs a lot between rounds.",
    )
with right:
    time_band = pd.cut(
        view.minutes_left,
        [0, 10, 30, 60, 90, 180],
        include_lowest=True,
        labels=["0-10", "10-30", "30-60", "60-90", "90+"],
    )
    rating_band = pd.cut(
        view.rating,
        [-100, 1000, 1200, 1400, 1600, 2400],
        labels=["under 1000", "1000-1200", "1200-1400", "1400-1600", "1600+"],
    )
    grid = view.pivot_table(
        index=rating_band,
        columns=time_band,
        values=TARGET,
        aggfunc="mean",
        observed=False,
    )
    grid = grid.iloc[::-1]  # highest rating band at the top
    charts.heatmap(
        grid,
        labels=grid.map(lambda share: "" if pd.isna(share) else f"{share:.0%}"),
        colors=charts.VIRIDIS,
        low=0,
        high=1,
        show_scale=False,
        title="Rating matters only while time is left",
        x_name="minutes left",
        y_name="rating",
        alt="Share solved later by rating band and minutes left. Rating makes a difference only when much time is left.",
    )

# Model summary: the test rounds, not affected by the filters
st.divider()
st.subheader("The model")
threshold = meta["threshold"]
final_test = meta["test_metrics_final"]
solved_share = attempts.loc[attempts.split == "test", TARGET].mean()
columns = st.columns([1.5, 1, 1, 1, 1])
columns[0].metric("Final model", final, border=True, height="stretch")
columns[1].metric(
    "Test ROC-AUC",
    f"{test_metrics.loc[final, 'ROC-AUC']:.3f}",
    border=True,
    height="stretch",
    help="How well the model ranks a solved case above an unsolved one; 0.5 is a random guess and 1 is perfect.",
)
columns[2].metric(
    "Balanced accuracy",
    f"{final_test['Balanced acc.']:.1%}",
    border=True,
    height="stretch",
    help=f"At the decision threshold {threshold:.2f}, which was chosen on the validation rounds.",
)
columns[3].metric(
    "Accuracy",
    f"{final_test['Accuracy']:.1%}",
    f"{(final_test['Accuracy'] - solved_share) * 100:+.1f} pts vs always 'solved later'",
    border=True,
    height="stretch",
    help="Compared with always predicting 'solved later', the majority class.",
)
columns[4].metric(
    "Brier score",
    f"{final_test['Brier']:.3f}",
    border=True,
    height="stretch",
    help="Mean squared error of the probabilities; lower is better.",
)
st.caption(
    f"Scores are measured once on the held-out test rounds {meta['rounds']['test'][0]} to {meta['rounds']['test'][1]}, "
    f"after training on rounds {meta['rounds']['train'][0]} to {meta['rounds']['validation'][1]}."
)

left, right = st.columns(2, border=True)
with left:
    scores = test_metrics.sort_values("ROC-AUC", ascending=False).reset_index()
    scores["kind"] = [
        "final model" if name == final else "other model" for name in scores.model
    ]
    charts.bar(
        scores,
        "model",
        "ROC-AUC",
        horizontal=True,
        color_by="kind",
        colors={"final model": "#e45756", "other model": "#4c78a8"},
        labels="%.3f",
        value_axis={"min": 0.5},
        height=330,  # the same height as the chart next to it
        title="Test ROC-AUC by model",
        y_name="ROC-AUC (axis starts at 0.5, the score of a random guess)",
        alt="Test ROC-AUC of the three models. Gradient boosting and the neural network score about the same, logistic regression is close behind.",
    )
with right:
    importance = load_table("importance").head(10)
    importance["feature"] = importance.feature.map(label)
    charts.bar(
        importance,
        "feature",
        "drop in ROC-AUC",
        horizontal=True,
        error="std",
        tooltip=["std"],
        title=f"What the model relies on ({final})",
        y_name="drop in test ROC-AUC when shuffled",
        alt="The ten most important features of the final model. The time left in the round is far ahead of the others.",
    )
