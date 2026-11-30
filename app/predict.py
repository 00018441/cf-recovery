"""Prediction: start from a real rejected submission of the test rounds, change the situation, see the probability."""

import numpy as np
import pandas as pd
import streamlit as st

from app import charts
from app.common import (
    TARGET,
    label,
    load_attempts,
    load_metadata,
    load_model,
    load_table,
)

meta = load_metadata()
model = load_model()
FEATURES, NUMERIC, THRESHOLD = meta["features"], meta["numeric"], meta["threshold"]
test = load_attempts().query("split == 'test'")
medians = load_table("feature_stats").set_index("feature")["50%"]

st.title("Prediction")
st.markdown(
    f"The final model ({meta['final_model']}) estimates the probability that a contestant solves the problem "
    "before the round ends, given the situation at the moment of a rejection. "
    "Start from a real situation from the held-out test rounds and change it."
)

st.session_state.setdefault("example_id", int(test.submission_id.iloc[1000]))
if st.button("Load another real situation", icon=":material/casino:"):
    st.session_state.example_id = int(test.submission_id.sample(1).iloc[0])
example_id = st.session_state.example_id
base = test[test.submission_id == example_id].iloc[0]
duration = round(base.minutes_left / base.frac_left) if base.frac_left > 0 else 120
st.caption(
    f"Round {base.round_no}, problem {base.problem_index}, {duration}-minute round. "
    f"What actually happened: **{'solved later' if base[TARGET] == 1 else 'not solved'}**."
)


def number(value, fallback):
    return float(fallback if pd.isna(value) else value)


# Inputs
left, middle, right = st.columns(3)
with left:
    st.subheader("Time and contestant")
    minutes_left = st.slider(
        label("minutes_left"),
        0.0,
        float(duration),
        float(base.minutes_left),
        step=1.0,
        key=f"t{example_id}",
    )
    rating = st.slider(
        label("rating"),
        0,
        2300,
        int(np.clip(base.rating, 0, 2300)),
        step=10,
        key=f"r{example_id}",
    )
    solved_so_far = st.slider(
        label("solved_so_far"), 0, 8, int(base.solved_so_far), key=f"s{example_id}"
    )
    rejections_so_far = st.slider(
        label("rejections_so_far"),
        0,
        30,
        int(min(base.rejections_so_far, 30)),
        key=f"j{example_id}",
    )
with middle:
    st.subheader("This attempt")
    attempt_no = st.slider(
        label("attempt_no"), 1, 15, int(min(base.attempt_no, 15)), key=f"a{example_id}"
    )
    verdicts = sorted(test.verdict.unique())
    verdict = st.selectbox(
        label("verdict"),
        verdicts,
        index=verdicts.index(base.verdict),
        key=f"v{example_id}",
    )
    tests_passed = st.slider(
        label("tests_passed"),
        0,
        30,
        int(min(base.tests_passed, 30)),
        key=f"p{example_id}",
    )
    hist_recovery_rate = st.slider(
        label("hist_recovery_rate"),
        0.0,
        1.0,
        number(base.hist_recovery_rate, medians["hist_recovery_rate"]),
        step=0.05,
        key=f"h{example_id}",
    )
with right:
    st.subheader("Problem and crowd")
    problem_position = st.slider(
        label("problem_position"),
        0.0,
        1.0,
        float(base.problem_position),
        step=0.05,
        key=f"o{example_id}",
    )
    crowd_pass_rate = st.slider(
        label("crowd_pass_rate"),
        0.0,
        1.0,
        number(base.crowd_pass_rate, medians["crowd_pass_rate"]),
        step=0.01,
        key=f"c{example_id}",
    )
    crowd_recovery_rate = st.slider(
        label("crowd_recovery_rate"),
        0.0,
        1.0,
        number(base.crowd_recovery_rate, medians["crowd_recovery_rate"]),
        step=0.01,
        key=f"e{example_id}",
    )

inputs = base[FEATURES].to_dict()
inputs.update(
    minutes_left=minutes_left,
    frac_left=minutes_left / duration,
    rating=rating,
    solved_so_far=solved_so_far,
    rejections_so_far=rejections_so_far,
    attempt_no=attempt_no,
    verdict=verdict,
    tests_passed=tests_passed,
    hist_recovery_rate=hist_recovery_rate,
    problem_position=problem_position,
    crowd_pass_rate=crowd_pass_rate,
    crowd_recovery_rate=crowd_recovery_rate,
)


def with_attempt_rules(row):
    """Return a copy of the row whose fields that depend on the attempt number agree with it."""
    row = dict(row)
    if row["attempt_no"] == 1:
        row.update(
            minutes_since_prev_attempt=np.nan,
            tests_passed_change=np.nan,
            minutes_since_first_attempt=0.0,
            same_verdict_as_prev=0,
        )
    else:
        # Medians fill these values if the example was a first attempt
        for feature in ("minutes_since_prev_attempt", "tests_passed_change"):
            row[feature] = number(row[feature], medians[feature])
        if base.attempt_no == 1:
            row["minutes_since_first_attempt"] = float(
                medians.loc["minutes_since_prev_attempt"]
            ) * (row["attempt_no"] - 1)
    return row


situation = with_attempt_rules(inputs)


def to_frame(rows):
    """Rows (dicts) to the DataFrame layout the pipeline was trained on."""
    frame = pd.DataFrame(rows)[FEATURES]
    frame[NUMERIC] = frame[NUMERIC].astype(float)
    return frame


probability = float(model.predict_proba(to_frame([situation]))[0, 1])

# Result
st.divider()
result, curve = st.columns([1, 2])
with result:
    st.metric(
        "Probability of solving it before the round ends",
        f"{probability:.0%}",
        border=True,
    )
    if probability >= THRESHOLD:
        st.success(
            f"The probability is above the decision threshold of {THRESHOLD:.0%}.",
            title="The model expects a recovery",
        )
    else:
        st.warning(
            f"The probability is below the decision threshold of {THRESHOLD:.0%}.",
            title="The model does not expect a recovery",
        )
    st.caption(
        "The threshold was chosen on the validation rounds to balance the two kinds of error. "
        "The sliders change one input at a time; the inputs not shown keep the values of the real situation, "
        "so some combinations may be ones that never occur in a real round."
    )
    with st.expander("All 28 model inputs"):
        st.dataframe(
            pd.DataFrame(
                {
                    "input": [label(f) for f in FEATURES],
                    "value": [str(situation[f]) for f in FEATURES],
                }
            ),
            hide_index=True,
            alt="The value of each of the 28 model inputs for the situation shown",
        )
with curve:
    vary = st.segmented_control(
        "Show how the probability changes with",
        ["minutes_left", "rating", "attempt_no", "problem_position"],
        format_func=label,
        default="minutes_left",
        required=True,
    )
    grid = {
        "minutes_left": np.linspace(0, duration, 61),
        "rating": np.arange(400, 2301, 50),
        "attempt_no": np.arange(1, 16),
        "problem_position": np.linspace(0, 1, 21),
    }[vary]
    rows = []
    for value in grid:
        row = dict(inputs, **{vary: value})
        if vary == "minutes_left":
            row["frac_left"] = value / duration
        rows.append(with_attempt_rules(row))
    sweep = pd.DataFrame(
        {vary: grid, "probability": model.predict_proba(to_frame(rows))[:, 1]}
    )
    charts.line(
        sweep,
        vary,
        "probability",
        percent=True,
        threshold=(THRESHOLD, "decision threshold"),
        point=(situation[vary], probability),
        title="Model response when only this input changes",
        x_name=label(vary),
        y_name="predicted probability",
        alt=f"Predicted probability of solving the problem as '{label(vary)}' changes and all other inputs stay the same.",
    )
