"""Evaluation: every model on the held-out test rounds, with an adjustable decision threshold."""

import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from app import charts
from app.common import (
    TARGET,
    evaluate,
    label,
    load_attempts,
    load_metadata,
    load_table,
    number_format,
    thin,
)

meta = load_metadata()
final = meta["final_model"]
test = load_attempts().query("split == 'test'")
y = test[TARGET]
# Stored predictions: one "p_<model>" column each
models = [c[2:] for c in test.columns if c.startswith("p_")]

st.title("Evaluation on the test rounds")
st.markdown(
    f"All models were refitted on rounds {meta['rounds']['train'][0]} to {meta['rounds']['validation'][1]} and scored once on "
    f"rounds {meta['rounds']['test'][0]} to {meta['rounds']['test'][1]}: **{len(test):,} rejected submissions** the models never saw, "
    f"of which {y.mean():.1%} were solved later."
)

with st.sidebar:
    st.header("Evaluation settings")
    selected = st.multiselect("Models", models, default=models)
    threshold = st.slider(
        "Decision threshold",
        0.05,
        0.95,
        float(round(meta["threshold"], 2)),
        step=0.01,
        help="Predict 'solved later' when the probability is at least this value.",
    )
    st.caption(
        f"The notebook chose {meta['threshold']:.2f} on the validation rounds (highest balanced accuracy)."
    )
if not selected:
    st.warning("Select at least one model in the sidebar.", title="No model selected")
    st.stop()

# Metric table
metrics = pd.DataFrame(
    {name: evaluate(y, test[f"p_{name}"], threshold) for name in selected}
).T
lower_is_better = ["Brier", "Log loss"]
st.dataframe(
    metrics.style.highlight_max(
        subset=[c for c in metrics.columns if c not in lower_is_better], color="#d4edda"
    ).highlight_min(subset=lower_is_better, color="#d4edda"),
    column_config=number_format(metrics.columns, "%.4f"),
    alt="Every evaluation metric of each selected model on the test rounds, with the best value per metric highlighted",
)
st.caption(
    "ROC-AUC, PR-AUC, Brier and log loss judge the probabilities and do not depend on the threshold. "
    "The other columns judge the yes/no decision at the chosen threshold. Best value per column is highlighted."
)

curves_tab, confusion_tab, importance_tab = st.tabs(
    ["Curves", "Confusion matrix", "Feature importance"],
    key="evaluation_tab",
    on_change="rerun",
)

# Curves
if curves_tab.open:
    with curves_tab:
        roc, pr, calibration = [], [], []
        for name in selected:
            p = test[f"p_{name}"]
            fpr, tpr, _ = roc_curve(y, p)
            fpr, tpr = thin(fpr, tpr)
            roc.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "false positive rate": fpr,
                        "true positive rate": tpr,
                    }
                )
            )
            precision, recall, _ = precision_recall_curve(y, p)
            precision, recall = thin(precision, recall)
            pr.append(
                pd.DataFrame({"model": name, "recall": recall, "precision": precision})
            )
            observed, predicted = calibration_curve(
                y, p, n_bins=10, strategy="quantile"
            )
            calibration.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "mean predicted probability": predicted,
                        "observed share": observed,
                    }
                )
            )
        left, right = st.columns(2)
        with left:
            charts.line(
                pd.concat(roc),
                "false positive rate",
                "true positive rate",
                group="model",
                bold=final,
                diagonal=True,
                title="ROC curve",
                x_name="false positive rate",
                y_name="true positive rate",
                alt="ROC curve of each selected model on the test rounds. The curves lie almost on top of each other.",
            )
        with right:
            charts.line(
                pd.concat(pr),
                "recall",
                "precision",
                group="model",
                bold=final,
                title="Precision-recall curve",
                x_name="recall",
                y_name="precision",
                alt="Precision-recall curve of each selected model on the test rounds.",
            )
        charts.line(
            pd.concat(calibration),
            "mean predicted probability",
            "observed share",
            group="model",
            bold=final,
            diagonal=True,
            markers=True,
            title="Calibration",
            x_name="mean predicted probability",
            y_name="observed share solved later",
            alt="Calibration of each selected model: observed share solved later against the predicted probability, close to the diagonal.",
        )
        st.caption(
            "A well-calibrated model lies on the dotted diagonal: of the cases given 70%, about 70% are solved."
        )

# Confusion matrix
if confusion_tab.open:
    with confusion_tab:
        chosen = st.selectbox(
            "Model", selected, index=selected.index(final) if final in selected else 0
        )
        matrix = confusion_matrix(y, test[f"p_{chosen}"] >= threshold, labels=[0, 1])
        actual, predicted = ["actual: not solved", "actual: solved later"], [
            "predicted: not solved",
            "predicted: solved later",
        ]
        counts = pd.DataFrame(matrix, index=actual, columns=predicted)
        # Shares of the actual class: each row sums to 1
        share = counts.div(counts.sum(axis=1), axis=0)
        text = pd.DataFrame(
            [
                [f"{count:,}\n{part:.1%}" for count, part in zip(count_row, share_row)]
                for count_row, share_row in zip(matrix, share.to_numpy())
            ],
            index=actual,
            columns=predicted,
        )
        left, right = st.columns([2, 1])
        with left:
            charts.heatmap(
                share,
                labels=text,
                label_size=17,
                colors=charts.BLUES,
                low=0,
                high=1,
                show_scale=False,
                title=f"{chosen} at threshold {threshold:.2f} (percentages are shares of each actual class)",
                alt=f"Confusion matrix of {chosen} at threshold {threshold:.2f}, with counts and shares of each actual class.",
            )
        tn, fp, fn, tp = matrix.ravel()
        right.metric(
            "Told 'you will solve it', did not",
            f"{fp:,}",
            f"{fp / (fp + tn):.1%} of the not-solved cases",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        right.metric(
            "Told 'you will not', but solved it",
            f"{fn:,}",
            f"{fn / (fn + tp):.1%} of the solved cases",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        right.caption("Raising the threshold trades the first error for the second.")

# Importance
if importance_tab.open:
    with importance_tab:
        importance = load_table("importance")
        importance["feature"] = importance.feature.map(label)
        charts.bar(
            importance,
            "feature",
            "drop in ROC-AUC",
            horizontal=True,
            error="std",
            tooltip=["std"],
            title=f"Permutation importance of the final model ({final})",
            y_name="drop in test ROC-AUC when the feature is shuffled",
            alt="Permutation importance of all 28 features of the final model. The time left is far ahead; most features add little.",
        )
        st.caption(
            "Correlated features share their importance, so one feature's bar can understate its whole group."
        )
