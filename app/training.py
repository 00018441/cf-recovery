"""Model training: the hyperparameter search done in the notebook, with every configuration tried."""

import streamlit as st

from app import charts
from app.common import load_table, number_format

st.title("Model training")
st.markdown(
    "The three algorithms are trained and tuned in the notebook (section 6); this page shows the results of that search. "
    "Hyperparameters were searched with **time-ordered cross-validation**: four folds, each validating on four "
    "consecutive rounds and training on all rounds before them. The score is ROC-AUC."
)
cv = load_table("cv_results")
cv_scores = [
    "cv_roc_auc",
    "cv_roc_auc_std",
    "train_roc_auc",
    "overfit_gap",
    "cv_log_loss",
]
best = cv.loc[cv.chosen].sort_values("cv_roc_auc", ascending=False)
st.markdown(
    "**Chosen configuration per algorithm** (best ROC-AUC; ties within 0.0005 are broken by the lower log loss)"
)
st.dataframe(
    best[["model", "params", *cv_scores]],
    hide_index=True,
    column_config=number_format(cv_scores, "%.4f"),
    alt="The chosen configuration of each algorithm with its cross-validated scores",
)
charts.scatter(
    cv[["model", "cv_roc_auc", "params", "overfit_gap"]],
    "model",
    "cv_roc_auc",
    jitter=True,
    tooltip=["params", "overfit_gap"],
    title="Every configuration tried (one dot each)",
    y_name="cross-validated ROC-AUC",
    alt="Cross-validated ROC-AUC of every configuration tried, by algorithm. The best configurations of the three algorithms are close.",
)
chosen = st.selectbox("All configurations of", best.model.tolist())
st.dataframe(
    cv.loc[cv.model == chosen]
    .drop(columns="model")
    .sort_values("cv_roc_auc", ascending=False),
    hide_index=True,
    column_config=number_format([*cv_scores, "mean_fit_time"], "%.4f"),
    alt=f"Every configuration tried for {chosen}, best first",
)
