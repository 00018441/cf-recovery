"""Entry point. Run with `streamlit run streamlit_app.py`"""

import streamlit as st

pages = [
    st.Page(
        "app/dashboard.py",
        title="Dashboard",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        "app/explore.py",
        title="Data exploration",
        icon=":material/query_stats:",
    ),
    st.Page(
        "app/preprocessing.py",
        title="Preprocessing",
        icon=":material/cleaning_services:",
    ),
    st.Page(
        "app/training.py",
        title="Model training",
        icon=":material/model_training:",
    ),
    st.Page(
        "app/predict.py",
        title="Prediction",
        icon=":material/online_prediction:",
    ),
    st.Page(
        "app/evaluation.py",
        title="Evaluation",
        icon=":material/monitoring:",
    ),
]

page = st.navigation(pages, position="top")
st.set_page_config(
    page_title=f"{page.title} | Will they recover?",
    page_icon=":material/target:",
    layout="wide",
)
page.run()
