"""Interactive Streamlit dashboard for the diabetes regression experiment."""
import pandas as pd
import streamlit as st

from error_analysis import run


st.set_page_config(page_title="Diabetes Regression Lab", page_icon="📈", layout="wide")
report = run()

st.title("Diabetes Progression Regression Lab")
st.caption("Educational model diagnostics — not medical advice")

metric = st.sidebar.selectbox("Error metric", ["MAE", "Mean signed error"])
metric_key = "mae" if metric == "MAE" else "mean_error"
metric_label = "Absolute error" if metric == "MAE" else "Signed error"

ridge = report["overall"]["ridge"]
baseline = report["overall"]["baseline"]
col1, col2, col3 = st.columns(3)
col1.metric("Ridge MAE", f"{ridge['mae']:.1f}")
col2.metric("Baseline MAE", f"{baseline['mae']:.1f}")
col3.metric("Ridge cross-validation", f"{report['folds']} folds")

st.subheader("Error by observed progression quartile")
frame = pd.DataFrame(report["bands"])
chart = pd.DataFrame(
    {
        "Ridge": [row["ridge"][metric_key] for row in report["bands"]],
        "Baseline": [row["baseline"][metric_key] for row in report["bands"]],
    },
    index=frame["band"],
)
st.bar_chart(chart)
st.dataframe(
    pd.DataFrame(
        {
            "Quartile": frame["band"],
            "Samples": frame["samples"],
            f"Ridge {metric_label}": chart["Ridge"].round(1),
            f"Baseline {metric_label}": chart["Baseline"].round(1),
        }
    ),
    hide_index=True,
)

st.info(
    "Each sample is predicted out of fold: its prediction comes from a model that did not train on it. "
    "Quartiles describe the observed target distribution and are not clinical categories."
)
with st.expander("Method and limitations"):
    st.markdown(
        "This dashboard uses scikit-learn's built-in diabetes dataset, standardized Ridge regression, "
        "and five-fold cross-validation. It is a small historical educational dataset and must not be "
        "used for medical decisions."
    )
