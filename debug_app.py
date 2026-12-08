import streamlit as st, traceback
from pathlib import Path

st.write("1. Streamlit OK")
try:
    import pandas, plotly, joblib
    st.write("2. Libraries OK")
    here = Path(__file__).parent
    st.write("Folder:", str(here))
    st.write("Files here:", [p.name for p in here.iterdir()])
    model = joblib.load(here / "churn_model.joblib")
    st.write("3. Model loaded OK")
except Exception:
    st.code(traceback.format_exc())