"""
app.py - Customer Churn Prediction & Attrition Analysis  (professional multi-tab dashboard)

Run from the folder that contains this file, churn_model.joblib and the Telco CSV:
    python -m streamlit run app.py

Tabs
 1. Overview            - executive KPIs, auto-generated findings, revenue impact
 2. Dataset Explorer    - data dictionary, filters, search, statistics, correlations, download
 3. Attrition Analysis  - churn drivers by category, tenure, charges, add-on services
 4. Segments & Survival - K-Means segments and Kaplan-Meier survival curves
 5. Predict & Explain   - single customer prediction + "why this score" explanation + customer lookup
 6. Batch Prediction    - score a CSV of customers
 7. What-if Simulator   - test retention actions on a customer
 8. Retention Planner   - budget / ROI optimiser for retention campaigns
 9. Model Performance   - metrics, ROC, PR, threshold sweep, gain chart, model comparison
10. About Project       - problem, methodology, tech stack, limitations, future work

Any error is shown ON THE PAGE (red box) instead of a blank screen.
"""
import traceback
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ------------------------------------------------------------------ theme file
THEME_TOML = """[theme]
base = "light"
primaryColor = "#0f766e"
backgroundColor = "#f0f7f6"
secondaryBackgroundColor = "#d9efec"
textColor = "#1f2937"
font = "sans serif"

[browser]
gatherUsageStats = false
"""
THEME_JUST_CREATED = False
try:
    _cfg = Path.cwd() / ".streamlit" / "config.toml"
    if (not _cfg.exists()) or ("#0f766e" not in _cfg.read_text()):
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(THEME_TOML)
        THEME_JUST_CREATED = True
except Exception:
    pass

st.set_page_config(page_title="Customer Churn Prediction and Attrition Analysis", page_icon="📉", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 4.2rem !important; padding-bottom: 2rem; max-width: 1320px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: linear-gradient(120deg, #042f2e 0%, #0f4c4a 55%, #0f766e 100%);
       padding: 28px 34px 24px 34px; border-radius: 16px; margin-bottom: 22px;
       box-shadow: 0 6px 18px rgba(11,37,69,.25);}
.hero h1 {color: #ffffff !important; font-size: 1.85rem; margin: 0 0 6px 0; padding: 0; font-weight: 700;}
.hero p {color: #ccfbf1 !important; margin: 0; font-size: 0.98rem;}
.badge {display:inline-block; background: rgba(255,255,255,.14); color:#fff; border:1px solid rgba(255,255,255,.3);
        border-radius: 999px; padding: 3px 12px; font-size: .75rem; margin: 10px 6px 0 0;}
.card {background: #ffffff; border: 1px solid #d5e5e3; border-radius: 12px; padding: 14px 18px;
       box-shadow: 0 1px 3px rgba(16,24,40,.07); height: 100%; transition: all .18s ease;}
.card:hover {transform: translateY(-3px); box-shadow: 0 8px 18px rgba(16,24,40,.12);}
.card .k {font-size: .74rem; color: #667085; text-transform: uppercase; letter-spacing: .05em; font-weight: 600;}
.card .v {font-size: 1.65rem; font-weight: 700; color: #042f2e; line-height: 1.25;}
.card .s {font-size: .8rem; color: #667085;}
.panel {background: #ffffff; border: 1px solid #d5e5e3; border-radius: 12px; padding: 16px 20px; color: #1f2937;}
.panel li {margin-bottom: 4px;}
.finding {background:#ffffff; border-left: 5px solid #0f766e; border-radius: 8px; padding: 10px 16px;
          margin-bottom: 8px; box-shadow: 0 1px 3px rgba(16,24,40,.06); color:#1f2937; font-size:.95rem;}
.pill {display: inline-block; color: #fff; padding: 5px 16px; border-radius: 999px; font-weight: 700; letter-spacing: .04em;}
.stTabs [data-baseweb="tab-list"] {gap: 4px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {font-weight: 600; padding-left: 14px; padding-right: 14px;
        background:#d9efec; border-radius: 8px 8px 0 0;}
.stTabs [aria-selected="true"] {background:#ffffff;}
.footer {text-align: center; color: #98a2b3; font-size: .8rem; margin-top: 30px;}
</style>
<div class="hero">
  <h1>📉 Customer Churn Prediction and Attrition Analysis using ML</h1>
  <p>Predict which customers are likely to leave, analyse why they leave, and plan data-driven retention actions.</p>
  <span class="badge">Telco Customer Churn dataset</span><span class="badge">scikit-learn · XGBoost</span>
  <span class="badge">SMOTE for class imbalance</span><span class="badge">K-Means · Survival analysis</span>
</div>
""",
    unsafe_allow_html=True,
)

if THEME_JUST_CREATED:
    st.info("Professional theme installed. Stop the app (Ctrl + C in the terminal) and start it again "
            "once to apply the new colours.")

try:
    import joblib
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from sklearn.cluster import KMeans
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                                 precision_score, recall_score, roc_auc_score, roc_curve)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
except Exception:
    st.error("A library is missing. Run this in the terminal, then restart:  "
             "python -m pip install pandas numpy plotly joblib scikit-learn imbalanced-learn xgboost")
    st.code(traceback.format_exc())
    st.stop()

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#0f766e", "#f59e0b", "#7c3aed", "#e11d48", "#0ea5e9", "#84cc16"]

FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges"]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RISK_COLORS = {"HIGH": "#d62728", "MEDIUM": "#f08c00", "LOW": "#2b9348"}
HIGH_T, MED_T = 0.60, 0.35  # overwritten by the sidebar sliders

DATA_DICTIONARY = {
    "customerID": "Unique customer identifier",
    "gender": "Customer gender",
    "SeniorCitizen": "1 if the customer is a senior citizen, else 0",
    "Partner": "Whether the customer has a partner",
    "Dependents": "Whether the customer has dependents",
    "tenure": "Months the customer has stayed with the company",
    "PhoneService": "Whether the customer has phone service",
    "MultipleLines": "Whether the customer has multiple phone lines",
    "InternetService": "Internet provider type (DSL / Fiber optic / No)",
    "OnlineSecurity": "Online security add-on",
    "OnlineBackup": "Online backup add-on",
    "DeviceProtection": "Device protection add-on",
    "TechSupport": "Tech support add-on",
    "StreamingTV": "Streams TV through the company",
    "StreamingMovies": "Streams movies through the company",
    "Contract": "Contract type (Month-to-month / One year / Two year)",
    "PaperlessBilling": "Whether billing is paperless",
    "PaymentMethod": "How the customer pays",
    "MonthlyCharges": "Amount charged per month (USD)",
    "TotalCharges": "Total amount charged so far (USD)",
    "Churn": "TARGET - whether the customer left the company",
}

DEFAULT_BASE = {"gender": "Male", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No", "tenure": 29,
                "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
                "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35,
                "TotalCharges": 1397.0}


# ------------------------------------------------------------------ helpers
def find_file(name):
    for folder in [ROOT, ROOT / "data", ROOT / "models", ROOT.parent, Path.cwd()]:
        p = folder / name
        if p.exists():
            return p
    return None


def show_chart(fig, height=None):
    """Works on both old and new Streamlit versions."""
    fig.update_layout(margin=dict(t=50, b=20, l=10, r=10), **({"height": height} if height else {}))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (label, value, sub) in zip(cols, items):
        c.markdown(f'<div class="card"><div class="k">{label}</div><div class="v">{value}</div>'
                   f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def risk_level(p):
    return "HIGH" if p >= HIGH_T else "MEDIUM" if p >= MED_T else "LOW"


def make_gauge(prob):
    color = RISK_COLORS[risk_level(prob)]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%"},
        title={"text": "Churn probability"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, MED_T * 100], "color": "#e8f5e9"},
                         {"range": [MED_T * 100, HIGH_T * 100], "color": "#fff3e0"},
                         {"range": [HIGH_T * 100, 100], "color": "#ffebee"}]}))
    return fig


def normalize_senior(s):
    m = {"1": "1", "1.0": "1", "yes": "1", "true": "1", "0": "0", "0.0": "0", "no": "0", "false": "0"}
    return s.astype(str).str.strip().str.lower().map(m).fillna("0")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def raw_missing_totalcharges(path):
    raw = pd.read_csv(path, usecols=["TotalCharges"])
    return int(pd.to_numeric(raw["TotalCharges"], errors="coerce").isna().sum())


@st.cache_data(show_spinner=False)
def get_split(path):
    """Same 80/20 stratified split (random_state=42) as the notebook."""
    df = load_data(path)
    return train_test_split(df[FEATURES], df["ChurnFlag"], test_size=0.2, stratify=df["ChurnFlag"],
                            random_state=42)


@st.cache_data(show_spinner=False)
def score_test(_model, path):
    _, X_test, _, y_test = get_split(path)
    return y_test.to_numpy(), _model.predict_proba(X_test)[:, 1]


@st.cache_data(show_spinner="Scoring all customers...")
def score_all(_model, path):
    df = load_data(path)
    return _model.predict_proba(df[FEATURES])[:, 1]


@st.cache_data(show_spinner=False)
def get_baseline(path):
    df = load_data(path)
    base = {}
    for c in FEATURES:
        base[c] = float(df[c].median()) if c in NUM_COLS else df[c].mode().iloc[0]
    base["tenure"] = int(base["tenure"])
    return base


@st.cache_data(show_spinner=False)
def run_kmeans(path, k):
    df = load_data(path)
    Z = StandardScaler().fit_transform(df[NUM_COLS])
    return KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Z)


@st.cache_resource(show_spinner="Training 3 models (about a minute)...")
def compare_models(path):
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    X_train, X_test, y_train, y_test = get_split(path)
    cat_cols = [c for c in FEATURES if c not in NUM_COLS]
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    }
    rows = []
    for name, clf in models.items():
        pre = ColumnTransformer([("num", StandardScaler(), NUM_COLS),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
        pipe = Pipeline([("pre", pre), ("smote", SMOTE(random_state=42)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"Model": name, "ROC-AUC": round(roc_auc_score(y_test, prob), 3),
                     "Accuracy": round(accuracy_score(y_test, pred), 3),
                     "Precision (churn)": round(precision_score(y_test, pred), 3),
                     "Recall (churn)": round(recall_score(y_test, pred), 3),
                     "F1 (churn)": round(f1_score(y_test, pred), 3)})
    return pd.DataFrame(rows)


def km_curve(tenure, event, tmax=72):
    ten, ev = tenure.to_numpy(), event.to_numpy()
    t = np.arange(0, tmax + 1)
    s, out = 1.0, []
    for ti in t:
        n = (ten >= ti).sum()
        d = ((ten == ti) & (ev == 1)).sum()
        if n > 0:
            s *= 1 - d / n
        out.append(s)
    return t, np.array(out)


def explain_prediction(model, row, base_row):
    """Replace each feature by a typical value and see how much the churn probability changes.
    Positive = this customer's value pushes the risk UP compared with a typical customer."""
    p_full = float(model.predict_proba(pd.DataFrame([row]))[0][1])
    variants = []
    for f in FEATURES:
        r = dict(row)
        r[f] = base_row[f]
        variants.append(r)
    p_var = model.predict_proba(pd.DataFrame(variants))[:, 1]
    delta = p_full - p_var
    out = pd.DataFrame({"Feature": [f"{f} = {row[f]}" for f in FEATURES], "Impact": delta * 100})
    out["abs"] = out["Impact"].abs()
    return p_full, out.sort_values("abs", ascending=False).head(10).drop(columns="abs").iloc[::-1]


def auto_findings(df):
    labels = {"0": "non-senior", "1": "senior"}
    out = []
    for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
              "PaperlessBilling", "SeniorCitizen", "Dependents"]:
        r = df.groupby(c)["ChurnFlag"].mean()
        hi, lo = r.idxmax(), r.idxmin()
        hi_l = labels.get(str(hi), hi) if c == "SeniorCitizen" else hi
        lo_l = labels.get(str(lo), lo) if c == "SeniorCitizen" else lo
        out.append((r.max() - r.min(),
                    f"<b>{c}</b>: <b>{hi_l}</b> customers churn at <b>{r.max():.1%}</b> "
                    f"vs {r.min():.1%} for {lo_l} customers."))
    out.sort(key=lambda x: -x[0])
    return [t for _, t in out[:6]]


# ------------------------------------------------------------------ load model + data
model_path = find_file("churn_model.joblib")
data_path = find_file(CSV_NAME)
DP = str(data_path) if data_path else None

if model_path is None:
    st.error("churn_model.joblib not found. Run the LAST notebook cell (joblib.dump) and copy "
             f"churn_model.joblib into this folder: {ROOT}")
    st.write("Files in this folder:", sorted(p.name for p in ROOT.iterdir()))
    st.stop()

try:
    model = load_model(str(model_path))
except Exception:
    st.error("The model file could not be loaded (usually a library version mismatch). "
             "Re-run the notebook in the same Python environment you use for Streamlit.")
    st.code(traceback.format_exc())
    st.stop()

NEEDS_DATA = f"Copy {CSV_NAME} into this folder ({ROOT}) to use this tab."
BASELINE = get_baseline(DP) if data_path else DEFAULT_BASE

# ------------------------------------------------------------------ sidebar
L = {}
with st.sidebar:
    st.markdown("### ⚙️ Control panel")
    st.markdown("**Risk thresholds**")
    HIGH_T = st.slider("HIGH risk at or above", 0.40, 0.90, 0.60, 0.05)
    MED_T = st.slider("MEDIUM risk at or above", 0.10, float(HIGH_T), min(0.35, float(HIGH_T)), 0.05)
    if data_path is not None:
        st.markdown("**Customer lookup**")
        _ids = load_data(DP)["customerID"].tolist()
        cust = st.selectbox("Load an existing customer into the Predict tab", ["— enter manually —"] + _ids)
        if cust != "— enter manually —":
            L = load_data(DP).loc[lambda d: d["customerID"] == cust].iloc[0].to_dict()
            st.success(f"Loaded {cust}. Open the 'Predict & Explain' tab.")
    st.divider()
    st.markdown("**Model**")
    try:
        _clf_name = type(model.named_steps["clf"]).__name__
    except Exception:
        _clf_name = type(model).__name__
    st.caption(f"Classifier: {_clf_name}")
    st.caption("Class balancing: SMOTE")
    st.caption(f"Dataset: {'loaded' if data_path else 'NOT FOUND'}")

# ------------------------------------------------------------------ tabs
(tab_over, tab_data, tab_insights, tab_seg, tab_predict, tab_batch, tab_whatif, tab_plan, tab_perf,
 tab_about) = st.tabs(["🏠 Overview", "🗂️ Dataset Explorer", "📊 Attrition Analysis", "👥 Segments & Survival",
                       "🔮 Predict & Explain", "📂 Batch Prediction", "🧪 What-if Simulator",
                       "💰 Retention Planner", "🏆 Model Performance", "📘 About Project"])

# =============================================================== 1. OVERVIEW
with tab_over:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            df = load_data(DP)
            lost_m = df.loc[df["ChurnFlag"] == 1, "MonthlyCharges"].sum()
            kpi_row([("Customers", f"{len(df):,}", "records analysed"),
                     ("Churn rate", f"{df['ChurnFlag'].mean():.1%}", f"{int(df['ChurnFlag'].sum()):,} customers left"),
                     ("Monthly revenue lost", f"${lost_m:,.0f}", f"≈ ${lost_m * 12:,.0f} per year"),
                     ("Avg tenure (churned)", f"{df.loc[df.ChurnFlag == 1, 'tenure'].mean():.1f} mo",
                      f"vs {df.loc[df.ChurnFlag == 0, 'tenure'].mean():.1f} mo for loyal customers"),
                     ("Avg monthly charge", f"${df['MonthlyCharges'].mean():.2f}", "")])
            st.write("")
            o1, o2 = st.columns([1, 2])
            with o1:
                pie = df["Churn"].value_counts().reset_index()
                pie.columns = ["Churn", "Customers"]
                show_chart(px.pie(pie, names="Churn", values="Customers", hole=0.55, color="Churn",
                                  color_discrete_map={"Yes": "#d62728", "No": "#2b9348"},
                                  title="Churn split"), height=330)
            with o2:
                st.markdown("#### 🔎 Key findings (auto-generated from the data)")
                for f in auto_findings(df):
                    st.markdown(f'<div class="finding">{f}</div>', unsafe_allow_html=True)
            o3, o4 = st.columns(2)
            with o3:
                heat = df.pivot_table(index="Contract", columns="InternetService", values="ChurnFlag",
                                      aggfunc="mean").mul(100).round(1)
                show_chart(px.imshow(heat, text_auto=True, color_continuous_scale="Reds",
                                     title="Churn rate (%): Contract × Internet service"), height=340)
            with o4:
                bins = pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
                tb = df.groupby(bins, observed=True)["ChurnFlag"].mean().mul(100).round(1).reset_index()
                tb.columns = ["Tenure (months)", "Churn rate (%)"]
                show_chart(px.bar(tb, x="Tenure (months)", y="Churn rate (%)", text="Churn rate (%)",
                                  color="Churn rate (%)", color_continuous_scale="Reds",
                                  title="Churn rate by tenure band"), height=340)
            st.caption("Takeaway: churn is concentrated among new, month-to-month customers, so retention effort "
                       "should start early in the customer lifecycle.")
        except Exception:
            st.error("Could not build the overview:")
            st.code(traceback.format_exc())

# ====================================================== 2. DATASET EXPLORER
with tab_data:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            df = load_data(DP)
            st.subheader("Dataset explorer")
            kpi_row([("Rows", f"{len(df):,}", "customers"),
                     ("Columns", f"{df.shape[1] - 1}", "incl. target 'Churn'"),
                     ("Duplicate IDs", f"{int(df['customerID'].duplicated().sum())}", ""),
                     ("Blank TotalCharges", f"{raw_missing_totalcharges(DP)}", "new customers, filled with 0"),
                     ("Churn imbalance", f"{df['ChurnFlag'].mean():.1%}", "minority class → SMOTE")])
            st.write("")
            d1, d2 = st.tabs(["Browse & filter", "Statistics & correlation"])
            with d1:
                f1, f2, f3, f4 = st.columns(4)
                churn_f = f1.multiselect("Churn", ["Yes", "No"], default=["Yes", "No"])
                contract_f = f2.multiselect("Contract", sorted(df["Contract"].unique()),
                                            default=sorted(df["Contract"].unique()))
                net_f = f3.multiselect("Internet service", sorted(df["InternetService"].unique()),
                                       default=sorted(df["InternetService"].unique()))
                ten_f = f4.slider("Tenure range (months)", 0, 72, (0, 72))
                q = st.text_input("Search by customer ID (e.g. 7590)")
                view = df[df["Churn"].isin(churn_f) & df["Contract"].isin(contract_f)
                          & df["InternetService"].isin(net_f) & df["tenure"].between(*ten_f)]
                if q:
                    view = view[view["customerID"].str.contains(q, case=False, na=False)]
                st.caption(f"Showing {len(view):,} of {len(df):,} customers · churn rate in this view: "
                           f"{(view['ChurnFlag'].mean() if len(view) else 0):.1%}")
                st.dataframe(view.drop(columns="ChurnFlag"), hide_index=True, height=380)
                st.download_button("⬇ Download filtered data (CSV)", view.drop(columns="ChurnFlag").to_csv(index=False),
                                   "filtered_customers.csv", "text/csv")
                st.markdown("**Data dictionary**")
                dd = pd.DataFrame({
                    "Column": list(DATA_DICTIONARY),
                    "Type": [str(df[c].dtype) if c in df.columns else "" for c in DATA_DICTIONARY],
                    "Unique values": [int(df[c].nunique()) if c in df.columns else 0 for c in DATA_DICTIONARY],
                    "Description": list(DATA_DICTIONARY.values())})
                st.dataframe(dd, hide_index=True)
            with d2:
                st.markdown("**Numeric summary**")
                st.dataframe(df[NUM_COLS].describe().round(2).T)
                num = df[NUM_COLS + ["ChurnFlag"]].rename(columns={"ChurnFlag": "Churn (1=yes)"})
                show_chart(px.imshow(num.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                                     zmin=-1, zmax=1, title="Correlation of numeric features with churn"), height=420)
                col = st.selectbox("Explore a column", [c for c in df.columns if c not in ("customerID", "ChurnFlag")])
                if col in NUM_COLS:
                    show_chart(px.histogram(df, x=col, color="Churn", marginal="box", barmode="overlay",
                                            opacity=0.65, title=f"{col} by churn"), height=380)
                else:
                    cnt = df.groupby([col, "Churn"]).size().reset_index(name="Customers")
                    show_chart(px.bar(cnt, x=col, y="Customers", color="Churn", barmode="group",
                                      color_discrete_map={"Yes": "#d62728", "No": "#2b9348"},
                                      title=f"{col} by churn"), height=380)
        except Exception:
            st.error("Could not build the dataset explorer:")
            st.code(traceback.format_exc())

# ======================================================= 3. ATTRITION ANALYSIS
with tab_insights:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            df = load_data(DP)
            st.subheader("Why do customers leave?")
            col = st.selectbox("Churn rate by …", ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                                                   "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                                   "StreamingTV", "PaperlessBilling", "SeniorCitizen",
                                                   "Partner", "Dependents", "gender"])
            rate = df.groupby(col)["ChurnFlag"].agg(["mean", "size"]).reset_index()
            rate["Churn rate (%)"] = (rate["mean"] * 100).round(1)
            show_chart(px.bar(rate, x=col, y="Churn rate (%)", text="Churn rate (%)", hover_data=["size"],
                              color="Churn rate (%)", color_continuous_scale="Reds",
                              title=f"Churn rate by {col}"), height=360)
            a, b = st.columns(2)
            with a:
                show_chart(px.histogram(df, x="tenure", color="Churn", barmode="overlay", opacity=0.65,
                                        color_discrete_map={"Yes": "#d62728", "No": "#2b9348"},
                                        title="Tenure distribution"), height=340)
            with b:
                show_chart(px.box(df, x="Churn", y="MonthlyCharges", color="Churn",
                                  color_discrete_map={"Yes": "#d62728", "No": "#2b9348"},
                                  title="Monthly charges vs churn"), height=340)
            c1, c2 = st.columns(2)
            with c1:
                addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                          "StreamingTV", "StreamingMovies"]
                rows = []
                for a_ in addons:
                    sub = df[df["InternetService"] != "No"]
                    r = sub.groupby(a_)["ChurnFlag"].mean()
                    rows.append({"Service": a_, "Has it (%)": round(r.get("Yes", 0) * 100, 1),
                                 "Does not (%)": round(r.get("No", 0) * 100, 1)})
                ad = pd.DataFrame(rows).melt("Service", var_name="Customer", value_name="Churn rate (%)")
                show_chart(px.bar(ad, x="Service", y="Churn rate (%)", color="Customer", barmode="group",
                                  title="Add-on services protect against churn (internet customers)"), height=380)
            with c2:
                mb = pd.cut(df["MonthlyCharges"], [0, 35, 55, 75, 95, 130],
                            labels=["≤35", "35-55", "55-75", "75-95", "95+"])
                mr = df.groupby(mb, observed=True)["ChurnFlag"].mean().mul(100).round(1).reset_index()
                mr.columns = ["Monthly charge ($)", "Churn rate (%)"]
                show_chart(px.line(mr, x="Monthly charge ($)", y="Churn rate (%)", markers=True,
                                   title="Churn rate rises with monthly charge"), height=380)
            st.markdown("**Compare two factors**")
            x1, x2 = st.columns(2)
            ra = x1.selectbox("Rows", ["Contract", "InternetService", "PaymentMethod", "TechSupport"], index=0)
            ca = x2.selectbox("Columns", ["InternetService", "PaymentMethod", "TechSupport", "Contract"], index=1)
            if ra == ca:
                st.info("Choose two different factors.")
            else:
                hm = df.pivot_table(index=ra, columns=ca, values="ChurnFlag", aggfunc="mean").mul(100).round(1)
                show_chart(px.imshow(hm, text_auto=True, color_continuous_scale="Reds",
                                     title=f"Churn rate (%): {ra} × {ca}"), height=380)
        except Exception:
            st.error("Could not draw the attrition charts:")
            st.code(traceback.format_exc())

# ====================================================== 4. SEGMENTS & SURVIVAL
with tab_seg:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            df = load_data(DP)
            st.subheader("Customer segmentation (K-Means)")
            st.caption("Groups customers by tenure, monthly charges and total charges. "
                       "The segment with the highest churn rate is your high-risk group.")
            k = st.slider("Number of segments", 2, 6, 4)
            seg = pd.Series(run_kmeans(DP, k), index=df.index).map(lambda i: f"Segment {i + 1}")
            d2 = df.assign(Segment=seg)
            summ = (d2.groupby("Segment")
                    .agg(Customers=("ChurnFlag", "size"), Avg_tenure=("tenure", "mean"),
                         Avg_monthly=("MonthlyCharges", "mean"), Avg_total=("TotalCharges", "mean"),
                         Churn_rate=("ChurnFlag", "mean")).reset_index())
            summ["Churn_rate"] = (summ["Churn_rate"] * 100).round(1)
            summ = summ.round(1).sort_values("Churn_rate", ascending=False).reset_index(drop=True)
            worst = summ.iloc[0]
            st.markdown(f'<div class="panel"><b>Highest-risk group: {worst["Segment"]}</b> · '
                        f'{worst["Churn_rate"]}% churn · {int(worst["Customers"]):,} customers · '
                        f'average tenure {worst["Avg_tenure"]} months, ${worst["Avg_monthly"]} per month.</div>',
                        unsafe_allow_html=True)
            st.write("")
            s1, s2 = st.columns([1, 1])
            with s1:
                st.dataframe(summ, hide_index=True)
            with s2:
                show_chart(px.bar(summ, x="Segment", y="Churn_rate", text="Churn_rate", color="Churn_rate",
                                  color_continuous_scale="Reds", title="Churn rate by segment (%)"), height=300)
            show_chart(px.scatter(d2, x="tenure", y="MonthlyCharges", color="Segment", opacity=0.6,
                                  title="Segments: tenure vs monthly charges"), height=420)

            st.divider()
            st.subheader("Survival analysis (when do customers churn?)")
            st.caption("Kaplan-Meier curves: the share of customers still active after each month of tenure.")
            grp = st.selectbox("Compare by", ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
            fig = go.Figure()
            rows_s = []
            for g, sub in df.groupby(grp):
                t, S = km_curve(sub["tenure"], sub["ChurnFlag"])
                fig.add_trace(go.Scatter(x=t, y=S * 100, mode="lines", name=str(g), line_shape="hv"))
                rows_s.append({grp: g, "Still active after 12 months (%)": round(S[12] * 100, 1),
                               "after 24 months (%)": round(S[24] * 100, 1),
                               "after 48 months (%)": round(S[48] * 100, 1)})
            fig.update_layout(title=f"Customer survival by {grp}", xaxis_title="Tenure (months)",
                              yaxis_title="Customers still active (%)", yaxis_range=[0, 102])
            show_chart(fig, height=420)
            st.dataframe(pd.DataFrame(rows_s), hide_index=True)
        except Exception:
            st.error("Could not build the segmentation / survival analysis:")
            st.code(traceback.format_exc())

# =============================================================== 5. PREDICT
with tab_predict:
    st.subheader("Single customer prediction")
    if L:
        st.markdown(f'<div class="panel">Loaded customer <b>{L.get("customerID")}</b> from the dataset. '
                    f'Actual outcome in the data: <b>{L.get("Churn")}</b>. You can still edit any field below.</div>',
                    unsafe_allow_html=True)
        st.write("")

    def g(key, default):
        return L.get(key, default)

    def sel(label, options, default=None):
        i = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=i)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Profile**")
        gender = sel("Gender", ["Female", "Male"], g("gender", "Female"))
        senior = sel("Senior citizen", ["No", "Yes"], "Yes" if str(g("SeniorCitizen", "0")) == "1" else "No")
        partner = sel("Has partner", ["No", "Yes"], g("Partner", "No"))
        dependents = sel("Has dependents", ["No", "Yes"], g("Dependents", "No"))
        tenure = st.slider("Tenure (months)", 0, 72, int(g("tenure", 12)))
    with c2:
        st.markdown("**Services**")
        phone = sel("Phone service", ["Yes", "No"], g("PhoneService", "Yes"))
        multi = sel("Multiple lines", ["No", "Yes", "No phone service"], g("MultipleLines", "No"))
        internet = sel("Internet service", ["Fiber optic", "DSL", "No"], g("InternetService", "Fiber optic"))
        no_net = internet == "No"
        opts = ["No internet service"] if no_net else ["No", "Yes"]
        security = sel("Online security", opts, g("OnlineSecurity", "No"))
        backup = sel("Online backup", opts, g("OnlineBackup", "No"))
        protection = sel("Device protection", opts, g("DeviceProtection", "No"))
        support = sel("Tech support", opts, g("TechSupport", "No"))
        tv = sel("Streaming TV", opts, g("StreamingTV", "No"))
        movies = sel("Streaming movies", opts, g("StreamingMovies", "No"))
    with c3:
        st.markdown("**Billing**")
        contract = sel("Contract", ["Month-to-month", "One year", "Two year"], g("Contract", "Month-to-month"))
        paperless = sel("Paperless billing", ["Yes", "No"], g("PaperlessBilling", "Yes"))
        payment = sel("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                         "Credit card (automatic)"], g("PaymentMethod", "Electronic check"))
        monthly = st.number_input("Monthly charges", 15.0, 130.0, float(g("MonthlyCharges", 70.0)), step=0.5)
        total = st.number_input("Total charges", 0.0, 10000.0,
                                float(g("TotalCharges", round(tenure * monthly, 2))), step=10.0)

    row = {
        "gender": gender, "SeniorCitizen": "1" if senior == "Yes" else "0", "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multi if phone == "Yes" else "No phone service", "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    if st.button("Predict churn risk", type="primary"):
        try:
            prob, contrib = explain_prediction(model, row, BASELINE)
        except Exception:
            st.error("Prediction failed. Details:")
            st.code(traceback.format_exc())
            st.stop()
        level = risk_level(prob)
        g1, g2 = st.columns(2)
        with g1:
            show_chart(make_gauge(prob), height=300)
        with g2:
            tips = []
            if contract == "Month-to-month":
                tips.append("Offer a discount to move to a 1- or 2-year contract.")
            if tenure < 12:
                tips.append("New customer: run an onboarding / early-life engagement campaign.")
            if internet == "Fiber optic" and support == "No":
                tips.append("Bundle free Tech Support for fiber customers.")
            if payment == "Electronic check":
                tips.append("Encourage automatic payment (small bill credit).")
            if security == "No" and not no_net:
                tips.append("Offer Online Security as a trial add-on.")
            if not tips:
                tips.append("Keep service quality high and monitor this customer." if level == "LOW"
                            else "Reach out proactively with a loyalty offer.")
            items = "".join(f"<li>{t}</li>" for t in tips)
            st.markdown(
                f'<div class="panel"><span class="pill" style="background:{RISK_COLORS[level]}">'
                f'{level} RISK</span><p style="margin:12px 0 6px 0"><b>Recommended actions</b></p>'
                f"<ul>{items}</ul>"
                f'<p style="color:#667085;font-size:.85rem;margin:6px 0 0 0">Estimated annual revenue at risk: '
                f"<b>${prob * monthly * 12:,.0f}</b></p></div>", unsafe_allow_html=True)

        st.markdown("#### 🧠 Why this score? (explainability)")
        st.caption("Each bar shows how much this customer's value for a feature moves the churn probability "
                   "compared with a typical customer. Red pushes risk up, green pulls it down.")
        bar_colors = ["#d62728" if v > 0 else "#2b9348" for v in contrib["Impact"]]
        fig = go.Figure(go.Bar(x=contrib["Impact"], y=contrib["Feature"], orientation="h",
                               marker_color=bar_colors,
                               text=[f"{v:+.1f} pp" for v in contrib["Impact"]], textposition="outside"))
        fig.update_layout(title="Top factors behind this prediction", xaxis_title="Change in churn probability (percentage points)")
        show_chart(fig, height=430)

        report = pd.DataFrame([{**row, "Churn_Probability_%": round(prob * 100, 1), "Risk_Level": level}])
        st.download_button("⬇ Download this prediction (CSV)", report.to_csv(index=False),
                           "single_prediction.csv", "text/csv")

# ======================================================== 6. BATCH PREDICTION
with tab_batch:
    st.subheader("Batch prediction")
    st.write("Score many customers at once. Upload a CSV with the same columns as the Telco dataset "
             "(`customerID` and `Churn` columns are optional and ignored for scoring).")
    b1, b2 = st.columns([2, 1])
    upload = b1.file_uploader("Upload customer CSV", type=["csv"])
    template = pd.DataFrame([
        ["7590-VHVEG", "Female", 0, "Yes", "No", 1, "No", "No phone service", "DSL", "No", "Yes", "No", "No",
         "No", "No", "Month-to-month", "Yes", "Electronic check", 29.85, 29.85],
        ["5575-GNVDE", "Male", 0, "No", "No", 34, "Yes", "No", "DSL", "Yes", "No", "Yes", "No", "No", "No",
         "One year", "No", "Mailed check", 56.95, 1889.5],
    ], columns=["customerID"] + FEATURES)
    b2.download_button("Download CSV template", template.to_csv(index=False), "churn_template.csv", "text/csv")
    use_sample = b2.checkbox("Use 300 sample customers from the dataset", disabled=data_path is None)

    batch_in = None
    if upload is not None:
        try:
            batch_in = pd.read_csv(upload)
        except Exception:
            st.error("Could not read that file as CSV.")
            st.code(traceback.format_exc())
    elif use_sample and data_path is not None:
        batch_in = load_data(DP).sample(300, random_state=1).drop(columns=["ChurnFlag"]).reset_index(drop=True)

    if batch_in is not None:
        missing = [c for c in FEATURES if c not in batch_in.columns]
        if missing:
            st.error("Your file is missing these columns: " + ", ".join(missing))
        else:
            X = batch_in[FEATURES].copy()
            for c in X.columns:
                if X[c].dtype == object:
                    X[c] = X[c].astype(str).str.strip()
            for c in NUM_COLS:
                X[c] = pd.to_numeric(X[c], errors="coerce")
            filled = int(X[NUM_COLS].isna().any(axis=1).sum())
            X["TotalCharges"] = X["TotalCharges"].fillna(0)
            X["tenure"] = X["tenure"].fillna(X["tenure"].median())
            X["MonthlyCharges"] = X["MonthlyCharges"].fillna(X["MonthlyCharges"].median())
            X["SeniorCitizen"] = normalize_senior(X["SeniorCitizen"])
            try:
                probs = model.predict_proba(X)[:, 1]
            except Exception:
                st.error("Scoring failed. Details:")
                st.code(traceback.format_exc())
                st.stop()
            if filled:
                st.warning(f"{filled} row(s) had missing numbers; they were filled with defaults.")

            out = batch_in.copy()
            out.insert(0, "Risk_Level", [risk_level(p) for p in probs])
            out.insert(0, "Churn_Probability_%", np.round(probs * 100, 1))
            out = out.sort_values("Churn_Probability_%", ascending=False).reset_index(drop=True)
            at_risk = float((probs * X["MonthlyCharges"].to_numpy() * 12).sum())

            kpi_row([("Customers scored", f"{len(out):,}", ""),
                     ("High risk", f"{(out['Risk_Level'] == 'HIGH').sum():,}", f"probability ≥ {HIGH_T:.0%}"),
                     ("Average churn probability", f"{probs.mean():.1%}", ""),
                     ("Annual revenue at risk", f"${at_risk:,.0f}", "monthly charge × 12 × probability")])
            st.write("")
            bc1, bc2 = st.columns(2)
            counts = out["Risk_Level"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"]).fillna(0).reset_index()
            counts.columns = ["Risk level", "Customers"]
            with bc1:
                show_chart(px.bar(counts, x="Risk level", y="Customers", color="Risk level", text="Customers",
                                  color_discrete_map=RISK_COLORS, title="Customers by risk level"), height=320)
            with bc2:
                show_chart(px.histogram(out, x="Churn_Probability_%", nbins=25,
                                        title="Distribution of churn probability"), height=320)
            st.markdown("**Highest-risk customers**")
            st.dataframe(out.head(50), hide_index=True)
            st.download_button("⬇ Download all results (CSV)", out.to_csv(index=False),
                               "churn_predictions.csv", "text/csv", type="primary")
    else:
        st.info("Upload a CSV, or tick the sample box, to see predictions.")

# ===================================================== 7. WHAT-IF SIMULATOR
with tab_whatif:
    st.subheader("What-if retention simulator")
    st.write("Uses the customer entered in the **Predict & Explain** tab. Choose retention actions and see how the "
             "model's churn probability and expected annual revenue change.")
    try:
        base = dict(row)
        p0 = float(model.predict_proba(pd.DataFrame([base]))[0][1])
        actions = {}
        if base["Contract"] != "One year":
            actions["Move to a 1-year contract"] = {"Contract": "One year"}
        if base["Contract"] != "Two year":
            actions["Move to a 2-year contract"] = {"Contract": "Two year"}
        if base["InternetService"] != "No":
            if base["TechSupport"] != "Yes":
                actions["Add Tech Support (free)"] = {"TechSupport": "Yes"}
            if base["OnlineSecurity"] != "Yes":
                actions["Add Online Security (free)"] = {"OnlineSecurity": "Yes"}
        if base["PaymentMethod"] not in ("Bank transfer (automatic)", "Credit card (automatic)"):
            actions["Switch to automatic payment"] = {"PaymentMethod": "Bank transfer (automatic)"}

        discount = st.slider("Price discount (%)", 0, 30, 0)
        if discount:
            actions[f"{discount}% price discount"] = {"MonthlyCharges": round(base["MonthlyCharges"] * (1 - discount / 100), 2)}

        def scenario(changes):
            r = dict(base)
            for d in changes:
                r.update(d)
            return r

        def revenue(p, r):
            return (1 - p) * r["MonthlyCharges"] * 12

        names = list(actions)
        rows_ = [scenario([actions[n]]) for n in names]
        probs_ = model.predict_proba(pd.DataFrame(rows_))[:, 1] if rows_ else []
        base_rev = revenue(p0, base)

        chosen = st.multiselect("Combine actions into one plan", names)
        plan_row = scenario([actions[n] for n in chosen]) if chosen else None
        p_plan = float(model.predict_proba(pd.DataFrame([plan_row]))[0][1]) if chosen else None

        k = [("Current churn probability", f"{p0:.1%}", risk_level(p0) + " risk"),
             ("Expected annual revenue", f"${base_rev:,.0f}", "(1 − probability) × monthly × 12")]
        if chosen:
            k.append(("Plan churn probability", f"{p_plan:.1%}", f"{(p_plan - p0) * 100:+.1f} percentage points"))
            k.append(("Plan expected revenue", f"${revenue(p_plan, plan_row):,.0f}",
                      f"{revenue(p_plan, plan_row) - base_rev:+,.0f} vs now"))
        kpi_row(k)
        st.write("")

        if names:
            table = pd.DataFrame({
                "Action": names,
                "New churn probability %": np.round(np.array(probs_) * 100, 1),
                "Change (pp)": np.round((np.array(probs_) - p0) * 100, 1),
                "Expected annual revenue change ($)": [round(revenue(p, r) - base_rev) for p, r in zip(probs_, rows_)],
            }).sort_values("Change (pp)").reset_index(drop=True)
            labels = ["Current"] + list(table["Action"]) + (["Your plan"] if chosen else [])
            vals = [p0 * 100] + list(table["New churn probability %"]) + ([p_plan * 100] if chosen else [])
            colors = ["#667085"] + ["#0f766e"] * len(table) + (["#2b9348"] if chosen else [])
            fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors,
                                   text=[f"{v:.1f}%" for v in vals], textposition="outside"))
            fig.update_layout(title="Churn probability by scenario", xaxis_title="Churn probability (%)",
                              yaxis=dict(autorange="reversed"))
            show_chart(fig, height=120 + 45 * len(labels))
            st.markdown("**Each action on its own**")
            st.dataframe(table, hide_index=True)
        else:
            st.info("This customer already has every available retention option applied.")
        st.caption("Model-based estimates for decision support. They show what the model predicts, "
                   "not guaranteed causal effects; validate with a real retention test.")
    except Exception:
        st.error("The simulator hit an error:")
        st.code(traceback.format_exc())

# =================================================== 8. RETENTION PLANNER (ROI)
with tab_plan:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            st.subheader("Retention campaign planner")
            st.write("Decide **how many** at-risk customers to target. Customers are ranked by expected annual "
                     "revenue at risk (churn probability × monthly charge × 12).")
            pa, pb, pc = st.columns(3)
            cost = pa.number_input("Cost per retention offer ($)", 1.0, 500.0, 40.0, step=5.0)
            success = pb.slider("Offer success rate (%)", 5, 80, 30) / 100
            budget = pc.number_input("Campaign budget ($)", 100.0, 500000.0, 20000.0, step=500.0)

            df = load_data(DP)
            probs_all = score_all(model, DP)
            plan = df[["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges"]].copy()
            plan["Churn_Probability_%"] = np.round(probs_all * 100, 1)
            plan["Risk_Level"] = [risk_level(p) for p in probs_all]
            plan["Revenue_at_risk"] = probs_all * plan["MonthlyCharges"] * 12
            plan = plan.sort_values("Revenue_at_risk", ascending=False).reset_index(drop=True)

            n_all = np.arange(1, len(plan) + 1)
            saved = (plan["Revenue_at_risk"] * success).cumsum().to_numpy()
            net = saved - n_all * cost
            n_opt = int(n_all[np.argmax(net)])
            n_budget = int(min(len(plan), budget // cost))
            n_sel = max(n_budget, 1)

            kpi_row([("Customers you can target", f"{n_budget:,}", f"budget ÷ cost per offer"),
                     ("Expected revenue saved", f"${saved[n_sel - 1]:,.0f}", f"{success:.0%} offer success"),
                     ("Campaign cost", f"${n_sel * cost:,.0f}", ""),
                     ("Net benefit", f"${net[n_sel - 1]:,.0f}", f"ROI {net[n_sel - 1] / (n_sel * cost):.1f}×"),
                     ("Best number to target", f"{n_opt:,}", f"max net benefit ${net.max():,.0f}")])
            st.write("")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=n_all, y=net, mode="lines", name="Net benefit",
                                     line=dict(color="#0f766e", width=3)))
            fig.add_vline(x=n_budget, line_dash="dash", line_color="#f08c00",
                          annotation_text="your budget", annotation_position="top left")
            fig.add_vline(x=n_opt, line_dash="dot", line_color="#2b9348",
                          annotation_text="optimum", annotation_position="top right")
            fig.update_layout(title="Net benefit vs number of customers targeted",
                              xaxis_title="Customers targeted (highest revenue-at-risk first)",
                              yaxis_title="Net benefit ($)")
            show_chart(fig, height=380)
            st.markdown(f"**Top {min(n_sel, 100)} customers to contact first**")
            show_df = plan.head(min(n_sel, 100)).copy()
            show_df["Revenue_at_risk"] = show_df["Revenue_at_risk"].round(0)
            st.dataframe(show_df, hide_index=True)
            st.download_button("⬇ Download target list (CSV)", plan.head(n_sel).round(2).to_csv(index=False),
                               "retention_target_list.csv", "text/csv", type="primary")
            st.caption("Note: probabilities come from the saved model scored on the full dataset (including "
                       "its training part), so absolute figures are optimistic. Use them to compare strategies, "
                       "and confirm the success rate with a pilot campaign.")
        except Exception:
            st.error("Could not build the retention planner:")
            st.code(traceback.format_exc())

# ========================================================= 9. MODEL PERFORMANCE
with tab_perf:
    if data_path is None:
        st.info(NEEDS_DATA)
    else:
        try:
            y_test, prob = score_test(model, DP)
            st.caption("Your saved model is scored on the same 20% hold-out split used in the notebook "
                       "(stratified, random_state = 42).")
            thr = st.slider("Decision threshold (lower = catch more churners, more false alarms)",
                            0.05, 0.95, 0.50, 0.05)
            pred = (prob >= thr).astype(int)
            kpi_row([("ROC-AUC", f"{roc_auc_score(y_test, prob):.3f}", "threshold independent"),
                     ("Accuracy", f"{accuracy_score(y_test, pred):.3f}", ""),
                     ("Precision (churn)", f"{precision_score(y_test, pred, zero_division=0):.3f}", ""),
                     ("Recall (churn)", f"{recall_score(y_test, pred):.3f}", "churners caught"),
                     ("F1 (churn)", f"{f1_score(y_test, pred):.3f}", "")])
            st.write("")
            p1, p2 = st.columns(2)
            with p1:
                cm = confusion_matrix(y_test, pred)
                show_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Teal",
                                     x=["Predicted: stays", "Predicted: churns"],
                                     y=["Actual: stays", "Actual: churns"], title="Confusion matrix"), height=360)
            with p2:
                fpr, tpr, _ = roc_curve(y_test, prob)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model", line=dict(color="#0f766e", width=3)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                         line=dict(dash="dash", color="#98a2b3")))
                fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
                show_chart(fig, height=360)
            p3, p4 = st.columns(2)
            with p3:
                pr, rc, _ = precision_recall_curve(y_test, prob)
                fig = go.Figure(go.Scatter(x=rc, y=pr, mode="lines", line=dict(color="#d62728", width=3)))
                fig.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision")
                show_chart(fig, height=340)
            with p4:
                try:
                    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
                    fn = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
                    imp = (clf.feature_importances_ if hasattr(clf, "feature_importances_")
                           else np.abs(clf.coef_[0]))
                    fi = pd.Series(imp, index=fn).sort_values(ascending=False).head(15).iloc[::-1]
                    show_chart(px.bar(x=fi.values, y=fi.index, orientation="h",
                                      title="Top 15 features driving churn",
                                      labels={"x": "Importance", "y": ""}), height=340)
                except Exception:
                    st.info("Feature importance is not available for this model type.")

            p5, p6 = st.columns(2)
            with p5:
                ths = np.arange(0.05, 0.96, 0.01)
                pr_l = [precision_score(y_test, (prob >= t).astype(int), zero_division=0) for t in ths]
                rc_l = [recall_score(y_test, (prob >= t).astype(int)) for t in ths]
                f1_l = [f1_score(y_test, (prob >= t).astype(int), zero_division=0) for t in ths]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ths, y=pr_l, name="Precision"))
                fig.add_trace(go.Scatter(x=ths, y=rc_l, name="Recall"))
                fig.add_trace(go.Scatter(x=ths, y=f1_l, name="F1", line=dict(width=3)))
                fig.add_vline(x=thr, line_dash="dash", line_color="#667085")
                fig.update_layout(title=f"Threshold sweep (best F1 at {ths[int(np.argmax(f1_l))]:.2f})",
                                  xaxis_title="Decision threshold", yaxis_title="Score")
                show_chart(fig, height=340)
            with p6:
                order = np.argsort(-prob)
                cum = np.cumsum(y_test[order]) / max(y_test.sum(), 1) * 100
                pct = np.arange(1, len(order) + 1) / len(order) * 100
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=pct, y=cum, name="Model", line=dict(color="#0f766e", width=3)))
                fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random",
                                         line=dict(dash="dash", color="#98a2b3")))
                fig.update_layout(title="Cumulative gain: churners caught by contacting the top X%",
                                  xaxis_title="% of customers contacted (highest risk first)",
                                  yaxis_title="% of all churners caught")
                show_chart(fig, height=340)
                top20 = cum[int(len(order) * 0.2) - 1]
                st.caption(f"Contacting the top 20% riskiest customers catches about {top20:.0f}% of all churners.")

            st.divider()
            st.subheader("Compare model types")
            st.caption("Trains Logistic Regression, Random Forest and XGBoost (with SMOTE) on the training "
                       "split and scores them on the same hold-out set.")
            if st.button("Train & compare 3 models"):
                st.session_state["compare"] = compare_models(DP)
            if "compare" in st.session_state:
                cmp_df = st.session_state["compare"]
                st.dataframe(cmp_df, hide_index=True)
                long = cmp_df.melt("Model", var_name="Metric", value_name="Score")
                show_chart(px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                                  title="Model comparison"), height=380)
        except Exception:
            st.error("Could not compute the model performance:")
            st.code(traceback.format_exc())

# ============================================================== 10. ABOUT
with tab_about:
    st.subheader("About this project")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            '<div class="panel"><h4 style="margin-top:0">🎯 Problem statement</h4>'
            "<p>Acquiring a new customer costs far more than keeping an existing one. Telecom companies lose "
            "revenue every time a subscriber leaves, so they need to know <b>who</b> is likely to leave, "
            "<b>why</b>, and <b>what</b> to do about it before it happens.</p>"
            '<h4>✅ Objectives</h4><ul>'
            "<li>Predict churn probability for each customer</li>"
            "<li>Identify the main drivers of attrition</li>"
            "<li>Segment customers and analyse survival over tenure</li>"
            "<li>Support decisions with a what-if simulator and ROI planner</li></ul></div>",
            unsafe_allow_html=True)
    with a2:
        st.markdown(
            '<div class="panel"><h4 style="margin-top:0">🛠️ Methodology</h4><ol>'
            "<li><b>Data cleaning</b> - convert TotalCharges to numeric, handle blanks, encode the target</li>"
            "<li><b>Preprocessing</b> - StandardScaler for numeric, One-Hot Encoding for categorical features</li>"
            "<li><b>Class imbalance</b> - SMOTE on the training split only (no leakage)</li>"
            "<li><b>Modelling</b> - Logistic Regression, Random Forest, XGBoost compared; best model saved with joblib</li>"
            "<li><b>Evaluation</b> - stratified 80/20 hold-out, ROC-AUC, precision, recall, F1, PR curve</li>"
            "<li><b>Deployment</b> - this Streamlit dashboard</li></ol></div>",
            unsafe_allow_html=True)
    st.write("")
    a3, a4 = st.columns(2)
    with a3:
        st.markdown(
            '<div class="panel"><h4 style="margin-top:0">✨ Dashboard features</h4><ul>'
            "<li>Executive overview with auto-generated findings</li>"
            "<li>Dataset explorer: filters, search, dictionary, correlations, download</li>"
            "<li>Attrition drivers, K-Means segments, Kaplan-Meier survival</li>"
            "<li>Single, lookup and batch prediction with risk levels</li>"
            "<li>Explainable predictions (why this score)</li>"
            "<li>What-if retention simulator and campaign ROI planner</li>"
            "<li>Model performance with adjustable threshold, gain chart and model comparison</li></ul></div>",
            unsafe_allow_html=True)
    with a4:
        st.markdown(
            '<div class="panel"><h4 style="margin-top:0">⚠️ Limitations &amp; future work</h4><ul>'
            "<li>Single public dataset; results may differ on other telecom data</li>"
            "<li>What-if results are model estimates, not proven causal effects</li>"
            "<li>No time-series history per customer (only a snapshot)</li>"
            "<li>Future: SHAP explanations, hyper-parameter tuning, A/B-tested retention offers, "
            "scheduled retraining and live CRM integration</li></ul></div>",
            unsafe_allow_html=True)

st.markdown('<div class="footer">Customer Churn Prediction &amp; Attrition Analysis · Data Science project</div>',
            unsafe_allow_html=True)