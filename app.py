"""Interactive Streamlit Credit Risk & Policy Decision Dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from creditrisk.data import Preprocessor, TARGET, clean, load_raw, stratified_split
from creditrisk.decision import evaluate_application
from creditrisk.metrics import bootstrap_ci, brier_score, roc_auc
from creditrisk.model import LogisticRegressionSGD

st.set_page_config(page_title="Credit Risk & Decision Engine", layout="wide")


@st.cache_resource
def train_and_evaluate(csv_path: str = "credit_risk_dataset.csv") -> dict:
    """Load dataset, run leak-free splits, and train both full and ablated models."""
    df = clean(load_raw(csv_path))
    y = df[TARGET].to_numpy(int)
    tr_idx, _, te_idx = stratified_split(y, fractions=(0.7, 0.15, 0.15), seed=0)
    train_df, test_df = df.iloc[tr_idx], df.iloc[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]

    artifacts = {}
    for use_lender in (True, False):
        prep = Preprocessor(use_lender_features=use_lender).fit(train_df)
        X_train = prep.transform(train_df)
        X_test = prep.transform(test_df)

        model = LogisticRegressionSGD(lr=0.1, epochs=35, batch_size=64, l2=0.01, seed=0).fit(
            X_train, y_train
        )
        probs_test = model.predict_proba(X_test)
        auc = roc_auc(y_test, probs_test)
        ci_lo, ci_hi = bootstrap_ci(roc_auc, y_test, probs_test, n_boot=500, seed=0)
        brier = brier_score(y_test, probs_test)

        artifacts[use_lender] = {
            "prep": prep,
            "model": model,
            "auc": auc,
            "ci": (ci_lo, ci_hi),
            "brier": brier,
        }
    return artifacts


st.title("Credit Risk & Policy Decision Engine")
st.caption(
    "From-scratch L2 Logistic Regression (NumPy), leak-free preprocessing, "
    "bootstrap uncertainty quantification, and deterministic risk-tier routing."
)

with st.expander("How to Use These Inputs (User Guide)"):
    st.markdown(
        """
        Use the **left sidebar** to simulate a consumer loan application ($500–$50,000) and inspect how the model scores default risk:
        * **Include Lender Features (Grade & Interest Rate):** Turn **ON** to include the bank's pre-assigned loan grade and interest rate, or **OFF** to evaluate the applicant strictly on their personal financial profile.
        * **Age & Annual Income ($):** Applicant's age and gross yearly income before taxes (used automatically to compute their loan-to-income ratio).
        * **Home Ownership:** Current housing situation (`RENT`, `MORTGAGE` if paying off an existing home loan, `OWN` outright, or `OTHER`).
        * **Employment Length:** Total years at current/recent employment. Checking **Unverified / Missing** automatically routes the application to `MANUAL_REVIEW` for safety.
        * **Loan Intent & Loan Amount ($):** Purpose of the consumer loan (`EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`) and requested dollar amount.
        * **Prior Default on File (`Y`/`N`) & Credit History Length:** Whether the applicant has a past default on their credit bureau file and how many years of credit history they have.
        * **Lender-Assigned Fields (`Loan Grade A–G` & `Interest Rate %`):** Internal risk rating (`A` = lowest risk, `G` = highest risk) and annual interest rate (active when the top toggle is ON).
        """
    )

artifacts = train_and_evaluate()

# --- Sidebar: Applicant Inputs & Governance Toggle ---
st.sidebar.header("Applicant Profile")

use_lender = st.sidebar.toggle(
    "Include Lender Features (Grade & Interest Rate)",
    value=True,
    help="Turn off to audit predictions using objective applicant financials only.",
)

age = st.sidebar.slider("Age", min_value=18, max_value=80, value=30)
income = st.sidebar.number_input("Annual Income ($)", min_value=5000, max_value=500000, value=55000, step=2500)
home_ownership = st.sidebar.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])

emp_missing = st.sidebar.checkbox("Employment Length Unverified / Missing", value=False)
max_emp = max(0, age - 14)
emp_length = np.nan if emp_missing else float(
    st.sidebar.slider("Employment Length (Years)", min_value=0, max_value=min(40, max_emp), value=min(4, max_emp))
)

loan_intent = st.sidebar.selectbox(
    "Loan Intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
)
loan_amnt = st.sidebar.number_input("Loan Amount ($)", min_value=500, max_value=50000, value=10000, step=500)
prior_default_str = st.sidebar.selectbox("Prior Default on File", ["N", "Y"])
cred_hist = st.sidebar.slider("Credit History Length (Years)", min_value=1, max_value=30, value=5)

st.sidebar.divider()
st.sidebar.subheader("Lender-Assigned Fields")
loan_grade = st.sidebar.selectbox("Loan Grade", list("ABCDEFG"), index=1, disabled=not use_lender)
loan_int_rate = st.sidebar.slider(
    "Interest Rate (%)", min_value=5.0, max_value=25.0, value=10.5, step=0.25, disabled=not use_lender
)

# --- Build Single-Row Applicant DataFrame & Score ---
applicant_df = pd.DataFrame(
    [
        {
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home_ownership,
            "person_emp_length": emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": round(loan_amnt / max(income, 1), 4),
            "cb_person_default_on_file": prior_default_str,
            "cb_person_cred_hist_length": cred_hist,
        }
    ]
)

active = artifacts[use_lender]
prep: Preprocessor = active["prep"]
model: LogisticRegressionSGD = active["model"]

x_vec = prep.transform(applicant_df)
prob_default = float(model.predict_proba(x_vec)[0])
decision = evaluate_application(
    prob_default=prob_default,
    prior_default=(prior_default_str == "Y"),
    emp_length_missing=emp_missing,
)

# --- Main Layout: Decision & Explainability ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Application Assessment")
    st.metric("Predicted Default Probability", f"{prob_default:.1%}")

    if decision.tier == "APPROVE":
        st.success(f"**Decision: {decision.tier}** — {decision.reason}")
    elif decision.tier == "MANUAL_REVIEW":
        st.warning(f"**Decision: {decision.tier}** — {decision.reason}")
    else:
        st.error(f"**Decision: {decision.tier}** — {decision.reason}")

with col2:
    st.subheader("Top 3 Risk Drivers (Log-Odds Impact)")
    drivers = model.explain(x_vec[0], prep.feature_names_, top_k=3)
    for feat, impact in drivers:
        direction = "Increases risk" if impact > 0 else "Decreases risk"
        st.write(f"- **`{feat}`**: `{impact:+.3f}` ({direction})")

st.divider()

# --- Model Audit & Bias Ablation Comparison ---
st.subheader("Holdout Test Set Audit & Leakage Ablation")
full_res = artifacts[True]
abl_res = artifacts[False]

audit_df = pd.DataFrame(
    [
        {
            "Configuration": "Full Feature Set (Applicant + Lender Grade/Rate)",
            "Test ROC-AUC": f"{full_res['auc']:.4f}",
            "95% Bootstrap CI": f"[{full_res['ci'][0]:.4f}, {full_res['ci'][1]:.4f}]",
            "Brier Score (Calibration)": f"{full_res['brier']:.4f}",
        },
        {
            "Configuration": "Ablation Set (Applicant Financials Only)",
            "Test ROC-AUC": f"{abl_res['auc']:.4f}",
            "95% Bootstrap CI": f"[{abl_res['ci'][0]:.4f}, {abl_res['ci'][1]:.4f}]",
            "Brier Score (Calibration)": f"{abl_res['brier']:.4f}",
        },
    ]
)
st.table(audit_df)