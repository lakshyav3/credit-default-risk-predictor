# credit-default-risk-predictor

An end-to-end machine learning and deterministic decision system that predicts borrower default risk, audits feature leakage and bias, and routes loan applications into clear decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).

Built from scratch in Python (`NumPy`, `Pandas`, `Streamlit`) with zero black-box ML libraries in the core training and evaluation pipeline.

## What It Does
* **Predicts Default Probability:** Trains an L2-regularized Logistic Regression model from scratch using mini-batch Stochastic Gradient Descent (SGD) across 32,500+ historical loan records.
* **Prevents Data Leakage:** Fits imputation medians, one-hot encoders, and feature scalers strictly on the training split before transforming validation and test data.
* **Audits Fairness & Bias:** Includes a toggle (`use_lender_features`) to hide lender-assigned loan grades and interest rates, comparing model performance using objective applicant finances alone.
* **Explains Decisions:** Calculates each feature's log-odds impact to highlight the top 3 drivers behind every applicant's risk score.
* **Routes Applications Deterministically:** Maps predicted risk probabilities and applicant flags into auditable decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).

## Dataset Parameters

The model is trained on `credit_risk_dataset.csv` (~32,500 consumer loan records), using 11 input features to predict `loan_status`:

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `person_age` | Numeric | Applicant's age in years (filtered to valid range $\le 100$). |
| `person_income` | Numeric | Applicant's gross annual income in dollars. |
| `person_home_ownership` | Categorical | Applicant's current housing status (`RENT`, `OWN`, `MORTGAGE`, `OTHER`). |
| `person_emp_length` | Numeric | Total years of employment (missing values imputed using training-set median). |
| `loan_intent` | Categorical | Stated purpose of the loan (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`). |
| `loan_amnt` | Numeric | Requested loan principal amount in dollars. |
| `loan_percent_income` | Numeric | Debt-to-income ratio for the requested loan (`loan_amnt / person_income`). |
| `cb_person_default_on_file` | Binary (`Y`/`N`) | Whether the applicant has a historical default recorded on their credit bureau file. |
| `cb_person_cred_hist_length` | Numeric | Length of the applicant's credit history in years. |
| `loan_grade` *(Lender)* | Ordinal (`A`–`G`) | Risk grade assigned by the lender (`A` = lowest risk, `G` = highest risk). Toggled off during bias/leakage ablation. |
| `loan_int_rate` *(Lender)* | Numeric | Annual interest rate (%) assigned to the loan. Toggled off during bias/leakage ablation. |
| `loan_status` *(Target)* | Binary (`0`/`1`) | Ground-truth outcome: `0` = loan repaid in full, `1` = borrower defaulted. |
