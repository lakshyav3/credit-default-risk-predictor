# credit-default-risk-predictor

An end-to-end machine learning and deterministic decision system that predicts borrower default risk, audits feature leakage and bias, and routes loan applications into clear decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).

Built from scratch in Python (`NumPy`, `Pandas`, `Streamlit`) with zero black-box ML libraries in the core training and evaluation pipeline.

## What It Does
* **Predicts Default Probability:** Trains an L2-regularized Logistic Regression model from scratch using mini-batch Stochastic Gradient Descent (SGD) across 32,500+ historical loan records.
* **Prevents Data Leakage:** Fits imputation medians, one-hot encoders, and feature scalers strictly on the training split before transforming validation and test data.
* **Audits Fairness & Bias:** Includes a toggle (`use_lender_features`) to hide lender-assigned loan grades and interest rates, comparing model performance using objective applicant finances alone.
* **Explains Decisions:** Calculates each feature's log-odds impact to highlight the top 3 drivers behind every applicant's risk score.
* **Routes Applications Deterministically:** Maps predicted risk probabilities and applicant flags into auditable decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).
