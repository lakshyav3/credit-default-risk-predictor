# credit-default-risk-predictor

An end-to-end machine learning and deterministic decision system that predicts borrower default risk, audits feature leakage and bias, and routes loan applications into clear decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).

Built from scratch in Python (`NumPy`, `Pandas`, `Streamlit`) with zero black-box ML libraries in the core training and evaluation pipeline.

## What It Does
* **Predicts Default Probability:** Trains an L2-regularized Logistic Regression model from scratch using mini-batch Stochastic Gradient Descent (SGD) across 32,500+ historical loan records.
* **Prevents Data Leakage:** Fits imputation medians, one-hot encoders, and feature scalers strictly on the training split before transforming validation and test data.
* **Audits Fairness & Bias:** Includes a toggle (`use_lender_features`) to hide lender-assigned loan grades and interest rates, comparing model performance using objective applicant finances alone.
* **Explains Decisions:** Calculates each feature's log-odds impact to highlight the top 3 drivers behind every applicant's risk score.
* **Routes Applications Deterministically:** Maps predicted risk probabilities and applicant flags into auditable decision tiers (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`).

## App Input Guide (How to Use the Dashboard)

When using the interactive Streamlit app, enter an applicant's details in the left sidebar to see their predicted default risk and automated loan decision:

### Governance Toggle
* **Include Lender Features (Grade & Interest Rate):**
  * **ON (Default):** Uses both the applicant's personal finances and the bank's pre-assigned loan grade/interest rate.
  * **OFF:** Hides the bank's loan grade and interest rate so you can test how fairly the model scores an applicant using only their personal financial facts.

### Applicant Profile Inputs
* **Age:** The applicant's age in years (`18`–`80`).
* **Annual Income ($):** Total yearly income before taxes. Together with the loan amount, the app automatically calculates how much of their income goes toward the loan.
* **Home Ownership:** Current living situation:
  * `RENT`: Renting an apartment or house.
  * `MORTGAGE`: Currently paying off an existing home mortgage.
  * `OWN`: Owns their home outright with no mortgage.
  * `OTHER`: Living with family or other arrangement.
* **Employment Length Unverified / Missing:** Check this box if the applicant's work history is unknown or unverified (this automatically triggers a manual review for safety).
* **Employment Length (Years):** How many years the applicant has been employed (capped automatically based on their age).
* **Loan Intent:** The reason for borrowing the money (`EDUCATION`, `MEDICAL`, `VENTURE` for small business, `PERSONAL`, `DEBTCONSOLIDATION`, or `HOMEIMPROVEMENT`).
* **Loan Amount ($):** How much money the applicant is asking to borrow (`$500`–`$50,000`).
* **Prior Default on File:** Select `Y` (Yes) if the applicant has ever failed to pay back a past loan on their credit report, or `N` (No) if they have a clean record.
* **Credit History Length (Years):** How long the applicant has had active credit accounts or a credit file (`1`–`30` years).

### Lender-Assigned Fields *(Active when the top toggle is ON)*
* **Loan Grade (`A`–`G`):** The lender's internal risk rating (`A` = lowest risk / strongest profile, `G` = highest risk).
* **Interest Rate (%):** The annual interest rate assigned to the loan (`5.0%`–`25.0%`).ed_hist_length` | Numeric | Length of the applicant's credit history in years. |
| `loan_grade` *(Lender)* | Ordinal (`A`–`G`) | Risk grade assigned by the lender (`A` = lowest risk, `G` = highest risk). Toggled off during bias/leakage ablation. |
| `loan_int_rate` *(Lender)* | Numeric | Annual interest rate (%) assigned to the loan. Toggled off during bias/leakage ablation. |
| `loan_status` *(Target)* | Binary (`0`/`1`) | Ground-truth outcome: `0` = loan repaid in full, `1` = borrower defaulted. |
