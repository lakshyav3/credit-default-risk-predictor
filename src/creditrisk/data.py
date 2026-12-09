"""Data loading, cleaning, splitting and preprocessing.

Design rule: anything *learned from data* (medians, means, std devs, categories)
is fit on the TRAINING split only, then applied unchanged to validation/test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TARGET = "loan_status"
GRADES = list("ABCDEFG")
CATEGORICAL = ["person_home_ownership", "loan_intent"]
LENDER_ASSIGNED = ["loan_grade", "loan_int_rate"]
MIN_WORKING_AGE = 14


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning that needs no learned statistics (safe before splitting)."""
    df = df.drop_duplicates().copy()
    df = df[df["person_age"].between(18, 100)]
    impossible_emp = df["person_emp_length"] > (df["person_age"] - MIN_WORKING_AGE)
    df = df[~impossible_emp]
    return df.reset_index(drop=True)


def stratified_split(
    y: np.ndarray, fractions=(0.7, 0.15, 0.15), seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return index arrays (train, val, test) preserving the class ratio in each."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    parts: list[list[int]] = [[], [], []]
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n_train = int(round(fractions[0] * len(idx)))
        n_val = int(round(fractions[1] * len(idx)))
        parts[0] += idx[:n_train].tolist()
        parts[1] += idx[n_train : n_train + n_val].tolist()
        parts[2] += idx[n_train + n_val :].tolist()
    train, val, test = (rng.permutation(np.array(p)) for p in parts)
    return train, val, test


@dataclass
class Preprocessor:
    """Fit on train, transform anything. Produces a standardized numeric matrix."""

    use_lender_features: bool = True
    emp_median_: float = 0.0
    rate_median_by_grade_: dict = field(default_factory=dict)
    rate_median_all_: float = 0.0
    categories_: dict = field(default_factory=dict)
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    feature_names_: list = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.emp_median_ = float(df["person_emp_length"].median())
        self.rate_median_all_ = float(df["loan_int_rate"].median())
        self.rate_median_by_grade_ = (
            df.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        )
        self.categories_ = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        raw, names = self._build(df)
        self.mean_ = raw.mean(axis=0)
        self.std_ = raw.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Preprocessor must be fit before transform")
        raw, _ = self._build(df)
        return (raw - self.mean_) / self.std_

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def _build(self, df: pd.DataFrame) -> tuple[np.ndarray, list]:
        cols: dict[str, np.ndarray] = {}
        emp = df["person_emp_length"]
        cols["emp_length_missing"] = emp.isna().astype(float).to_numpy()
        cols["person_emp_length"] = emp.fillna(self.emp_median_).to_numpy(float)
        cols["person_age"] = df["person_age"].to_numpy(float)
        cols["log_income"] = np.log1p(df["person_income"].to_numpy(float))
        cols["log_loan_amnt"] = np.log1p(df["loan_amnt"].to_numpy(float))
        cols["loan_percent_income"] = df["loan_percent_income"].to_numpy(float)
        cols["cb_person_cred_hist_length"] = df["cb_person_cred_hist_length"].to_numpy(float)
        cols["prior_default"] = (df["cb_person_default_on_file"] == "Y").to_numpy(float)

        for c in CATEGORICAL:
            for level in self.categories_[c][1:]:
                cols[f"{c}={level}"] = (df[c] == level).to_numpy(float)

        if self.use_lender_features:
            cols["grade_ordinal"] = df["loan_grade"].map(GRADES.index).to_numpy(float)
            fallback = df["loan_grade"].map(self.rate_median_by_grade_).fillna(
                self.rate_median_all_
            )
            cols["rate_missing"] = df["loan_int_rate"].isna().astype(float).to_numpy()
            cols["loan_int_rate"] = df["loan_int_rate"].fillna(fallback).to_numpy(float)

        names = list(cols)
        return np.column_stack([cols[n] for n in names]), names