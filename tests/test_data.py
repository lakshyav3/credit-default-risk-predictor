import unittest
import numpy as np
import pandas as pd
from creditrisk.data import Preprocessor, clean, stratified_split


def _make_sample_df(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ages = rng.integers(20, 65, size=n)
    emp = np.minimum(rng.integers(0, 20, size=n), ages - 14).astype(float)
    emp[0] = np.nan
    rates = rng.uniform(5.0, 20.0, size=n)
    rates[1] = np.nan
    return pd.DataFrame(
        {
            "person_age": ages,
            "person_income": rng.integers(25000, 150000, size=n),
            "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], size=n),
            "person_emp_length": emp,
            "loan_intent": rng.choice(["EDUCATION", "MEDICAL", "PERSONAL"], size=n),
            "loan_grade": rng.choice(list("ABCDEFG"), size=n),
            "loan_amnt": rng.integers(1000, 35000, size=n),
            "loan_int_rate": rates,
            "loan_percent_income": rng.uniform(0.05, 0.5, size=n),
            "cb_person_default_on_file": rng.choice(["Y", "N"], size=n),
            "cb_person_cred_hist_length": rng.integers(2, 20, size=n),
            "loan_status": rng.choice([0, 1], p=[0.78, 0.22], size=n),
        }
    )


class TestDataPipeline(unittest.TestCase):
    def test_clean_removes_duplicates_and_impossible_rows(self):
        df = _make_sample_df(20)
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        df.loc[1, "person_age"] = 125
        df.loc[2, "person_age"] = 22
        df.loc[2, "person_emp_length"] = 15

        cleaned = clean(df)
        self.assertEqual(len(cleaned), 18)
        self.assertTrue(cleaned["person_emp_length"].isna().any())

    def test_stratified_split_invariants(self):
        y = np.array([0] * 80 + [1] * 20)
        tr, va, te = stratified_split(y, fractions=(0.7, 0.15, 0.15), seed=42)

        all_idx = np.concatenate([tr, va, te])
        self.assertEqual(len(all_idx), len(y))
        self.assertEqual(len(np.unique(all_idx)), len(y))
        self.assertAlmostEqual(y[tr].mean(), 0.20, places=2)
        self.assertAlmostEqual(y[va].mean(), 0.20, places=2)
        self.assertAlmostEqual(y[te].mean(), 0.20, places=2)

    def test_preprocessor_no_leakage_and_ablation(self):
        df = _make_sample_df(80)
        train_df, test_df = df.iloc[:60].copy(), df.iloc[60:].copy()

        prep_full = Preprocessor(use_lender_features=True).fit(train_df)
        X_train = prep_full.transform(train_df)
        X_test = prep_full.transform(test_df)

        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertFalse(np.isnan(X_test).any())

        test_extreme = test_df.copy()
        test_extreme["person_income"] = 1e9
        _ = prep_full.transform(test_extreme)
        self.assertTrue(np.allclose(prep_full.transform(test_df), X_test))

        prep_ablate = Preprocessor(use_lender_features=False).fit(train_df)
        self.assertNotIn("grade_ordinal", prep_ablate.feature_names_)
        self.assertNotIn("loan_int_rate", prep_ablate.feature_names_)
        self.assertEqual(prep_ablate.transform(test_df).shape[1], X_test.shape[1] - 3)


if __name__ == "__main__":
    unittest.main()