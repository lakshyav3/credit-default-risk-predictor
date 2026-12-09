import unittest
from creditrisk.decision import evaluate_application


class TestDecisionLogic(unittest.TestCase):
    def test_decline_branches(self):
        # prob >= 0.50 always declines regardless of flags
        for prior in (True, False):
            for emp_missing in (True, False):
                self.assertEqual(evaluate_application(0.50, prior, emp_missing).tier, "DECLINE")
                self.assertEqual(evaluate_application(0.85, prior, emp_missing).tier, "DECLINE")

        # 0.35 <= prob < 0.50 with prior_default=True declines
        for emp_missing in (True, False):
            self.assertEqual(evaluate_application(0.35, True, emp_missing).tier, "DECLINE")
            self.assertEqual(evaluate_application(0.49, True, emp_missing).tier, "DECLINE")

    def test_manual_review_branches(self):
        # 0.35 <= prob < 0.50 with prior_default=False routes to MANUAL_REVIEW
        for emp_missing in (True, False):
            self.assertEqual(evaluate_application(0.35, False, emp_missing).tier, "MANUAL_REVIEW")

        # 0.20 <= prob < 0.35 routes to MANUAL_REVIEW for any flag combination
        for prior in (True, False):
            for emp_missing in (True, False):
                self.assertEqual(evaluate_application(0.20, prior, emp_missing).tier, "MANUAL_REVIEW")
                self.assertEqual(evaluate_application(0.34, prior, emp_missing).tier, "MANUAL_REVIEW")

        # Low prob (< 0.20) with either prior_default or missing employment routes to MANUAL_REVIEW
        self.assertEqual(evaluate_application(0.05, True, False).tier, "MANUAL_REVIEW")
        self.assertEqual(evaluate_application(0.05, False, True).tier, "MANUAL_REVIEW")
        self.assertEqual(evaluate_application(0.05, True, True).tier, "MANUAL_REVIEW")

    def test_approve_branch(self):
        res = evaluate_application(0.19, prior_default=False, emp_length_missing=False)
        self.assertEqual(res.tier, "APPROVE")

    def test_invalid_probability_raises(self):
        with self.assertRaises(ValueError):
            evaluate_application(-0.01, False, False)
        with self.assertRaises(ValueError):
            evaluate_application(1.01, False, False)


if __name__ == "__main__":
    unittest.main()