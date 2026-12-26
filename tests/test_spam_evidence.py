import unittest

from model_postprocessing import apply_risk_override, ensure_spam_evidence


class SpamEvidenceTests(unittest.TestCase):
    def test_legitimate_money_received_message_is_ham(self):
        message = (
            "Tai khoan cua ban da nhan duoc 500000 VND. "
            "Cam on ban da su dung dich vu."
        )
        result = {
            "predicted_label": 1,
            "prediction": "SPAM/SCAM",
            "spam_indicators": [],
            "model_evidence": [],
        }

        label, probability = apply_risk_override(
            message,
            1,
            0.273238,
            result,
        )

        self.assertEqual(label, 0)
        self.assertEqual(result["prediction"], "HAM")
        self.assertEqual(probability, 0.05)
        self.assertEqual(result["spam_indicators"], [])
        self.assertEqual(result["model_evidence"], [])

    def test_spam_result_always_contains_indicators_and_model_evidence(self):
        message = (
            "Tai khoan cua ban da bi khoa. "
            "Lien he Zalo va dang nhap de xac minh ngay."
        )
        result = {
            "predicted_label": 1,
            "prediction": "SPAM/SCAM",
            "spam_indicators": [],
            "model_evidence": [],
        }

        label, _ = apply_risk_override(
            message,
            0,
            0.2,
            result,
        )

        self.assertEqual(label, 1)
        self.assertEqual(result["prediction"], "SPAM/SCAM")
        self.assertTrue(result["spam_indicators"])
        self.assertTrue(result["model_evidence"])

    def test_ham_override_does_not_add_spam_evidence(self):
        message = "Giao dich thanh cong. Cam on ban da su dung dich vu."
        result = {
            "predicted_label": 1,
            "prediction": "SPAM/SCAM",
            "spam_indicators": [],
            "model_evidence": [],
        }

        label, probability = apply_risk_override(
            message,
            1,
            0.95,
            result,
        )

        self.assertEqual(label, 0)
        self.assertEqual(result["prediction"], "HAM")
        self.assertEqual(result["spam_indicators"], [])
        self.assertEqual(result["model_evidence"], [])


if __name__ == "__main__":
    unittest.main()
