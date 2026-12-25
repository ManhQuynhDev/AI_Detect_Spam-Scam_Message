import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from Random_Forest.perdict_train_random_forest import (
    extract_numeric_features,
    predict_message,
)


PRIZE_CLAIM = (
    "CHUC MUNG! So dien thoai cua ban da trung giai Nhat tri gia "
    "50.000.000d tu chuong trinh Tri An Khach Hang. Nhan thuong tai: "
    "bit.ly/nhan-qua-2026"
)
LEGITIMATE_PROMOTION = (
    "Chuong trinh khuyen mai cua VNPT: Quy khach co co hoi trung giai. "
    "Soan 30NAM gui 888 de tham gia; chi tiet tai https://vnpt.vn."
)


class FixedProbabilityModel:
    classes_ = (0, 1)

    def predict_proba(self, features):
        return np.array([[0.7, 0.3]])


class PrizeScamDetectionTests(unittest.TestCase):
    def predict(self, message):
        with patch(
            "Random_Forest.perdict_train_random_forest.prepare_features",
            return_value=None,
        ):
            return predict_message(
                message,
                FixedProbabilityModel(),
                None,
                None,
                [],
                {"positive_label": 1, "threshold": 0.382092},
                None,
                128,
            )

    def test_bare_shortened_domain_is_detected_as_url(self):
        self.assertEqual(extract_numeric_features(PRIZE_CLAIM)["has_url"], 1)

    def test_prize_claim_with_reward_link_overrides_ham_prediction(self):
        result = self.predict(PRIZE_CLAIM)

        self.assertEqual(result["prediction"], "SPAM/SCAM")
        self.assertEqual(result["predicted_label"], 1)
        self.assertTrue(result["rule_based_override"])
        self.assertEqual(result["spam_probability"], 0.3)

    def test_deposit_to_claim_prize_overrides_ham_prediction(self):
        message = PRIZE_CLAIM + ". Vui long nop tien coc de nhan thuong."

        result = self.predict(message)

        self.assertEqual(result["prediction"], "SPAM/SCAM")
        self.assertTrue(result["rule_based_override"])

    def test_campaign_invitation_is_not_overridden(self):
        result = self.predict(LEGITIMATE_PROMOTION)

        self.assertEqual(result["prediction"], "HAM")
        self.assertFalse(result["rule_based_override"])


if __name__ == "__main__":
    unittest.main()
