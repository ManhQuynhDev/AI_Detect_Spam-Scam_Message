import os
import sys
import unittest

import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from train_mnb import (
    ID_COLUMN,
    LABEL_COLUMN,
    TEXT_COLUMN,
    load_data,
    select_threshold_for_accuracy,
)


class ThresholdSelectionTests(unittest.TestCase):
    def test_selects_highest_accuracy_threshold_with_precision_constraint(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.9, 0.99])
        evidence_mask = np.array(
            [True, True, True, True, True, True, False]
        )

        result = select_threshold_for_accuracy(
            y_true,
            probabilities,
            evidence_mask,
            min_precision=0.9,
        )

        self.assertAlmostEqual(result["threshold"], 0.7)
        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertTrue(result["constraint_met"])
        self.assertAlmostEqual(result["coverage"], 6 / 7)

    def test_confirmed_manual_example_is_added_to_training_only(self):
        data = load_data()
        manual = data[data[ID_COLUMN] == "manual_00001"]

        self.assertEqual(len(manual), 1)
        self.assertEqual(
            manual.iloc[0][TEXT_COLUMN],
            "Chieu nay ban co ranh khong? Chung minh di ca phe nhe.",
        )
        self.assertEqual(manual.iloc[0][LABEL_COLUMN], 0)
        self.assertEqual(manual.iloc[0]["split"], "train")

    def test_daily_conversation_examples_are_added_as_ham(self):
        data = load_data()
        examples = [
            "Cuối tuần này con có về quê không để mẹ làm món thịt kho với mua ít hoa quả?",
            "Ông ơi gửi cho tôi xin file slide thuyết trình môn Hệ điều hành hôm qua với, tôi quên chưa tải về.",
            "Em ơi check lại giúp anh cái API đăng nhập nhé, bên frontend báo đang bị lỗi 401 khi gửi token.",
            "Alo bạn ơi mình đứng dưới sảnh tòa nhà rồi nhé, xuống lấy đơn đồ ăn giúp mình với.",
            "Ok nha, tầm 15 phút nữa mình tới nơi, đợi xíu.",
        ]

        manual = data[data[ID_COLUMN].astype(str).str.startswith("manual_")]
        self.assertEqual(len(manual), 21)
        for example in examples:
            row = manual[manual[TEXT_COLUMN] == example]
            self.assertEqual(len(row), 1)
            self.assertEqual(row.iloc[0][LABEL_COLUMN], 0)
            self.assertEqual(row.iloc[0]["split"], "train")


if __name__ == "__main__":
    unittest.main()
