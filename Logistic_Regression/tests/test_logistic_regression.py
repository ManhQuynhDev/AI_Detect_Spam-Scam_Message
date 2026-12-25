import os
import sys
import unittest


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from train_logistic_regression import (
    ID_COLUMN,
    LABEL_COLUMN,
    TEXT_COLUMN,
    load_data,
    load_model,
    predict_message,
)


PERSONAL_MESSAGE = (
    "Tối nay 7h qua quán cũ làm cốc trà chanh không mày? "
    "Tao mới lĩnh lương."
)
ARRIVAL_MESSAGE = "Ok nha, tầm 15 phút nữa mình tới nơi, đợi xíu."
ELECTRICITY_MESSAGE = (
    "EVNHANOI TB: Tien dien ky thang 11/2026 cua KH PD0100xxxx la "
    "425,600 VND. Vui long thanh toan truoc ngay 20/12/2026 qua ung "
    "dung ngan hang."
)


class LogisticRegressionHamMessageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.threshold, cls.positive_label = load_model()

    def test_examples_are_added_to_training_as_ham(self):
        data = load_data()
        manual = data[data[ID_COLUMN].astype(str).str.startswith("manual_")]

        for message in (
            PERSONAL_MESSAGE,
            ARRIVAL_MESSAGE,
            ELECTRICITY_MESSAGE,
        ):
            with self.subTest(message=message):
                row = manual[manual[TEXT_COLUMN] == message]
                self.assertEqual(len(row), 1)
                self.assertEqual(row.iloc[0][LABEL_COLUMN], 0)
                self.assertEqual(row.iloc[0]["split"], "train")

    def test_personal_chat_and_legitimate_bill_are_ham(self):
        messages = [
            PERSONAL_MESSAGE,
            ARRIVAL_MESSAGE,
            ELECTRICITY_MESSAGE,
            "Tối nay tan làm mình qua quán cũ uống trà chanh nhé, vừa nhận lương rồi.",
            "Ok nha, mình đang trên đường tới, đợi mình 10 phút nhé.",
            "EVNHANOI thông báo hóa đơn tiền điện tháng 11 là 425.600 đồng, hạn thanh toán ngày 20/12/2026.",
        ]

        for message in messages:
            with self.subTest(message=message):
                result = predict_message(
                    message,
                    self.pipeline,
                    self.threshold,
                    self.positive_label,
                )
                self.assertEqual(result["prediction"], "HAM")
                self.assertEqual(result["predicted_label"], 0)
                self.assertLess(result["spam_probability"], 0.35)


if __name__ == "__main__":
    unittest.main()
