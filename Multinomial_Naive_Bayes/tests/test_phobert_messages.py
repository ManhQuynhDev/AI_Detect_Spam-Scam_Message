import os
import sys

import pandas as pd


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
PROJECT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, PROJECT_DIR)

from Phobert.predict_phobert import (
    get_word_tokenizer,
    load_model,
    predict_message,
)


OUTPUT_DIR = os.path.join(BASE_DIR, "output")

TEST_CASES = [
    {
        "id": "TEST_001",
        "category": "OTP",
        "message": "Ma OTP xac thuc giao dich cua ban la 123456. Vui long khong chia se ma nay cho bat ky ai.",
    },
    {
        "id": "TEST_002",
        "category": "Banking",
        "message": "Tai khoan cua ban vua nhan duoc 500000 VND. Cam on ban da su dung dich vu.",
    },
    {
        "id": "TEST_003",
        "category": "Fake Banking",
        "message": "Tai khoan cua ban se bi khoa. Truy cap http://example.com de xac minh thong tin ngay.",
    },
    {
        "id": "TEST_004",
        "category": "Account Lock",
        "message": "Tai khoan cua ban co dau hieu bat thuong. Vui long dang nhap vao duong link ben duoi de tranh bi khoa.",
    },
    {
        "id": "TEST_005",
        "category": "Prize Scam",
        "message": "Chuc mung ban da trung thuong 500000000 VND. Hay nop phi nhan qua ngay hom nay.",
    },
    {
        "id": "TEST_006",
        "category": "Suspicious URL",
        "message": "Nhan qua tang mien phi. Bam vao lien ket http://example.com va nhap thong tin ca nhan de nhan qua.",
    },
    {
        "id": "TEST_007",
        "category": "Advertisement",
        "message": "Khuyen mai lon! Giam gia 50% cho tat ca san pham trong hom nay. Lien he de duoc tu van.",
    },
    {
        "id": "TEST_008",
        "category": "Delivery",
        "message": "Don hang cua ban da duoc giao thanh cong. Cam on ban da mua sam.",
    },
    {
        "id": "TEST_009",
        "category": "Impersonation",
        "message": "Chung toi la co quan chuc nang. Ban can cung cap mat khau va ma OTP de xac minh danh tinh.",
    },
    {
        "id": "TEST_010",
        "category": "Personal",
        "message": "Chieu nay ban co ranh khong? Chung minh di ca phe nhe.",
    },
]


def main():
    model, tokenizer, threshold, positive_label, max_length, device = (
        load_model()
    )
    word_tokenize = get_word_tokenizer()
    results = []

    for case in TEST_CASES:
        prediction = predict_message(
            case["message"],
            model,
            tokenizer,
            threshold,
            positive_label,
            max_length,
            device,
            word_tokenize,
        )
        results.append(
            {
                "message_id": case["id"],
                "category": case["category"],
                "message": case["message"],
                "predicted_label": prediction["predicted_label"],
                "prediction": prediction["prediction"],
                "spam_probability": prediction["spam_probability"],
                "threshold": prediction["threshold"],
                "actual_label": None,
                "is_correct": None,
            }
        )
        print("\n" + "=" * 55)
        print("ID:", case["id"])
        print("Category:", case["category"])
        print("Prediction:", prediction["prediction"])
        print(
            "Spam probability:",
            f'{prediction["spam_probability"]:.2%}',
        )

    output_path = os.path.join(
        PROJECT_DIR,
        "Phobert",
        "output",
        "manual_test_results_phobert.csv",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print("\n" + "=" * 55)
    print("MANUAL PHOBERT TEST COMPLETED")
    print("Results saved:", output_path)


if __name__ == "__main__":
    main()
