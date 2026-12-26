
import argparse
import os
import json
import joblib
import numpy as np
import re
import sys

from text_normalization import normalize_vietnamese_text

try:
    from model_postprocessing import apply_risk_override
except ModuleNotFoundError:
    sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from model_postprocessing import apply_risk_override

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "output")

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "mnb_model.joblib"
)

VECTORIZER_PATH = os.path.join(
    OUTPUT_DIR,
    "tfidf_vectorizer.joblib"
)

CONFIG_PATH = os.path.join(
    OUTPUT_DIR,
    "model_config.json"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model():

    required_files = [
        MODEL_PATH,
        VECTORIZER_PATH,
        CONFIG_PATH
    ]

    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    model = joblib.load(MODEL_PATH)

    vectorizer = joblib.load(VECTORIZER_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    threshold = float(config["threshold"])
    positive_label = int(config["positive_label"])

    if positive_label not in model.classes_:
        raise ValueError(
            "Positive label is not available in the model."
        )

    return model, vectorizer, threshold, positive_label


# ==========================================
# PREDICT MESSAGE
# ==========================================

SPAM_KEYWORD_GROUPS = {
    "yeu cau truy cap lien ket": [
        "truy cap link", "truy cap duong link",
        "bam vao link", "nhan vao link",
        "dang nhap tai khoan", "xac minh tai khoan"
    ],
    "canh bao khoa tai khoan": [
        "tai khoan bi khoa", "tai khoan tam khoa",
        "tai khoan se khoa", "dong tai khoan"
    ],
    "yeu cau gui thong tin/OTP": [
        "ma otp", "nhap ma otp", "gui ma otp",
        "cung cap ma", "mat khau tai khoan", "ma xac minh"
    ],
    "thuong/phan thuong va uy don": [
        "trung thuong", "nhan qua", "qua tang mien phi",
        "nop phi nhan qua", "phi nhan qua", "hoan tien ngay",
        "trung giai", "trung giai nhat", "may man trung giai",
        "giai nhat", "tri an khach hang", "xe may sh",
        "lam thu tuc nhan giai", "lien he zalo"
    ],
    "co quan gia mao": [
        "co quan chuc nang", "cong an yeu cau",
        "ngan hang yeu cau", "xac minh danh tinh"
    ],
    "duong link/phien ban gia mao": [
        "vao link", "vao duong link", "kiem tra tai",
        "dang ky tai khoan", "kich hoat tai", "xac minh ngay",
        "bao mat tai khoan", "doi thiet bi", "nhan kich hoat"
    ],
    "xam pham tai khoan/tai san": [
        "tai khoan bi khoa", "tai khoan tam khoa",
        "tai khoan tam ngung", "mat tai san",
        "tai khoan cua ban bi", "dang nhap doi ma",
        "ro ri thong tin", "nghi ngo ro ri"
    ],
    "nho nop tien/phi": [
        "nop tien", "chuyen tien", "thanh toan phi",
        "phi giao thong", "phi ho so", "phi dang ky",
        "dat coc", "coc tien", "phi nhan"
    ],
    "no vay/phat hanh": [
        "khoan vay", "tra tien", "tien phat",
        "no vay", "xu ly viec", "vi pham",
        "khong tra no", "pham hanh chinh"
    ],
    "viec lam qua mang": [
        "viec lam tai nha", "viec online", "job online",
        "nhiem vu like", "lam viec ban thoi gian",
        "tuyen dung", "thu nhap", "luong cao",
        "nhan tien luong"
    ],
    "dau tu/tai chinh rui ro": [
        "nhom dau tu", "la 20", "lai suat",
        "cho vay", "vay tien", "khoan vay",
        "chung khoan", "loi nhuan cao"
    ],
    "het han uu dai/diem": [
        "diem sap het han", "uu dai sap het han",
        "ma khao het han", "hoan tien sap het han",
        "doi diem", "doi qua", "the khuyen mai"
    ],
}

HAM_KEYWORD_GROUPS = {
    "xac nhan giao dich hop le": [
        "giao dich thanh cong", "da nhan duoc",
        "cam on ban da su dung", "da chuyen thanh cong"
    ],
    "thong tin don hang": [
        "don hang cua ban", "da giao thanh cong",
        "don hang da giao", "dang giao den ban"
    ],
    "hoi han ca nhan": [
        "di ca phe", "gap ban", "ban co ranh",
        "chieu nay ban", "hom nay ban"
    ],
    "khong yeu cau hanh dong nguy co": [
        "khong chia se ma", "khong cung cap thong tin",
        "khong gui ma"
    ],
}


def find_keyword_indicators(message, keyword_groups):
    normalized = re.sub(
        r"\s+",
        " ",
        normalize_vietnamese_text(message).lower().strip()
    )
    found = []

    for indicator, keywords in keyword_groups.items():
        if any(
            re.search(
                rf"(?<!\w){re.escape(keyword)}(?!\w)",
                normalized
            )
            for keyword in keywords
        ):
            found.append(indicator)

    return found


def find_model_evidence(message_matrix, model, vectorizer, positive_label, limit=3):
    if len(model.classes_) != 2:
        return [], []

    positive_index = list(model.classes_).index(positive_label)
    ham_index = 1 - positive_index

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    row = message_matrix.tocsr()

    if row.nnz == 0:
        return [], []

    feature_ids = row.indices
    tfidf_values = row.data
    class_scores = model.feature_log_prob_
    score_difference = (
        class_scores[positive_index, feature_ids]
        - class_scores[ham_index, feature_ids]
    ) * tfidf_values

    ranked_positions = np.argsort(score_difference)
    positive_evidence = [
        feature_names[feature_ids[position]]
        for position in ranked_positions[-limit:][::-1]
        if score_difference[position] > 0
    ]
    negative_evidence = [
        feature_names[feature_ids[position]]
        for position in ranked_positions[:limit]
        if score_difference[position] < 0
    ]

    return positive_evidence[:limit], negative_evidence[:limit]


def has_phrase_evidence(message_matrix, vectorizer):
    matrix = message_matrix.tocsr()
    if matrix.nnz == 0:
        return np.zeros(matrix.shape[0], dtype=bool)

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    phrase_features = np.array(
        [len(feature_name.split()) >= 2 for feature_name in feature_names],
        dtype=bool,
    )
    if not phrase_features.any():
        return np.zeros(matrix.shape[0], dtype=bool)

    return np.asarray(
        matrix[:, phrase_features].getnnz(axis=1)
    ).reshape(-1) > 0


def predict_message(
    message,
    model,
    vectorizer,
    threshold,
    positive_label
):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    # Convert message to TF-IDF
    X = vectorizer.transform([message])

    # Get class probabilities
    probabilities = model.predict_proba(X)[0]

    positive_index = list(model.classes_).index(
        positive_label
    )

    spam_probability = float(
        probabilities[positive_index]
    )

    phrase_evidence = bool(has_phrase_evidence(X, vectorizer)[0])

    if not phrase_evidence:
        prediction = None
        result = "CHƯA ĐỦ CĂN CỨ"
        warning = (
            "Chưa tìm thấy cụm từ nhiều tiếng phù hợp để kết luận. "
            "Cần thêm ngữ cảnh của tin nhắn."
        )
    else:
        prediction = (
            positive_label
            if spam_probability >= threshold
            else 1 - positive_label
        )

    if prediction == positive_label:
        result = "SPAM/SCAM"
        warning = "CANH BAO: Tin nhan co dau hieu Spam/Scam"
    elif prediction is not None:
        result = "HAM"
        warning = "Tin nhan duoc phan loai la hop le"

    spam_indicators = find_keyword_indicators(
        message,
        SPAM_KEYWORD_GROUPS
    )
    ham_indicators = find_keyword_indicators(
        message,
        HAM_KEYWORD_GROUPS
    )

    spam_model_evidence, ham_model_evidence = find_model_evidence(
        X,
        model,
        vectorizer,
        positive_label
    )

    if prediction == positive_label:
        evidence = spam_model_evidence
        evidence_label = "Tu/cum tu nghi Spam/Scam"
    elif prediction is not None:
        evidence = ham_model_evidence
        evidence_label = "Tu/cum tu nghi Ham"
    else:
        evidence = []
        evidence_label = "Chua co cum tu du can cu"

    result = {
        "message": message,
        "prediction": result,
        "predicted_label": int(prediction) if prediction is not None else None,
        "spam_probability": round(spam_probability, 6),
        "threshold": round(threshold, 6),
        "evidence_sufficient": phrase_evidence,
        "warning": warning,
        "spam_indicators": spam_indicators,
        "ham_indicators": ham_indicators,
        "model_evidence": evidence,
        "model_evidence_label": evidence_label
    }
    label, calibrated_probability = apply_risk_override(
        message,
        result["predicted_label"],
        result["spam_probability"],
        result,
    )
    if calibrated_probability is not None:
        result["spam_probability"] = round(calibrated_probability, 6)
    return result


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Du doan tin nhan Spam/Scam bang Multinomial Naive Bayes"
    )
    parser.add_argument(
        "--text",
        "-t",
        type=str,
        help="Noi dung tin nhan can du doan"
    )
    args = parser.parse_args()

    print("=" * 55)
    print("AI SPAM/SCAM MESSAGE DETECTION")
    print("Multinomial Naive Bayes")
    print("=" * 55)

    model, vectorizer, threshold, positive_label = (
        load_model()
    )

    print("\nModel loaded successfully.")
    print("Threshold:", threshold)
    print("Vocabulary:", len(vectorizer.vocabulary_))

    if args.text is not None:
        try:
            result = predict_message(
                args.text,
                model,
                vectorizer,
                threshold,
                positive_label
            )
            print("\nKET QUA PHAN LOAI")
            print("-" * 40)
            print("Prediction:", result["prediction"])
            print(
                "Spam probability:",
                f'{result["spam_probability"]:.2%}'
            )
            print(
                "Threshold:",
                f'{result["threshold"]:.2%}'
            )
            print("Warning:", result["warning"])
            print(
                "Dau hieu Spam/Scam:",
                ", ".join(result["spam_indicators"])
                if result["spam_indicators"]
                else "Khong thay cum tu nguy co pho bien"
            )
            print(
                "Dau hieu Ham:",
                ", ".join(result["ham_indicators"])
                if result["ham_indicators"]
                else "Khong thay cum tu hop le pho bien"
            )
            print(
                result["model_evidence_label"] + ":",
                ", ".join(result["model_evidence"])
                if result["model_evidence"]
                else "Khong co tu/cum tu hoc duoc rieng le"
            )
        except ValueError as error:
            parser.error(str(error))
        return

    while True:

        print("\n" + "-" * 55)

        message = input(
            "Nhap noi dung tin nhan (exit de thoat): "
        )

        if message.strip().lower() == "exit":
            print("Ket thuc chuong trinh.")
            break

        try:

            result = predict_message(
                message,
                model,
                vectorizer,
                threshold,
                positive_label
            )

            print("\nKET QUA PHAN LOAI")
            print("-" * 40)

            print("Prediction:", result["prediction"])

            print(
                "Spam probability:",
                f'{result["spam_probability"]:.2%}'
            )

            print(
                "Threshold:",
                f'{result["threshold"]:.2%}'
            )

            print("Warning:", result["warning"])
            print(
                "Dau hieu Spam/Scam:",
                ", ".join(result["spam_indicators"])
                if result["spam_indicators"]
                else "Khong thay cum tu nguy co pho bien"
            )
            print(
                "Dau hieu Ham:",
                ", ".join(result["ham_indicators"])
                if result["ham_indicators"]
                else "Khong thay cum tu hop le pho bien"
            )
            print(
                result["model_evidence_label"] + ":",
                ", ".join(result["model_evidence"])
                if result["model_evidence"]
                else "Khong co tu/cum tu hoc duoc rieng le"
            )

        except Exception as e:

            print("Prediction error:", str(e))


if __name__ == "__main__":
    main()
