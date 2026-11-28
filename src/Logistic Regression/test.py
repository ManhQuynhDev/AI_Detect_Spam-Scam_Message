import os
import sys

import joblib
import numpy as np

# Ensure UTF-8 output encoding for Vietnamese characters on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def find_model_dir():
    """Find the directory where the Logistic Regression model artifacts are exported."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "model"),
        os.path.join(script_dir, "..", "..", "model", "Logistic Regression"),
        os.path.join(script_dir, "..", "..", "model"),
        os.path.abspath(os.path.join("src", "Logistic Regression", "model")),
        os.path.abspath(os.path.join("model", "Logistic Regression")),
        os.path.abspath("model"),
    ]
    for path in candidates:
        if os.path.isdir(path) and (
            os.path.exists(os.path.join(path, "pipeline.joblib"))
            or os.path.exists(os.path.join(path, "model.joblib"))
        ):
            return path
    return None


def load_model():
    """Load exported model pipeline or individual model and vectorizer."""
    model_dir = find_model_dir()
    if not model_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        expected_dir = os.path.join(script_dir, "model")
        raise FileNotFoundError(
            f"Could not locate exported model files in '{expected_dir}'. "
            "Please run 'src/Logistic Regression/main.py' first to train and export the model."
        )

    pipeline_path = os.path.join(model_dir, "pipeline.joblib")
    if os.path.exists(pipeline_path):
        print(f"Loading pipeline from: {pipeline_path}")
        return joblib.load(pipeline_path)

    # Fallback to model + vectorizer
    model_path = os.path.join(model_dir, "model.joblib")
    vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")
    print(f"Loading model from: {model_path}")
    print(f"Loading vectorizer from: {vectorizer_path}")
    from sklearn.pipeline import Pipeline

    model = joblib.load(model_path)
    vec = joblib.load(vectorizer_path)
    return Pipeline([("vectorizer", vec), ("classifier", model)])


def compute_shap_contributions(pipeline, texts, top_k=5):
    """Compute SHAP contribution scores for words/n-grams present in each text sample.

    Uses shap.LinearExplainer on the TF-IDF feature space of Logistic
    Regression.
    """
    try:
        import scipy.sparse
        import shap
    except ImportError:
        print("[Warning] 'shap' or 'scipy' is not installed. Skipping word contribution analysis.")
        return None

    if hasattr(pipeline, "named_steps"):
        vec = pipeline.named_steps.get("vectorizer")
        model = pipeline.named_steps.get("classifier")
    else:
        vec = pipeline[0]
        model = pipeline[1]

    if not vec or not model or not hasattr(vec, "get_feature_names_out"):
        return None

    feature_names = vec.get_feature_names_out()
    X_vec = vec.transform(texts)

    # Initialize SHAP LinearExplainer with a sparse zero baseline (absence of words)
    masker = shap.maskers.Independent(data=scipy.sparse.csr_matrix((1, len(feature_names))))
    explainer = shap.LinearExplainer(model, masker=masker)
    shap_vals = explainer(X_vec).values

    explanations = []
    for i in range(len(texts)):
        row = X_vec[i].toarray()[0]
        present_indices = np.where(row > 0)[0]

        if len(present_indices) == 0:
            explanations.append({
                "spam_keywords": [],
                "ham_keywords": [],
            })
            continue

        words = feature_names[present_indices]
        scores = shap_vals[i, present_indices]

        # Words with positive score push model towards SPAM (Class 1)
        spam_pairs = [
            (words[j], float(scores[j]))
            for j in range(len(words))
            if scores[j] > 0
        ]
        spam_pairs.sort(key=lambda x: x[1], reverse=True)

        # Words with negative score push model towards HAM (Class 0)
        ham_pairs = [
            (words[j], float(scores[j]))
            for j in range(len(words))
            if scores[j] < 0
        ]
        ham_pairs.sort(key=lambda x: x[1])

        explanations.append({
            "spam_keywords": spam_pairs[:top_k],
            "ham_keywords": ham_pairs[:top_k],
        })

    return explanations


def explain_message(message_text, pipeline=None, top_k=5):
    """Convenience helper to explain a single message with SHAP word contributions."""
    if pipeline is None:
        pipeline = load_model()

    prob = pipeline.predict_proba([message_text])[0]
    pred = pipeline.predict([message_text])[0]
    exps = compute_shap_contributions(pipeline, [message_text], top_k=top_k)
    exp = exps[0] if exps else {"spam_keywords": [], "ham_keywords": []}
    return {
        "prediction": int(pred),
        "label": "SPAM / SCAM" if pred == 1 else "HAM (Legitimate)",
        "spam_probability": float(prob[1]),
        "ham_probability": float(prob[0]),
        "spam_keywords": exp["spam_keywords"],
        "ham_keywords": exp["ham_keywords"],
    }


def run_tests():
    pipeline = load_model()

    # Array of sample test messages (Legitimate / Ham and Scam / Spam)
    sample_messages = [
        # --- Phishing / Scam Messages ---
        {
            "category": "Expected SPAM",
            "text": "Chúc mừng bạn đã trúng thưởng xe máy SH 150i và 100 triệu đồng trong chương trình tri ân khách hàng. Nhấp vào link http://trian-sh.vip để nhận quà ngay.",
        },
        {
            "category": "Expected SPAM",
            "text": "Vietcombank canh bao: Tai khoan cua ban co giao dich bat thuong 20,000,000 VND. Vui long dang nhap https://vcb-digibank-secure.com de huy giao dich.",
        },
        {
            "category": "Expected SPAM",
            "text": "Tuyển CTV xử lý đơn hàng Shopee tại nhà. Thu nhập 500k-1tr/ngày, không cần vốn, nhận lương theo ngày. Liên hệ Zalo: [PHONE].",
        },
        {
            "category": "Expected SPAM",
            "text": "Cuc Canh Sat Giao Thong: Bien so xe cua ban bi phat nguoi vi pham toc do. Dong phat tai http://csgt-phatnguoi.gov-vn.info truoc ngay mai.",
        },
        {
            "category": "Expected SPAM",
            "text": "Goi vay tieu dung nhanh khong can chung minh thu nhap, giai ngan trong 15 phut lai suat 0%. Nhan tin theo cu phap VAY gui [PHONE].",
        },
        {
            "category": "Expected HAM",
            "text": "Chúc mừng bạn đã trúng 100 triệu vui lòng nhập thông tin cá nhân",
        },
        # --- Legitimate / Ham Messages ---
        {
            "category": "Expected HAM",
            "text": "Chiều nay tan học nhóm mình đi uống trà sữa và làm bài tập lớn môn TTNT không các cậu?",
        },
        {
            "category": "Expected HAM",
            "text": "Mẹ ơi tối nay con tăng ca về muộn khoảng 8h, mẹ và cả nhà cứ ăn cơm trước nhé.",
        },
        {
            "category": "Expected HAM",
            "text": "Mã OTP xác thực giao dịch chuyển tiền của quý khách là 849201. Mã có hiệu lực trong 2 phút. Tuyệt đối không chia sẻ mã này cho bất kỳ ai.",
        },
        {
            "category": "Expected HAM",
            "text": "Chào anh Tuấn, em gửi anh slide báo cáo tiến độ đồ án tuần này qua email rồi nhé, anh xem giúp em.",
        },
        {
            "category": "Expected HAM",
            "text": "Bác ơi tí về nhớ mua giúp cháu bịch bột giặt với chai dầu ăn nhé, cháu cảm ơn bác nhiều.",
        },
    ]

    texts = [sample["text"] for sample in sample_messages]
    predictions = pipeline.predict(texts)
    probabilities = pipeline.predict_proba(texts)

    # Calculate SHAP contribution scores
    shap_explanations = compute_shap_contributions(pipeline, texts, top_k=5)

    print("\n" + "=" * 120)
    print(
        f"{'#':<3} | {'EXPECTED':<14} | {'PREDICTION':<18} | {'SPAM PROB':<10} | {'TOP SHAP KEYWORDS':<32} | {'MESSAGE CONTENT'}"
    )
    print("=" * 120)

    for idx, (sample, pred, prob) in enumerate(
        zip(sample_messages, predictions, probabilities), start=1
    ):
        label = "SPAM / SCAM" if pred == 1 else "HAM (Legitimate)"
        spam_prob = prob[1] * 100
        category = sample["category"]

        # Format top keywords for table summary
        kw_summary = ""
        if shap_explanations:
            exp = shap_explanations[idx - 1]
            if pred == 1 and exp["spam_keywords"]:
                kw_summary = ", ".join([f"{w} (+{s:.2f})" for w, s in exp["spam_keywords"][:2]])
            elif pred == 0 and exp["ham_keywords"]:
                kw_summary = ", ".join([f"{w} ({s:.2f})" for w, s in exp["ham_keywords"][:2]])
            elif exp["spam_keywords"]:
                kw_summary = ", ".join([f"{w} (+{s:.2f})" for w, s in exp["spam_keywords"][:2]])

        if len(kw_summary) > 30:
            kw_summary = kw_summary[:27] + "..."

        # Truncate text for table overview
        preview_text = (
            sample["text"] if len(sample["text"]) <= 36 else sample["text"][:33] + "..."
        )
        print(
            f"{idx:<3} | {category:<14} | {label:<18} | {spam_prob:>6.2f}%    | {kw_summary:<32} | {preview_text}"
        )

    print("=" * 120)

    # Detailed Cards with SHAP Analysis
    print("\n" + "=" * 60)
    print("      DETAILED TEST RESULTS & SHAP WORD CONTRIBUTIONS      ")
    print("=" * 60)

    for idx, (sample, pred, prob) in enumerate(
        zip(sample_messages, predictions, probabilities), start=1
    ):
        status = "SPAM / SCAM" if pred == 1 else "HAM (Legitimate)"
        spam_prob = prob[1] * 100
        ham_prob = prob[0] * 100

        print(f"\n[Test #{idx}] ({sample['category']})")
        print(f'Message : "{sample["text"]}"')
        print(f"Result  : {status}")
        print(
            f"Scores  : Ham Probability = {ham_prob:.2f}% | Spam Probability = {spam_prob:.2f}%"
        )

        if shap_explanations:
            exp = shap_explanations[idx - 1]
            spam_kw = exp.get("spam_keywords", [])
            ham_kw = exp.get("ham_keywords", [])

            print("SHAP Word Contribution (Feature Impact):")
            if spam_kw:
                spam_str = ", ".join([f"'{w}' (+{s:.4f})" for w, s in spam_kw])
                print(f"  ▲ Pushing to SPAM (+): {spam_str}")
            else:
                print("  ▲ Pushing to SPAM (+): (No significant positive keywords)")

            if ham_kw:
                ham_str = ", ".join([f"'{w}' ({s:.4f})" for w, s in ham_kw])
                print(f"  ▼ Pushing to HAM  (-): {ham_str}")
            else:
                print("  ▼ Pushing to HAM  (-): (No significant negative keywords)")


if __name__ == "__main__":
    run_tests()
