import json
import argparse
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
TEST_CSV = PROJECT_DIR / "tests" / "model_comparison_test.csv"
OUTPUT_DIR = PROJECT_DIR / "tests" / "app_verification_output"
API_URL = "http://127.0.0.1:8080/api/predict"

MODELS = (
    ("mnb", "Multinomial_Naive_Bayes"),
    ("logistic_regression", "Logistic_Regression"),
    ("linear_svm", "Linear_SVM"),
    ("tfidf_mlp", "Multilayer_Perceptron"),
    ("random_forest", "Random_Forest"),
    ("lstm", "LSTM"),
    ("bilstm", "BiLSTM"),
    ("cnn_1d", "CNN_1D"),
    ("phobert", "PhoBERT"),
    ("phobert_mlp", "PhoBERT_MLP"),
)


def predict(message, model, api_url):
    payload = json.dumps(
        {"message": message, "model": model},
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=TEST_CSV,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    parser.add_argument(
        "--api-url",
        default=API_URL,
    )
    args = parser.parse_args()
    test_frame = pd.read_csv(args.input)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed = test_frame.copy()
    summary = []

    for model_id, model_name in MODELS:
        predicted = []
        probabilities = []
        predictions = []
        errors = []

        print(f"Testing {model_name}...")
        for _, row in test_frame.iterrows():
            try:
                result = predict(
                    str(row["text"]),
                    model_id,
                    args.api_url,
                )
                label = result.get("predicted_label")
                predicted.append(None if label is None else int(label))
                probabilities.append(result.get("spam_probability"))
                predictions.append(result.get("prediction", ""))
            except Exception as error:
                errors.append(
                    {
                        "id": int(row["id"]),
                        "message": str(row["text"]),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                predicted.append(None)
                probabilities.append(None)
                predictions.append("ERROR")

        valid = [
            index
            for index, label in enumerate(predicted)
            if label is not None
        ]
        y_true = test_frame.iloc[valid]["expected_binary"].astype(int).tolist()
        y_pred = [predicted[index] for index in valid]

        metrics = {
            "model": model_name,
            "evaluated_samples": len(valid),
            "unclassified_samples": len(predicted) - len(valid),
            "errors": len(errors),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "precision_spam_scam": float(
                precision_score(y_true, y_pred, pos_label=1, zero_division=0)
            ),
            "recall_spam_scam": float(
                recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            ),
            "f1_spam_scam": float(
                f1_score(y_true, y_pred, pos_label=1, zero_division=0)
            ),
        }
        if y_true:
            tn, fp, fn, tp = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1],
            ).ravel()
            metrics.update(
                {
                    "true_negative_ham": int(tn),
                    "false_positive_ham_as_spam_scam": int(fp),
                    "false_negative_spam_scam_as_ham": int(fn),
                    "true_positive_spam_scam": int(tp),
                }
            )
        summary.append(metrics)
        detailed[f"{model_name}_predicted_binary"] = predicted
        detailed[f"{model_name}_spam_probability"] = probabilities
        detailed[f"{model_name}_prediction"] = predictions

        if errors:
            with (
                output_dir / f"{model_name}_errors.json"
            ).open("w", encoding="utf-8") as file:
                json.dump(errors, file, ensure_ascii=False, indent=2)

    summary_frame = pd.DataFrame(summary).sort_values(
        ["accuracy", "f1_spam_scam"],
        ascending=False,
    )
    summary_frame.to_csv(
        output_dir / "app_model_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    detailed.to_csv(
        output_dir / "app_model_comparison_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (output_dir / "app_model_comparison_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(summary_frame.to_string(index=False))
    print(f"Reports: {output_dir}")


if __name__ == "__main__":
    main()
