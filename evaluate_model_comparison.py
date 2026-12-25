import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_DIR = Path(__file__).resolve().parent
TEST_CSV = PROJECT_DIR / "tests" / "model_comparison_test.csv"
OUTPUT_DIR = PROJECT_DIR / "tests" / "model_comparison_output"
sys.path.insert(0, str(PROJECT_DIR))


def probability_from_result(result):
    for key in ("spam_probability", "probability", "score"):
        value = result.get(key)
        if value is not None:
            return float(value)
    if "decision_score" in result:
        return float(result["decision_score"])
    return None


def add_model_scores(frames, model_name, scores):
    frames[model_name] = frames[model_name].copy()
    frames[model_name][f"{model_name}_predicted_binary"] = scores["predicted"]
    frames[model_name][f"{model_name}_probability"] = scores["probability"]
    frames[model_name][f"{model_name}_prediction"] = scores["prediction"]


def evaluate_model(model_name, test_frame, predict_fn):
    predicted = []
    probabilities = []
    prediction_labels = []
    errors = []

    for row_index, row in test_frame.iterrows():
        try:
            result = predict_fn(str(row["text"]))
            raw_predicted_label = result.get("predicted_label")
            predicted_label = (
                int(raw_predicted_label)
                if raw_predicted_label is not None
                else None
            )
            predicted.append(predicted_label)
            probabilities.append(probability_from_result(result))
            prediction_labels.append(result.get("prediction", ""))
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
            prediction_labels.append("ERROR")

    valid_mask = test_frame["expected_binary"].notna().to_numpy() & np.array([
        value is not None for value in predicted
    ], dtype=bool)
    y_true = test_frame.loc[valid_mask, "expected_binary"].astype(int).tolist()
    y_pred = [value for value, valid in zip(predicted, valid_mask) if valid]

    metrics = {
        "model": model_name,
        "evaluated_samples": len(y_true),
        "unclassified_samples": sum(
            1 for value in predicted if value is None
        ),
        "errors": len(errors),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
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

    if y_true and len(set(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()
        metrics.update(
            {
                "true_negative_ham": int(tn),
                "false_positive_ham_as_spam_scam": int(fp),
                "false_negative_spam_scam_as_ham": int(fn),
                "true_positive_spam_scam": int(tp),
            }
        )
        valid_probabilities = [
            probability
            for probability, valid in zip(probabilities, valid_mask)
            if valid and probability is not None
        ]
        valid_probability_truth = [
            int(truth)
            for truth, probability in zip(
                test_frame.loc[valid_mask, "expected_binary"].astype(int).tolist(),
                [
                    probability
                    for probability, is_valid in zip(probabilities, valid_mask)
                    if is_valid
                ],
            )
            if probability is not None
        ]
        if len(valid_probabilities) == len(valid_probability_truth):
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(valid_probability_truth, valid_probabilities)
                )
            except ValueError:
                metrics["roc_auc"] = None
        else:
            metrics["roc_auc"] = None

    return metrics, {
        "predicted": predicted,
        "probability": probabilities,
        "prediction": prediction_labels,
    }, errors


def build_predictors(device):
    predictors = {}

    mnb_dir = str(PROJECT_DIR / "Multinomial_Naive_Bayes")
    if mnb_dir not in sys.path:
        sys.path.insert(0, mnb_dir)

    from Multinomial_Naive_Bayes.predict_mnb import (
        load_model as load_mnb,
        predict_message as predict_mnb,
    )

    mnb_model, mnb_vectorizer, mnb_threshold, mnb_positive = load_mnb()
    predictors["Multinomial_Naive_Bayes"] = lambda text: predict_mnb(
        text, mnb_model, mnb_vectorizer, mnb_threshold, mnb_positive
    )

    from Logistic_Regression.train_logistic_regression import (
        load_model as load_logistic,
        predict_message as predict_logistic,
    )

    logistic_model, logistic_threshold, logistic_positive = load_logistic()
    predictors["Logistic_Regression"] = lambda text: predict_logistic(
        text, logistic_model, logistic_threshold, logistic_positive
    )

    from Linear_SVM.Linear_support_vector_machine import (
        load_decision_threshold,
        load_trained_model as load_svm,
        predict_message as predict_svm,
    )

    svm_model = load_svm()
    svm_threshold = load_decision_threshold()
    predictors["Linear_SVM"] = lambda text: predict_svm(
        text, svm_model, svm_threshold
    )

    from Multilayer_Perceptron.train_multilayer_perceptron import (
        load_trained_model as load_mlp,
        predict_message as predict_mlp,
    )

    mlp_model, mlp_threshold = load_mlp()
    predictors["Multilayer_Perceptron"] = lambda text: predict_mlp(
        text, mlp_model, mlp_threshold
    )

    from Random_Forest.perdict_train_random_forest import (
        load_model as load_rf,
        predict_message as predict_rf,
    )

    rf_loaded = load_rf(device)
    predictors["Random_Forest"] = lambda text: predict_rf(text, *rf_loaded)

    from Long_Short_Term_Memory.train_long_short_term_memory import (
        load_trained_model as load_lstm,
        predict_message as predict_lstm,
    )

    lstm_loaded = load_lstm(device_name=device)
    predictors["LSTM"] = lambda text: predict_lstm(text, *lstm_loaded)

    from Bidirectional_Long_Short_Term_Memory.train_BiLSTM import (
        load_trained_model as load_bilstm,
        predict_message as predict_bilstm,
    )

    bilstm_loaded = load_bilstm(device_name=device)
    predictors["BiLSTM"] = lambda text: predict_bilstm(text, *bilstm_loaded)

    from Convolutional_Neural_Network_1D.train_convolutional_neural_network_1d import (
        load_trained_model as load_cnn,
        predict_message as predict_cnn,
    )

    cnn_loaded = load_cnn(device_name=device)
    predictors["CNN_1D"] = lambda text: predict_cnn(text, *cnn_loaded)

    from Phobert.predict_phobert import (
        get_word_tokenizer,
        load_model as load_phobert,
        predict_message as predict_phobert,
    )

    phobert_loaded = load_phobert(device_name=device)
    phobert_tokenizer = get_word_tokenizer()
    predictors["PhoBERT"] = lambda text: predict_phobert(
        text,
        *phobert_loaded,
        phobert_tokenizer,
    )

    from Phobert_MLP.perdict_train_phobert_with_mlp import (
        load_model as load_phobert_mlp,
        predict_message as predict_phobert_mlp,
    )

    phobert_mlp_loaded = load_phobert_mlp(
        PROJECT_DIR / "output" / "phobert_mlp",
        device_name=device,
    )
    predictors["PhoBERT_MLP"] = lambda text: predict_phobert_mlp(
        text, *phobert_mlp_loaded
    )

    return predictors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run all available trained models on the 30-message comparison fixture."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=TEST_CSV,
        help="Test CSV (default: tests/model_comparison_test.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for summary and detailed prediction CSV/JSON files",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help="Inference device for deep-learning and embedding models",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    test_frame = pd.read_csv(args.input)
    required = {"id", "label", "category", "text", "expected_binary"}
    missing = required - set(test_frame.columns)
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictors = build_predictors(args.device)

    summary = []
    detailed = test_frame.copy()
    all_errors = {}

    for model_name, predict_fn in predictors.items():
        print(f"Evaluating {model_name}...")
        metrics, scores, errors = evaluate_model(
            model_name, test_frame, predict_fn
        )
        summary.append(metrics)
        detailed[f"{model_name}_predicted_binary"] = scores["predicted"]
        detailed[f"{model_name}_probability"] = scores["probability"]
        detailed[f"{model_name}_prediction"] = scores["prediction"]
        if errors:
            all_errors[model_name] = errors

    summary_frame = pd.DataFrame(summary).sort_values(
        ["accuracy", "f1_spam_scam"],
        ascending=False,
        na_position="last",
    )
    summary_frame.to_csv(
        args.output_dir / "model_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    detailed.to_csv(
        args.output_dir / "model_comparison_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (args.output_dir / "model_comparison_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    with (args.output_dir / "model_comparison_errors.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(all_errors, file, ensure_ascii=False, indent=2)

    print("\nModel comparison summary:")
    print(summary_frame.to_string(index=False))
    print("\nDetailed predictions:")
    print(args.output_dir / "model_comparison_predictions.csv")


if __name__ == "__main__":
    main()
