import argparse
import json
import sys
from pathlib import Path

import joblib
from model_postprocessing import apply_risk_override
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Multinomial_Naive_Bayes.text_normalization import (
    normalize_vietnamese_text,
)


DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
MANUAL_TRAINING_FILE = BASE_DIR / "manual_training_examples.csv"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "logistic_regression_pipeline.joblib"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"

TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
POSITIVE_LABEL = 1
MAX_FEATURES = 30000
NGRAM_RANGE = (1, 2)
RANDOM_STATE = 42
C_VALUES = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
CLASS_WEIGHT_OPTIONS = (None, "balanced")


def build_pipeline(c_value, class_weight):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    max_features=MAX_FEATURES,
                    ngram_range=NGRAM_RANGE,
                    preprocessor=normalize_vietnamese_text,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "logistic_regression",
                LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                    solver="liblinear",
                ),
            ),
        ]
    )


def load_data():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(f"Split report not found: {SPLIT_FILE}")

    data = pd.read_csv(DATA_FILE)
    split = pd.read_csv(SPLIT_FILE)
    required_data = {ID_COLUMN, LABEL_COLUMN, TEXT_COLUMN}
    required_split = {ID_COLUMN, LABEL_COLUMN, "split"}
    missing_data = required_data - set(data.columns)
    missing_split = required_split - set(split.columns)
    if missing_data:
        raise ValueError(f"Missing columns in dataset: {sorted(missing_data)}")
    if missing_split:
        raise ValueError(
            f"Missing columns in split report: {sorted(missing_split)}"
        )

    data[ID_COLUMN] = data[ID_COLUMN].astype(str)
    split[ID_COLUMN] = split[ID_COLUMN].astype(str)
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate message_id in dataset")
    if split[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate message_id in split report")

    merged = data.merge(
        split[[ID_COLUMN, LABEL_COLUMN, "split"]],
        on=ID_COLUMN,
        how="inner",
        suffixes=("_data", "_split"),
        validate="one_to_one",
    )
    if len(merged) != len(data) or len(merged) != len(split):
        raise ValueError("Dataset and split report do not contain the same messages")
    if not (
        merged[f"{LABEL_COLUMN}_data"].to_numpy()
        == merged[f"{LABEL_COLUMN}_split"].to_numpy()
    ).all():
        raise ValueError("Label mismatch between dataset and split report")

    merged[LABEL_COLUMN] = merged[f"{LABEL_COLUMN}_split"]
    merged[TEXT_COLUMN] = merged[TEXT_COLUMN].fillna("").astype(str)
    if set(merged["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Split report must contain train, validation and test")
    if set(merged[LABEL_COLUMN].unique()) != {0, 1}:
        raise ValueError("Labels must contain both 0 (Ham) and 1 (Spam/Scam)")

    if MANUAL_TRAINING_FILE.is_file():
        manual = pd.read_csv(MANUAL_TRAINING_FILE)
        required_manual = {TEXT_COLUMN, LABEL_COLUMN}
        missing_manual = required_manual - set(manual.columns)
        if missing_manual:
            raise ValueError(
                f"Missing columns in manual training examples: "
                f"{sorted(missing_manual)}"
            )

        manual[TEXT_COLUMN] = manual[TEXT_COLUMN].fillna("").astype(str).str.strip()
        if manual[TEXT_COLUMN].eq("").any():
            raise ValueError("Manual training examples cannot contain empty text")
        manual[LABEL_COLUMN] = pd.to_numeric(
            manual[LABEL_COLUMN],
            errors="raise",
        ).astype(int)
        if not set(manual[LABEL_COLUMN].unique()).issubset({0, 1}):
            raise ValueError("Manual training labels must contain only 0 or 1")

        normalized_manual = manual[TEXT_COLUMN].map(normalize_vietnamese_text)
        normalized_source = set(
            merged[TEXT_COLUMN].map(normalize_vietnamese_text)
        )
        if normalized_manual.duplicated().any():
            raise ValueError("Duplicate text in manual training examples")
        if normalized_manual.isin(normalized_source).any():
            raise ValueError(
                "A manual training example duplicates a source message; "
                "remove it to avoid split leakage"
            )

        manual_rows = pd.DataFrame(
            {
                ID_COLUMN: [
                    f"manual_{index:05d}"
                    for index in range(1, len(manual) + 1)
                ],
                LABEL_COLUMN: manual[LABEL_COLUMN].to_numpy(),
                TEXT_COLUMN: manual[TEXT_COLUMN].to_numpy(),
                "split": "train",
            }
        )
        merged = pd.concat([merged, manual_rows], ignore_index=True, sort=False)

    return merged


def cross_validated_probabilities(texts, labels, c_value, class_weight):
    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(c_value, class_weight)
    probabilities = cross_val_predict(
        pipeline,
        texts,
        labels,
        cv=folds,
        method="predict_proba",
        n_jobs=1,
    )
    return probabilities[:, 1]


def select_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        labels,
        probabilities,
        pos_label=POSITIVE_LABEL,
    )
    if len(thresholds) == 0:
        raise ValueError("Cannot select a threshold from empty prediction scores")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            f1_values[index],
            precision[index],
            -abs(thresholds[index] - 0.5),
        ),
    )
    predictions = (probabilities >= thresholds[best_index]).astype(int)
    return float(thresholds[best_index]), {
        "f1_spam": float(
            f1_score(labels, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "precision_spam": float(
            precision_score(
                labels,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "recall_spam": float(
            recall_score(
                labels,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
    }


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Run this script without --text first to train it."
        )
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}. Retrain the model."
        )

    pipeline = joblib.load(MODEL_PATH)
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    threshold = float(config["threshold"])
    positive_label = int(config["positive_label"])
    if not np.isfinite(threshold):
        raise ValueError("Model threshold must be a finite number")
    if positive_label not in pipeline.classes_:
        raise ValueError("Positive label is not available in the trained model")
    return pipeline, threshold, positive_label


def predict_message(message, pipeline, threshold, positive_label):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    probabilities = pipeline.predict_proba([message])[0]
    positive_index = list(pipeline.classes_).index(positive_label)
    spam_probability = float(probabilities[positive_index])
    predicted_label = int(
        positive_label
        if spam_probability >= threshold
        else 1 - positive_label
    )

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["logistic_regression"]
    matrix = vectorizer.transform([message]).tocsr()
    feature_names = vectorizer.get_feature_names_out()
    contributions = matrix.data * classifier.coef_[0, matrix.indices]
    if predicted_label == positive_label:
        ranked = np.argsort(contributions)[::-1]
        evidence = [
            str(feature_names[matrix.indices[index]])
            for index in ranked
            if contributions[index] > 0
        ][:3]
        evidence_label = "Cụm từ đóng góp vào dự đoán Spam/Scam"
    else:
        ranked = np.argsort(contributions)
        evidence = [
            str(feature_names[matrix.indices[index]])
            for index in ranked
            if contributions[index] < 0
        ][:3]
        evidence_label = "Cụm từ đóng góp vào dự đoán Ham"

    result = {
        "message": message,
        "prediction": "SPAM/SCAM" if predicted_label == POSITIVE_LABEL else "HAM",
        "predicted_label": predicted_label,
        "spam_probability": round(spam_probability, 6),
        "threshold": round(float(threshold), 6),
        "evidence_sufficient": True,
        "model_evidence": evidence,
        "model_evidence_label": evidence_label,
    }
    apply_risk_override(
        message,
        result["predicted_label"],
        result["spam_probability"],
        result,
    )
    return result


def train_and_evaluate():
    data = load_data()
    train_df = data[data["split"] == "train"]
    validation_df = data[data["split"] == "validation"]
    test_df = data[data["split"] == "test"]
    train_text = train_df[TEXT_COLUMN].to_numpy()
    train_labels = train_df[LABEL_COLUMN].to_numpy(dtype=int)
    validation_text = validation_df[TEXT_COLUMN].to_numpy()
    validation_labels = validation_df[LABEL_COLUMN].to_numpy(dtype=int)

    experiments = []
    best_candidate = None
    for class_weight in CLASS_WEIGHT_OPTIONS:
        for c_value in C_VALUES:
            oof_probabilities = cross_validated_probabilities(
                train_text,
                train_labels,
                c_value,
                class_weight,
            )
            cv_threshold, cv_metrics = select_threshold(
                train_labels,
                oof_probabilities,
            )
            pipeline = build_pipeline(c_value, class_weight)
            pipeline.fit(train_text, train_labels)
            validation_probabilities = pipeline.predict_proba(validation_text)[:, 1]
            validation_predictions = (
                validation_probabilities >= cv_threshold
            ).astype(int)

            result = {
                "C": float(c_value),
                "class_weight": class_weight or "none",
                "cv_f1_spam": cv_metrics["f1_spam"],
                "cv_threshold": cv_threshold,
                "validation_accuracy": float(
                    accuracy_score(validation_labels, validation_predictions)
                ),
                "validation_precision_spam": float(
                    precision_score(
                        validation_labels,
                        validation_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
                "validation_recall_spam": float(
                    recall_score(
                        validation_labels,
                        validation_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
                "validation_f1_spam": float(
                    f1_score(
                        validation_labels,
                        validation_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
            }
            experiments.append(result)
            rank = (
                result["validation_f1_spam"],
                result["validation_precision_spam"],
                result["validation_accuracy"],
                result["cv_f1_spam"],
            )
            if best_candidate is None or rank > best_candidate["rank"]:
                best_candidate = {
                    "C": c_value,
                    "class_weight": class_weight,
                    "rank": rank,
                    "result": result,
                }

    training_validation_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )
    training_validation_text = training_validation_df[TEXT_COLUMN].to_numpy()
    training_validation_labels = training_validation_df[
        LABEL_COLUMN
    ].to_numpy(dtype=int)
    manual_example_count = int(
        data[ID_COLUMN].astype(str).str.startswith("manual_").sum()
    )
    final_oof_probabilities = cross_validated_probabilities(
        training_validation_text,
        training_validation_labels,
        best_candidate["C"],
        best_candidate["class_weight"],
    )
    threshold, final_cv_metrics = select_threshold(
        training_validation_labels,
        final_oof_probabilities,
    )

    pipeline = build_pipeline(best_candidate["C"], best_candidate["class_weight"])
    pipeline.fit(training_validation_text, training_validation_labels)
    test_text = test_df[TEXT_COLUMN].to_numpy()
    test_labels = test_df[LABEL_COLUMN].to_numpy(dtype=int)
    test_probabilities = pipeline.predict_proba(test_text)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(test_labels, test_predictions)),
        "precision_spam": float(
            precision_score(
                test_labels,
                test_predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "recall_spam": float(
            recall_score(
                test_labels,
                test_predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "f1_spam": float(
            f1_score(
                test_labels,
                test_predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(test_labels, test_probabilities)),
        "average_precision": float(
            average_precision_score(test_labels, test_probabilities)
        ),
        "selected_C": float(best_candidate["C"]),
        "class_weight": best_candidate["class_weight"],
        "threshold": float(threshold),
        "validation_f1_spam": best_candidate["result"]["validation_f1_spam"],
        "train_validation_oof_f1_spam": final_cv_metrics["f1_spam"],
        "train_count": int(len(train_df)),
        "source_train_count": int(len(train_df) - manual_example_count),
        "manual_training_example_count": manual_example_count,
        "validation_count": int(len(validation_df)),
        "test_count": int(len(test_df)),
        "vocabulary_size": int(
            len(pipeline.named_steps["tfidf"].vocabulary_)
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    pd.DataFrame(experiments).to_csv(
        OUTPUT_DIR / "validation_experiments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (OUTPUT_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": "LogisticRegression",
                "C": float(best_candidate["C"]),
                "class_weight": best_candidate["class_weight"],
                "threshold": float(threshold),
                "positive_label": POSITIVE_LABEL,
                "max_features": MAX_FEATURES,
                "ngram_range": list(NGRAM_RANGE),
                "text_column": TEXT_COLUMN,
                "selection_metric": (
                    "validation Spam/Scam F1 using a train OOF threshold; "
                    "manual examples are added to train only"
                ),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    pd.DataFrame(
        confusion_matrix(test_labels, test_predictions, labels=[0, 1]),
        index=["Actual_Ham", "Actual_Spam"],
        columns=["Predicted_Ham", "Predicted_Spam"],
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].to_numpy(),
            "actual_label": test_labels,
            "predicted_label": test_predictions,
            "spam_probability": test_probabilities,
            "threshold": threshold,
        }
    ).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Selected C:", best_candidate["C"])
    print("Selected class weight:", best_candidate["class_weight"])
    print("Selected threshold:", threshold)
    print("Validation Spam F1:", best_candidate["result"]["validation_f1_spam"])
    print("Test metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train or run the TF-IDF Logistic Regression spam classifier."
    )
    parser.add_argument(
        "--text",
        help="Predict a single message using an already trained model.",
    )
    args = parser.parse_args()

    if args.text is None:
        train_and_evaluate()
        return

    pipeline, threshold, positive_label = load_model()
    result = predict_message(args.text, pipeline, threshold, positive_label)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()