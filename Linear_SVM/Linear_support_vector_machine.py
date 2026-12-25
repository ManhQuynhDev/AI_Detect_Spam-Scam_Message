import argparse
import json
import sys
from pathlib import Path

import joblib
from model_postprocessing import apply_risk_override
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Multinomial_Naive_Bayes.text_normalization import (
    normalize_vietnamese_text,
)


DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "linear_svm_pipeline.joblib"

TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
POSITIVE_LABEL = 1
MAX_FEATURES = 30000
CHAR_MAX_FEATURES = 80000
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (3, 5)
RANDOM_STATE = 42
C_VALUES = (0.1, 0.5, 1.0, 2.0, 5.0, 8.0)
FEATURE_MODES = ("word", "word_char")
CLASS_WEIGHT_OPTIONS = (None, "balanced")


def build_vectorizer(feature_mode):
    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=MAX_FEATURES,
        ngram_range=WORD_NGRAM_RANGE,
        preprocessor=normalize_vietnamese_text,
        sublinear_tf=True,
        dtype=np.float32,
    )
    if feature_mode == "word":
        return word_vectorizer
    if feature_mode != "word_char":
        raise ValueError(f"Unsupported feature mode: {feature_mode}")

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        max_features=CHAR_MAX_FEATURES,
        ngram_range=CHAR_NGRAM_RANGE,
        preprocessor=normalize_vietnamese_text,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return FeatureUnion(
        [
            ("word", word_vectorizer),
            ("char", char_vectorizer),
        ]
    )


def build_pipeline(c_value, feature_mode, class_weight):
    return Pipeline(
        [
            ("tfidf", build_vectorizer(feature_mode)),
            (
                "svm",
                LinearSVC(
                    C=c_value,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    max_iter=5000,
                ),
            ),
        ]
    )


def cross_validated_decision_scores(
    texts,
    labels,
    c_value,
    feature_mode,
    class_weight,
):
    scores = np.empty(len(labels), dtype=np.float64)
    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    for train_indices, validation_indices in folds.split(texts, labels):
        pipeline = build_pipeline(c_value, feature_mode, class_weight)
        pipeline.fit(texts[train_indices], labels[train_indices])
        scores[validation_indices] = pipeline.decision_function(
            texts[validation_indices]
        )

    return scores


def select_decision_threshold(labels, decision_scores):
    precision, recall, thresholds = precision_recall_curve(
        labels,
        decision_scores,
        pos_label=POSITIVE_LABEL,
    )
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from empty scores")

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            f1_scores[index],
            precision[index],
            -abs(thresholds[index]),
        ),
    )
    return float(thresholds[best_index]), {
        "f1_spam": float(f1_scores[best_index]),
        "precision_spam": float(precision[best_index]),
        "recall_spam": float(recall[best_index]),
    }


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
        raise ValueError(f"Missing columns in split report: {sorted(missing_split)}")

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

    return merged


def load_trained_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Run this script without "
            "--text first to train it."
        )
    return joblib.load(MODEL_PATH)


def load_decision_threshold():
    config_path = OUTPUT_DIR / "model_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}. "
            "Retrain the Linear SVM model."
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    if "decision_threshold" not in config:
        raise ValueError(
            f"Model configuration has no decision_threshold: {config_path}. "
            "Retrain the Linear SVM model."
        )

    threshold = float(config["decision_threshold"])
    if not np.isfinite(threshold):
        raise ValueError("Decision threshold must be a finite number")
    return threshold


def predict_message(message, pipeline, decision_threshold):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    decision_score = float(pipeline.decision_function([message])[0])
    predicted_label = int(decision_score >= decision_threshold)
    result = {
        "message": message,
        "predicted_label": predicted_label,
        "prediction": "SPAM/SCAM" if predicted_label == POSITIVE_LABEL else "HAM",
        "decision_score": round(decision_score, 6),
        "decision_threshold": round(decision_threshold, 6),
    }
    apply_risk_override(
        message,
        result["predicted_label"],
        None,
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
    for feature_mode in FEATURE_MODES:
        for class_weight in CLASS_WEIGHT_OPTIONS:
            for c_value in C_VALUES:
                oof_scores = cross_validated_decision_scores(
                    train_text,
                    train_labels,
                    c_value,
                    feature_mode,
                    class_weight,
                )
                cv_threshold, cv_metrics = select_decision_threshold(
                    train_labels,
                    oof_scores,
                )
                candidate_pipeline = build_pipeline(
                    c_value,
                    feature_mode,
                    class_weight,
                )
                candidate_pipeline.fit(train_text, train_labels)
                validation_scores = candidate_pipeline.decision_function(
                    validation_text
                )
                validation_predictions = (
                    validation_scores >= cv_threshold
                ).astype(int)

                result = {
                    "feature_mode": feature_mode,
                    "C": c_value,
                    "class_weight": class_weight or "none",
                    "cv_f1_spam": cv_metrics["f1_spam"],
                    "cv_precision_spam": cv_metrics["precision_spam"],
                    "cv_recall_spam": cv_metrics["recall_spam"],
                    "cv_decision_threshold": cv_threshold,
                    "validation_accuracy": float(
                        accuracy_score(
                            validation_labels,
                            validation_predictions,
                        )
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
                    -c_value,
                )
                if best_candidate is None or rank > best_candidate["rank"]:
                    best_candidate = {
                        "C": c_value,
                        "class_weight": class_weight,
                        "feature_mode": feature_mode,
                        "cv_threshold": cv_threshold,
                        "rank": rank,
                        "result": result,
                    }

    selected_c = best_candidate["C"]
    selected_class_weight = best_candidate["class_weight"]
    selected_feature_mode = best_candidate["feature_mode"]
    training_validation_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )
    training_validation_text = training_validation_df[
        TEXT_COLUMN
    ].to_numpy()
    training_validation_labels = training_validation_df[
        LABEL_COLUMN
    ].to_numpy(dtype=int)
    final_oof_scores = cross_validated_decision_scores(
        training_validation_text,
        training_validation_labels,
        selected_c,
        selected_feature_mode,
        selected_class_weight,
    )
    decision_threshold, final_cv_metrics = select_decision_threshold(
        training_validation_labels,
        final_oof_scores,
    )

    pipeline = build_pipeline(
        selected_c,
        selected_feature_mode,
        selected_class_weight,
    )
    pipeline.fit(
        training_validation_text,
        training_validation_labels,
    )

    test_text = test_df[TEXT_COLUMN].to_numpy()
    test_labels = test_df[LABEL_COLUMN].to_numpy(dtype=int)
    test_scores = pipeline.decision_function(test_text)
    test_predictions = (test_scores >= decision_threshold).astype(int)

    fitted_vectorizer = pipeline.named_steps["tfidf"]
    if isinstance(fitted_vectorizer, FeatureUnion):
        vocabulary_size = sum(
            len(vectorizer.vocabulary_)
            for _, vectorizer in fitted_vectorizer.transformer_list
        )
    else:
        vocabulary_size = len(fitted_vectorizer.vocabulary_)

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
        "roc_auc": float(roc_auc_score(test_labels, test_scores)),
        "average_precision": float(
            average_precision_score(test_labels, test_scores)
        ),
        "selected_C": float(selected_c),
        "feature_mode": selected_feature_mode,
        "class_weight": selected_class_weight,
        "decision_threshold": float(decision_threshold),
        "validation_f1_spam": best_candidate["result"]["validation_f1_spam"],
        "train_oof_f1_spam": float(final_cv_metrics["f1_spam"]),
        "train_count": int(len(train_df)),
        "validation_count": int(len(validation_df)),
        "test_count": int(len(test_df)),
        "vocabulary_size": int(vocabulary_size),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    pd.DataFrame(experiments).to_csv(
        OUTPUT_DIR / "validation_experiments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with open(OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    with open(OUTPUT_DIR / "model_config.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "model": "LinearSVC",
                "vectorizer": (
                    "word+character TF-IDF"
                    if selected_feature_mode == "word_char"
                    else "word TF-IDF"
                ),
                "feature_mode": selected_feature_mode,
                "C": float(selected_c),
                "class_weight": selected_class_weight,
                "decision_threshold": float(decision_threshold),
                "positive_label": POSITIVE_LABEL,
                "word_ngram_range": list(WORD_NGRAM_RANGE),
                "word_max_features": MAX_FEATURES,
                "character_ngram_range": (
                    list(CHAR_NGRAM_RANGE)
                    if selected_feature_mode == "word_char"
                    else None
                ),
                "character_max_features": (
                    CHAR_MAX_FEATURES
                    if selected_feature_mode == "word_char"
                    else None
                ),
                "text_column": TEXT_COLUMN,
                "selection_metric": "validation F1 for Spam/Scam using an OOF threshold",
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    confusion = confusion_matrix(
        test_labels,
        test_predictions,
        labels=[0, 1],
    )
    pd.DataFrame(
        confusion,
        index=["Actual_Ham", "Actual_Spam"],
        columns=["Predicted_Ham", "Predicted_Spam"],
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].to_numpy(),
            "actual_label": test_labels,
            "predicted_label": test_predictions,
            "decision_score": test_scores,
            "decision_threshold": decision_threshold,
        }
    ).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Selected C:", selected_c)
    print("Selected feature mode:", selected_feature_mode)
    print("Selected class weight:", selected_class_weight)
    print("Decision threshold:", decision_threshold)
    print("Validation F1 Spam/Scam:", best_candidate["result"]["validation_f1_spam"])
    print("Test metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(
        classification_report(
            test_labels,
            test_predictions,
            labels=[0, 1],
            target_names=["Ham", "Spam/Scam"],
            zero_division=0,
        )
    )
    print("Model saved to:", MODEL_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Train and use a TF-IDF + Linear SVM Spam/Scam classifier."
    )
    parser.add_argument(
        "--text",
        help="Classify one message using the trained model instead of training.",
    )
    args = parser.parse_args()

    if args.text is None:
        train_and_evaluate()
    else:
        result = predict_message(
            args.text,
            load_trained_model(),
            load_decision_threshold(),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()