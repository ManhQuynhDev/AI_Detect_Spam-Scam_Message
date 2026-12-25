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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Multinomial_Naive_Bayes.text_normalization import (
    normalize_vietnamese_text,
)


DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "tfidf_mlp_pipeline.joblib"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"

TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
POSITIVE_LABEL = 1
MAX_FEATURES = 30000
NGRAM_RANGE = (1, 2)
RANDOM_STATE = 42
HIDDEN_LAYER_OPTIONS = ((64,), (128,), (128, 64))
ALPHA_OPTIONS = (0.0001, 0.001)
CV_FOLDS = 3


def build_pipeline(hidden_layer_sizes, alpha):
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
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation="relu",
                    solver="adam",
                    alpha=alpha,
                    batch_size=32,
                    learning_rate_init=0.001,
                    max_iter=250,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def positive_probabilities(pipeline, texts):
    positive_index = np.flatnonzero(
        pipeline.named_steps["mlp"].classes_ == POSITIVE_LABEL
    )
    if len(positive_index) != 1:
        raise ValueError("Trained model does not contain the Spam/Scam label")
    return pipeline.predict_proba(texts)[:, positive_index[0]]


def select_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        labels,
        probabilities,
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
            -abs(thresholds[index] - 0.5),
        ),
    )
    return float(thresholds[best_index])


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
    if merged[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError("Dataset contains empty messages")
    return merged


def cross_validated_probabilities(texts, labels, hidden_layer_sizes, alpha):
    probabilities = np.empty(len(labels), dtype=np.float64)
    folds = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    for train_indices, validation_indices in folds.split(texts, labels):
        pipeline = build_pipeline(hidden_layer_sizes, alpha)
        pipeline.fit(texts[train_indices], labels[train_indices])
        probabilities[validation_indices] = positive_probabilities(
            pipeline,
            texts[validation_indices],
        )
    return probabilities


def load_trained_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Run this script without "
            "--text first to train it."
        )
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}. Retrain the MLP."
        )
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    threshold = float(config["decision_threshold"])
    if not np.isfinite(threshold):
        raise ValueError("Decision threshold must be a finite number")
    return joblib.load(MODEL_PATH), threshold


def predict_message(message, pipeline, threshold):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")
    probability = float(positive_probabilities(pipeline, [message])[0])
    predicted_label = int(probability >= threshold)
    result = {
        "message": message,
        "predicted_label": predicted_label,
        "prediction": "SPAM/SCAM" if predicted_label == POSITIVE_LABEL else "HAM",
        "spam_probability": round(probability, 6),
        "decision_threshold": round(threshold, 6),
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

    for hidden_layer_sizes in HIDDEN_LAYER_OPTIONS:
        for alpha in ALPHA_OPTIONS:
            pipeline = build_pipeline(hidden_layer_sizes, alpha)
            pipeline.fit(train_text, train_labels)
            validation_probabilities = positive_probabilities(
                pipeline,
                validation_text,
            )
            threshold = select_threshold(
                validation_labels,
                validation_probabilities,
            )
            validation_predictions = (
                validation_probabilities >= threshold
            ).astype(int)
            validation_f1 = float(
                f1_score(
                    validation_labels,
                    validation_predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            )
            validation_precision = float(
                precision_score(
                    validation_labels,
                    validation_predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            )
            validation_recall = float(
                recall_score(
                    validation_labels,
                    validation_predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            )
            result = {
                "hidden_layer_sizes": list(hidden_layer_sizes),
                "alpha": alpha,
                "epochs": int(pipeline.named_steps["mlp"].n_iter_),
                "validation_threshold": threshold,
                "validation_accuracy": float(
                    accuracy_score(validation_labels, validation_predictions)
                ),
                "validation_precision_spam": validation_precision,
                "validation_recall_spam": validation_recall,
                "validation_f1_spam": validation_f1,
                "vocabulary_size": len(
                    pipeline.named_steps["tfidf"].vocabulary_
                ),
            }
            experiments.append(result)
            rank = (
                validation_f1,
                validation_precision,
                validation_recall,
                result["validation_accuracy"],
            )
            if best_candidate is None or rank > best_candidate["rank"]:
                best_candidate = {
                    "hidden_layer_sizes": hidden_layer_sizes,
                    "alpha": alpha,
                    "result": result,
                    "rank": rank,
                }
            print(
                f"layers={hidden_layer_sizes}, alpha={alpha:g}: "
                f"validation F1={validation_f1:.4f}, "
                f"precision={validation_precision:.4f}, "
                f"recall={validation_recall:.4f}"
            )

    selected_layers = best_candidate["hidden_layer_sizes"]
    selected_alpha = best_candidate["alpha"]
    training_validation_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )
    training_validation_text = training_validation_df[TEXT_COLUMN].to_numpy()
    training_validation_labels = training_validation_df[
        LABEL_COLUMN
    ].to_numpy(dtype=int)

    oof_probabilities = cross_validated_probabilities(
        training_validation_text,
        training_validation_labels,
        selected_layers,
        selected_alpha,
    )
    decision_threshold = select_threshold(
        training_validation_labels,
        oof_probabilities,
    )

    pipeline = build_pipeline(selected_layers, selected_alpha)
    pipeline.fit(training_validation_text, training_validation_labels)
    test_df = test_df.copy()
    test_labels = test_df[LABEL_COLUMN].to_numpy(dtype=int)
    test_probabilities = positive_probabilities(
        pipeline,
        test_df[TEXT_COLUMN].to_numpy(),
    )
    test_predictions = (test_probabilities >= decision_threshold).astype(int)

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
        "hidden_layer_sizes": list(selected_layers),
        "alpha": float(selected_alpha),
        "decision_threshold": float(decision_threshold),
        "train_count": int(len(train_df)),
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
    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": "MLPClassifier",
                "vectorizer": "word TF-IDF",
                "hidden_layer_sizes": list(selected_layers),
                "alpha": float(selected_alpha),
                "decision_threshold": float(decision_threshold),
                "positive_label": POSITIVE_LABEL,
                "ngram_range": list(NGRAM_RANGE),
                "max_features": MAX_FEATURES,
                "text_column": TEXT_COLUMN,
                "selection_metric": (
                    "validation Spam/Scam F1; final threshold selected "
                    "from 3-fold out-of-fold train+validation probabilities"
                ),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    with (OUTPUT_DIR / "test_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    confusion = confusion_matrix(test_labels, test_predictions, labels=[0, 1])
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
            "spam_probability": test_probabilities,
            "decision_threshold": decision_threshold,
        }
    ).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSelected hidden layers:", selected_layers)
    print("Selected alpha:", selected_alpha)
    print("Decision threshold:", decision_threshold)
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
        description="Train and use a TF-IDF + MLP Spam/Scam classifier."
    )
    parser.add_argument(
        "--text",
        help="Classify one message using the trained model instead of training.",
    )
    args = parser.parse_args()

    if args.text is None:
        train_and_evaluate()
    else:
        pipeline, threshold = load_trained_model()
        print(
            json.dumps(
                predict_message(args.text, pipeline, threshold),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()