import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
SPLIT_DIR = PROJECT_DIR / "output" / "splits"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "random_forest_pipeline.joblib"
POSITIVE_LABEL = 1
RANDOM_STATE = 42
N_ESTIMATORS = 500
DEFAULT_THRESHOLD = 0.5
EMBEDDING_MODEL = "bert-base-multilingual-cased"
EMBEDDING_MAX_LENGTH = 128

PARAMETER_GRID = tuple(
    {
        "estimator": estimator,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
        "class_weight": class_weight,
    }
    for estimator, max_depth, min_samples_leaf, max_features, class_weight in product(
        ("random_forest", "extra_trees"),
        (None, 16, 24),
        (1, 2),
        ("sqrt", 0.5),
        (None, "balanced"),
    )
)
BASELINE_PARAMETERS = {
    "estimator": "random_forest",
    "max_depth": 24,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
}
CANDIDATES = []
for candidate in (BASELINE_PARAMETERS,) + PARAMETER_GRID:
    if candidate not in CANDIDATES:
        CANDIDATES.append(candidate)
CANDIDATES = tuple(CANDIDATES)


def load_split(split_name):
    split_path = SPLIT_DIR / f"{split_name}_dataset.npz"
    if not split_path.is_file():
        raise FileNotFoundError(f"{split_name.title()} split not found: {split_path}")

    required_keys = {
        "X",
        "y",
        "embedding",
        "numeric_features",
        "message_ids",
        "feature_columns",
    }
    with np.load(split_path, allow_pickle=False) as archive:
        missing_keys = required_keys - set(archive.files)
        if missing_keys:
            raise ValueError(
                f"Missing keys in {split_path}: {sorted(missing_keys)}"
            )
        split = {key: archive[key] for key in required_keys}

    features = np.asarray(split["X"], dtype=np.float32)
    labels = np.asarray(split["y"])
    embedding = split["embedding"]
    numeric_features = split["numeric_features"]
    message_ids = split["message_ids"].astype(str)
    feature_columns = split["feature_columns"].astype(str)

    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError(f"Invalid X/y dimensions in {split_path}")
    if len(features) != len(labels):
        raise ValueError(f"X and y row counts differ in {split_path}")
    if len(message_ids) != len(labels):
        raise ValueError(f"message_ids and y row counts differ in {split_path}")
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature values found in {split_path}")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError(f"Labels in {split_path} must be 0 or 1")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"{split_name.title()} split must contain both labels")

    return {
        "X": features,
        "y": labels.astype(int),
        "embedding": embedding,
        "numeric_features": numeric_features,
        "message_ids": message_ids,
        "feature_columns": feature_columns,
    }


def load_splits():
    splits = {
        name: load_split(name)
        for name in ("train", "validation", "test")
    }
    feature_count = splits["train"]["X"].shape[1]
    feature_columns = splits["train"]["feature_columns"]
    numeric_count = splits["train"]["numeric_features"].shape[1]
    embedding_count = splits["train"]["embedding"].shape[1]

    if feature_count != embedding_count + numeric_count:
        raise ValueError(
            "X must contain the embedding features followed by the numeric "
            "features"
        )
    if len(feature_columns) != numeric_count:
        raise ValueError("feature_columns do not match numeric_features")

    all_message_ids = []
    for name, split in splits.items():
        if split["X"].shape[1] != feature_count:
            raise ValueError(f"Feature count differs in {name} split")
        if split["embedding"].shape[1] != embedding_count:
            raise ValueError(f"Embedding dimension differs in {name} split")
        if split["numeric_features"].shape[1] != numeric_count:
            raise ValueError(f"Numeric feature count differs in {name} split")
        if not np.array_equal(split["feature_columns"], feature_columns):
            raise ValueError(f"Feature column names differ in {name} split")
        all_message_ids.extend(split["message_ids"].tolist())

    if len(all_message_ids) != len(set(all_message_ids)):
        raise ValueError("Message IDs overlap between dataset splits")

    return splits


def build_model(parameters):
    if parameters["estimator"] == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=parameters["max_depth"],
            min_samples_leaf=parameters["min_samples_leaf"],
            max_features=parameters["max_features"],
            class_weight=parameters["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        max_features=parameters["max_features"],
        class_weight=parameters["class_weight"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def spam_probabilities(model, features):
    positive_index = list(model.classes_).index(POSITIVE_LABEL)
    return model.predict_proba(features)[:, positive_index]


def select_threshold(labels, probabilities):
    if len(probabilities) == 0:
        raise ValueError("Cannot select a threshold from empty probabilities")

    thresholds = np.unique(
        np.concatenate(
            (
                np.asarray([0.0]),
                probabilities,
                np.asarray([np.nextafter(probabilities.max(), np.inf)]),
            )
        )
    )
    best_threshold = None
    best_metrics = None
    best_rank = None
    for threshold in thresholds:
        metrics = evaluate(labels, probabilities, float(threshold))
        score = (
            metrics["accuracy"]
            + metrics["f1_spam"]
            + metrics["recall_spam"]
        ) / 3
        rank = (
            score,
            min(
                metrics["accuracy"],
                metrics["f1_spam"],
                metrics["recall_spam"],
            ),
            metrics["accuracy"],
            metrics["f1_spam"],
            metrics["recall_spam"],
            -abs(float(threshold) - DEFAULT_THRESHOLD),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def evaluate(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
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
        "f1_spam": float(
            f1_score(
                labels,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }
    metrics["balanced_objective"] = float(
        (
            metrics["accuracy"]
            + metrics["f1_spam"]
            + metrics["recall_spam"]
        )
        / 3
    )
    return metrics


def out_of_fold_probabilities(features, labels, parameters):
    probabilities = np.empty(len(labels), dtype=np.float64)
    folds = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    for train_indices, validation_indices in folds.split(features, labels):
        model = build_model(parameters)
        model.fit(features[train_indices], labels[train_indices])
        probabilities[validation_indices] = spam_probabilities(
            model,
            features[validation_indices],
        )
    return probabilities


def train_and_evaluate():
    splits = load_splits()
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    experiments = []
    best_candidate = None
    for parameters in CANDIDATES:
        model = build_model(parameters)
        model.fit(train["X"], train["y"])
        probabilities = spam_probabilities(model, validation["X"])
        validation_threshold, validation_metrics = select_threshold(
            validation["y"],
            probabilities,
        )
        result = {
            **parameters,
            "n_estimators": N_ESTIMATORS,
            "validation_threshold": validation_threshold,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_f1_spam": validation_metrics["f1_spam"],
            "validation_precision_spam": validation_metrics["precision_spam"],
            "validation_recall_spam": validation_metrics["recall_spam"],
            "validation_balanced_objective": validation_metrics[
                "balanced_objective"
            ],
            "validation_average_precision": validation_metrics[
                "average_precision"
            ],
        }
        experiments.append(result)
        rank = (
            result["validation_balanced_objective"],
            min(
                result["validation_accuracy"],
                result["validation_f1_spam"],
                result["validation_recall_spam"],
            ),
            result["validation_accuracy"],
            result["validation_f1_spam"],
            result["validation_recall_spam"],
            result["validation_average_precision"],
        )
        if best_candidate is None or rank > best_candidate["rank"]:
            best_candidate = {
                "parameters": parameters,
                "rank": rank,
                "result": result,
            }

    if best_candidate is None:
        raise RuntimeError("No Random Forest configuration was evaluated")

    train_validation_features = np.concatenate(
        (train["X"], validation["X"]),
        axis=0,
    )
    train_validation_labels = np.concatenate(
        (train["y"], validation["y"]),
        axis=0,
    )
    threshold, oof_metrics = select_threshold(
        train_validation_labels,
        out_of_fold_probabilities(
            train_validation_features,
            train_validation_labels,
            best_candidate["parameters"],
        ),
    )

    final_model = build_model(best_candidate["parameters"])
    final_model.fit(train_validation_features, train_validation_labels)
    test_probabilities = spam_probabilities(final_model, test["X"])
    test_predictions = (test_probabilities >= threshold).astype(int)
    test_metrics = evaluate(test["y"], test_probabilities, threshold)
    test_metrics.update(
        {
            "selected_parameters": best_candidate["parameters"],
            "n_estimators": N_ESTIMATORS,
            "train_count": int(len(train["y"])),
            "validation_count": int(len(validation["y"])),
            "train_validation_count": int(len(train_validation_labels)),
            "test_count": int(len(test["y"])),
            "feature_count": int(train["X"].shape[1]),
            "validation_balanced_objective": best_candidate["result"][
                "validation_balanced_objective"
            ],
            "train_validation_oof_balanced_objective": oof_metrics[
                "balanced_objective"
            ],
            "threshold_selection": (
                "out-of-fold train+validation mean of accuracy, "
                "Spam F1 and Spam recall"
            ),
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    pd.DataFrame(experiments).to_csv(
        OUTPUT_DIR / "validation_experiments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (OUTPUT_DIR / "test_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(test_metrics, file, ensure_ascii=False, indent=2)
    with (OUTPUT_DIR / "model_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "model": (
                    "ExtraTreesClassifier"
                    if best_candidate["parameters"]["estimator"] == "extra_trees"
                    else "RandomForestClassifier"
                ),
                "n_estimators": N_ESTIMATORS,
                **best_candidate["parameters"],
                "threshold": threshold,
                "positive_label": POSITIVE_LABEL,
                "input_dimensions": int(train["X"].shape[1]),
                "input_features": (
                    "unscaled 768-d embedding + 40 numeric features"
                ),
                "numeric_feature_columns": train["feature_columns"].tolist(),
                "embedding_model": EMBEDDING_MODEL,
                "embedding_max_length": EMBEDDING_MAX_LENGTH,
                "embedding_pooling": (
                    "mean of all token vectors across segments, including "
                    "special tokens"
                ),
                "selection_metric": (
                    "mean of validation accuracy, Spam F1 and Spam recall; "
                    "final threshold selected from out-of-fold "
                    "train+validation probabilities"
                ),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    pd.DataFrame(
        confusion_matrix(test["y"], test_predictions, labels=[0, 1]),
        index=["Actual_Ham", "Actual_Spam"],
        columns=["Predicted_Ham", "Predicted_Spam"],
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(
        {
            "message_id": test["message_ids"],
            "actual_label": test["y"],
            "predicted_label": test_predictions,
            "spam_probability": test_probabilities,
            "threshold": threshold,
        }
    ).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    feature_names = [
        f"embedding_{index:03d}"
        for index in range(train["embedding"].shape[1])
    ] + train["feature_columns"].tolist()
    pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_names)),
            "feature_name": feature_names,
            "importance": final_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Selected parameters:", best_candidate["parameters"])
    print("Selected validation threshold:", best_candidate["result"][
        "validation_threshold"
    ])
    print("Final out-of-fold threshold:", threshold)
    print("Test metrics:")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(
        classification_report(
            test["y"],
            test_predictions,
            labels=[0, 1],
            target_names=["Ham", "Spam/Scam"],
            zero_division=0,
        )
    )
    print("Model saved to:", MODEL_PATH)
    return test_metrics


if __name__ == "__main__":
    train_and_evaluate()