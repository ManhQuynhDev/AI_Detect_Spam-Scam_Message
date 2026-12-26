import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from predict_mnb import has_phrase_evidence
from text_normalization import normalize_vietnamese_text


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
OUTPUT_DIR = BASE_DIR / "output"
MANUAL_TRAINING_FILE = BASE_DIR / "manual_training_examples.csv"

TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
POS_LABEL = 1
MIN_SPAM_PRECISION = 0.90
MAX_FEATURES = 30000
RANDOM_STATE = 42


def build_vectorizer(config):
    return TfidfVectorizer(
        analyzer=config["analyzer"],
        max_features=MAX_FEATURES,
        ngram_range=config["ngram_range"],
        lowercase=True,
        preprocessor=normalize_vietnamese_text,
        sublinear_tf=True,
        min_df=1,
        max_df=1.0,
        dtype=np.float32,
    )


def save_evaluation_plots(
    output_dir,
    y_true,
    probabilities,
    predicted_labels,
    cm,
    accuracy,
    precision,
    recall,
    f1,
    roc_auc,
    average_precision,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"MNB (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Ngau nhien")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Duong cong ROC - Multinomial Naive Bayes")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "mnb_roc_curve.png", dpi=180)
    plt.close()

    pr_precision, pr_recall, _ = precision_recall_curve(
        y_true,
        probabilities,
        pos_label=POS_LABEL,
    )
    plt.figure(figsize=(7, 5))
    plt.plot(pr_recall, pr_precision, label=f"MNB (AP = {average_precision:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Duong cong Precision-Recall - Multinomial Naive Bayes")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "mnb_pr_curve.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["HAM", "SPAM/SCAM"],
    ).plot(
        cmap="Blues",
        values_format="d",
        ax=ax,
    )
    ax.set_title("Confusion Matrix - Multinomial Naive Bayes")
    plt.tight_layout()
    plt.savefig(output_dir / "mnb_confusion_matrix.png", dpi=180)
    plt.close()

    pd.DataFrame(
        [
            {"metric": "Accuracy", "value": accuracy},
            {"metric": "Precision (Spam)", "value": precision},
            {"metric": "Recall (Spam)", "value": recall},
            {"metric": "F1-score (Spam)", "value": f1},
            {"metric": "ROC-AUC", "value": roc_auc},
            {"metric": "Average Precision (PR)", "value": average_precision},
        ]
    ).to_csv(
        output_dir / "mnb_evaluation_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
    ]
    metric_values = [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
    ]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5", "#5B9BD5"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(metric_names, metric_values, color=colors)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Gia tri")
    ax.set_title(
        "Bang ket qua danh gia - Multinomial Naive Bayes",
        pad=24,
    )
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f"{value:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_dir / "mnb_metrics_bar_chart.png", dpi=180)
    plt.close()


def phrase_f1_scorer(estimator, texts, labels):
    vectorizer = estimator.named_steps["tfidf"]
    model = estimator.named_steps["mnb"]
    matrix = vectorizer.transform(texts)
    evidence_mask = has_phrase_evidence(matrix, vectorizer)
    if not evidence_mask.any():
        return 0.0

    positive_index = list(model.classes_).index(POS_LABEL)
    probabilities = model.predict_proba(matrix)[:, positive_index]
    predictions = (probabilities >= 0.5).astype(int)
    return f1_score(
        labels[evidence_mask],
        predictions[evidence_mask],
        pos_label=POS_LABEL,
        zero_division=0,
    )


def select_threshold_for_accuracy(
    y_true,
    probabilities,
    evidence_mask,
    min_precision=MIN_SPAM_PRECISION,
):
    y_evidence = y_true[evidence_mask]
    probabilities_evidence = probabilities[evidence_mask]
    if len(y_evidence) == 0:
        raise ValueError(
            "No validation messages contain a known multi-word phrase"
        )

    precision, recall, thresholds = precision_recall_curve(
        y_evidence,
        probabilities_evidence,
        pos_label=POS_LABEL,
    )
    if len(thresholds) == 0:
        raise ValueError("Cannot select a threshold from validation scores")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    eligible_indices = [
        index for index in range(len(thresholds))
        if precision[index] >= min_precision
    ]
    precision_constraint_met = bool(eligible_indices)
    if not eligible_indices:
        eligible_indices = list(range(len(thresholds)))

    best_index = max(
        eligible_indices,
        key=lambda index: (
            accuracy_score(
                y_evidence,
                probabilities_evidence >= thresholds[index],
            ),
            precision[index],
            f1_values[index],
            recall[index],
            -abs(thresholds[index]),
        ),
    )
    predictions = (
        probabilities_evidence >= thresholds[best_index]
    ).astype(int)
    return {
        "threshold": float(thresholds[best_index]),
        "accuracy": float(accuracy_score(y_evidence, predictions)),
        "precision": float(precision_score(
            y_evidence,
            predictions,
            pos_label=POS_LABEL,
            zero_division=0,
        )),
        "recall": float(recall_score(
            y_evidence,
            predictions,
            pos_label=POS_LABEL,
            zero_division=0,
        )),
        "f1": float(f1_score(
            y_evidence,
            predictions,
            pos_label=POS_LABEL,
            zero_division=0,
        )),
        "constraint_met": precision_constraint_met,
        "coverage": float(evidence_mask.mean()),
    }


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Split report not found: {SPLIT_FILE}")

    data = pd.read_csv(DATA_FILE)
    split = pd.read_csv(SPLIT_FILE)

    required_data = {ID_COLUMN, LABEL_COLUMN, TEXT_COLUMN}
    required_split = {ID_COLUMN, LABEL_COLUMN, "split"}

    missing_data = required_data - set(data.columns)
    missing_split = required_split - set(split.columns)
    if missing_data:
        raise ValueError(
            f"Missing columns in cleaned dataset: {missing_data}"
        )
    if missing_split:
        raise ValueError(
            f"Missing columns in split report: {missing_split}"
        )

    data[ID_COLUMN] = data[ID_COLUMN].astype(str)
    split[ID_COLUMN] = split[ID_COLUMN].astype(str)

    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate message_id in cleaned dataset")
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
        raise ValueError(
            "Dataset and split report do not contain the same messages"
        )

    if not (
        merged[f"{LABEL_COLUMN}_data"].to_numpy()
        == merged[f"{LABEL_COLUMN}_split"].to_numpy()
    ).all():
        raise ValueError("Label mismatch between source and split report")

    merged[LABEL_COLUMN] = merged[f"{LABEL_COLUMN}_split"]
    merged[TEXT_COLUMN] = (
        merged[TEXT_COLUMN].fillna("").astype(str)
    )

    split_names = set(merged["split"].unique())
    if split_names != {"train", "validation", "test"}:
        raise ValueError(
            "Split report must contain train, validation and test"
        )
    if not set(merged[LABEL_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1")

    if MANUAL_TRAINING_FILE.is_file():
        manual = pd.read_csv(MANUAL_TRAINING_FILE)
        required_manual = {TEXT_COLUMN, LABEL_COLUMN}
        missing_manual = required_manual - set(manual.columns)
        if missing_manual:
            raise ValueError(
                "Missing columns in manual training examples: "
                f"{sorted(missing_manual)}"
            )

        manual[TEXT_COLUMN] = (
            manual[TEXT_COLUMN].fillna("").astype(str).str.strip()
        )
        if manual[TEXT_COLUMN].eq("").any():
            raise ValueError("Manual training examples cannot contain empty text")

        manual_labels = pd.to_numeric(
            manual[LABEL_COLUMN],
            errors="raise",
        )
        if not manual_labels.isin({0, 1}).all():
            raise ValueError("Manual training labels must contain only 0 or 1")
        manual[LABEL_COLUMN] = manual_labels.astype(int)

        normalized_manual = manual[TEXT_COLUMN].map(
            normalize_vietnamese_text
        ).str.strip().str.lower()
        normalized_source = set(
            merged[TEXT_COLUMN]
            .map(normalize_vietnamese_text)
            .str.strip()
            .str.lower()
        )
        if normalized_manual.duplicated().any():
            raise ValueError("Duplicate text in manual training examples")
        if normalized_manual.isin(normalized_source).any():
            raise ValueError(
                "A manual training example duplicates a source message; "
                "remove it to avoid split leakage"
            )

        manual_ids = [
            f"manual_{index:05d}"
            for index in range(1, len(manual) + 1)
        ]
        if merged[ID_COLUMN].isin(manual_ids).any():
            raise ValueError("Manual training message IDs conflict with source data")
        manual_rows = pd.DataFrame(
            {
                ID_COLUMN: manual_ids,
                LABEL_COLUMN: manual[LABEL_COLUMN].to_numpy(),
                TEXT_COLUMN: manual[TEXT_COLUMN].to_numpy(),
                "split": "train",
            }
        )
        merged = pd.concat(
            [merged, manual_rows],
            ignore_index=True,
            sort=False,
        )

    return merged


def main():
    print("Project directory:", PROJECT_DIR)
    print("Dataset:", DATA_FILE)
    print("Split report:", SPLIT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("MULTINOMIAL NAIVE BAYES - TRAINING")
    print("=" * 60)

    data = load_data()
    print("Total messages:", len(data))
    print(data["split"].value_counts())

    train_df = data[data["split"] == "train"].copy()
    val_df = data[data["split"] == "validation"].copy()
    test_df = data[data["split"] == "test"].copy()

    X_train_text = train_df[TEXT_COLUMN].to_numpy()
    y_train = train_df[LABEL_COLUMN].to_numpy(dtype=int)
    X_val_text = val_df[TEXT_COLUMN].to_numpy()
    y_val = val_df[LABEL_COLUMN].to_numpy(dtype=int)
    X_test_text = test_df[TEXT_COLUMN].to_numpy()
    y_test = test_df[LABEL_COLUMN].to_numpy(dtype=int)

    print("\nTrain:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    vectorizer_configs = [
        {"analyzer": "word", "ngram_range": (1, 2)},
        {"analyzer": "word", "ngram_range": (1, 3)},
        {"analyzer": "word", "ngram_range": (2, 2)},
        {"analyzer": "word", "ngram_range": (2, 3)},
        {"analyzer": "word", "ngram_range": (2, 4)},
    ]
    alpha_values = [0.01, 0.05, 0.1, 0.5]
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("\nSelecting vectorizer, alpha and threshold by validation accuracy...")
    print("Spam precision must be at least 90% when a qualifying threshold exists.")
    print("Train CV scores break ties; the test split is reserved for final evaluation.")
    experiments = []
    best_candidate = None

    for vectorizer_config in vectorizer_configs:
        for alpha in alpha_values:
            vectorizer = build_vectorizer(vectorizer_config)
            pipeline = Pipeline(
                [
                    ("tfidf", vectorizer),
                    ("mnb", MultinomialNB(alpha=alpha)),
                ]
            )
            cv_results = cross_validate(
                pipeline,
                X_train_text,
                y_train,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "f1_spam": phrase_f1_scorer,
                },
                n_jobs=1,
            )

            fitted_vectorizer = build_vectorizer(vectorizer_config)
            X_train = fitted_vectorizer.fit_transform(X_train_text)
            X_val = fitted_vectorizer.transform(X_val_text)
            model = MultinomialNB(alpha=alpha).fit(X_train, y_train)
            positive_index = np.where(
                model.classes_ == POS_LABEL
            )[0][0]
            val_probabilities = model.predict_proba(X_val)[
                :, positive_index
            ]
            val_has_phrase_evidence = has_phrase_evidence(
                X_val,
                fitted_vectorizer,
            )
            threshold_result = select_threshold_for_accuracy(
                y_val,
                val_probabilities,
                val_has_phrase_evidence,
                MIN_SPAM_PRECISION,
            )
            val_predictions_at_half = (
                val_probabilities >= 0.5
            ).astype(int)

            result = {
                "analyzer": vectorizer_config["analyzer"],
                "ngram_range": list(vectorizer_config["ngram_range"]),
                "alpha": alpha,
                "cv_accuracy_mean": float(
                    cv_results["test_accuracy"].mean()
                ),
                "cv_accuracy_std": float(
                    cv_results["test_accuracy"].std()
                ),
                "cv_f1_spam_mean": float(
                    cv_results["test_f1_spam"].mean()
                ),
                "cv_f1_spam_std": float(
                    cv_results["test_f1_spam"].std()
                ),
                "validation_accuracy_at_0_5": float(
                    accuracy_score(y_val, val_predictions_at_half)
                ),
                "validation_f1_spam": threshold_result["f1"],
                "validation_precision_spam": threshold_result["precision"],
                "validation_recall_spam": threshold_result["recall"],
                "validation_threshold": threshold_result["threshold"],
                "vocabulary_size": len(fitted_vectorizer.vocabulary_),
            }
            experiments.append(result)
            print(
                f'{result["analyzer"]} {result["ngram_range"]} '
                f'alpha={alpha}: CV F1 '
                f'{result["cv_f1_spam_mean"]:.4f} '
                f'+/- {result["cv_f1_spam_std"]:.4f}, '
                f'validation F1 {result["validation_f1_spam"]:.4f}'
            )

            rank = (
                threshold_result["accuracy"],
                result["validation_precision_spam"],
                result["cv_accuracy_mean"],
                result["cv_f1_spam_mean"],
                result["validation_recall_spam"],
                -alpha,
            )
            if best_candidate is None or rank > best_candidate["rank"]:
                best_candidate = {
                    "result": result,
                    "rank": rank,
                    "vectorizer": fitted_vectorizer,
                    "model": model,
                    "val_probabilities": val_probabilities,
                    "X_train": X_train,
                    "X_val": X_val,
                    "val_has_phrase_evidence": val_has_phrase_evidence,
                    "threshold_result": threshold_result,
                    "vectorizer_config": vectorizer_config,
                }

    best_result = best_candidate["result"]
    best_vectorizer = best_candidate["vectorizer"]
    best_model = best_candidate["model"]
    X_train = best_candidate["X_train"]
    X_val = best_candidate["X_val"]
    X_test = best_vectorizer.transform(X_test_text)
    best_alpha = best_result["alpha"]
    best_config = best_candidate["vectorizer_config"]

    val_has_phrase_evidence = best_candidate["val_has_phrase_evidence"]
    threshold_result = best_candidate["threshold_result"]
    best_threshold = threshold_result["threshold"]
    best_result.update(
        {
            "threshold": best_threshold,
            "validation_accuracy": threshold_result["accuracy"],
            "validation_precision_spam": threshold_result["precision"],
            "validation_recall_spam": threshold_result["recall"],
            "validation_f1_spam": threshold_result["f1"],
            "validation_coverage": threshold_result["coverage"],
            "precision_constraint_met": threshold_result["constraint_met"],
        }
    )

    val_predictions = (best_candidate["val_probabilities"] >= best_threshold).astype(int)
    best_result["validation_accuracy"] = float(
        accuracy_score(
            y_val[val_has_phrase_evidence],
            val_predictions[val_has_phrase_evidence],
        )
    )

    pd.DataFrame(experiments).to_csv(
        OUTPUT_DIR / "validation_experiments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 60)
    print("BEST MODEL SELECTED")
    print("=" * 60)
    print("Analyzer:", best_config["analyzer"])
    print("N-gram range:", best_config["ngram_range"])
    print("Alpha:", best_alpha)
    print("Threshold:", best_threshold)
    print("3-fold CV F1:", best_result["cv_f1_spam_mean"])
    print("3-fold CV accuracy:", best_result["cv_accuracy_mean"])
    print("Validation accuracy:", best_result["validation_accuracy"])
    print("Validation phrase coverage:", best_result["validation_coverage"])
    print("Validation precision:", best_result["validation_precision_spam"])
    print("Validation recall:", best_result["validation_recall_spam"])
    print("Validation F1:", best_result["validation_f1_spam"])

    print("\nFINAL TEST EVALUATION")
    positive_index = np.where(best_model.classes_ == POS_LABEL)[0][0]
    test_spam_probabilities = best_model.predict_proba(X_test)[
        :, positive_index
    ]
    test_has_phrase_evidence = has_phrase_evidence(
        X_test,
        best_vectorizer,
    )
    test_predictions = (
        test_spam_probabilities >= best_threshold
    ).astype(int)
    test_predictions[test_has_phrase_evidence == 0] = 0

    evaluated_y = y_test[test_has_phrase_evidence]
    evaluated_predictions = test_predictions[test_has_phrase_evidence]
    if len(evaluated_y) == 0:
        raise ValueError("No test messages contain a known phrase")

    accuracy = accuracy_score(evaluated_y, evaluated_predictions)
    precision = precision_score(
        evaluated_y,
        evaluated_predictions,
        pos_label=POS_LABEL,
        zero_division=0,
    )
    recall = recall_score(
        evaluated_y,
        evaluated_predictions,
        pos_label=POS_LABEL,
        zero_division=0,
    )
    f1 = f1_score(
        evaluated_y,
        evaluated_predictions,
        pos_label=POS_LABEL,
        zero_division=0,
    )
    roc_auc = roc_auc_score(y_test, test_spam_probabilities)
    average_precision = average_precision_score(
        (y_test == POS_LABEL).astype(int),
        test_spam_probabilities,
    )
    cm = confusion_matrix(
        evaluated_y,
        evaluated_predictions,
        labels=[0, 1],
    )

    print("\nAccuracy:", accuracy)
    print("Precision Spam:", precision)
    print("Recall Spam:", recall)
    print("F1 Spam:", f1)
    print("ROC AUC:", roc_auc)
    print("Average Precision:", average_precision)
    print(
        "Phrase coverage:",
        f"{test_has_phrase_evidence.mean():.2%}",
        f"({test_has_phrase_evidence.sum()}/{len(test_has_phrase_evidence)})",
    )
    print(
        "Unclassified (no known multi-word phrase):",
        int((~test_has_phrase_evidence).sum()),
    )
    print("\nConfusion Matrix:")
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    save_evaluation_plots(
        OUTPUT_DIR,
        y_test,
        test_spam_probabilities,
        evaluated_predictions,
        cm,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        average_precision,
    )
    print("\nClassification Report:")
    print(
        classification_report(
            evaluated_y,
            evaluated_predictions,
            labels=[0, 1],
            target_names=["Ham", "Spam"],
            zero_division=0,
        )
    )

    joblib.dump(
        best_model,
        OUTPUT_DIR / "mnb_model.joblib",
    )
    joblib.dump(
        best_vectorizer,
        OUTPUT_DIR / "tfidf_vectorizer.joblib",
    )

    config = {
        "model": "MultinomialNB",
        "alpha": float(best_alpha),
        "threshold": float(best_threshold),
        "positive_label": int(POS_LABEL),
        "min_spam_precision": MIN_SPAM_PRECISION,
        "max_features": MAX_FEATURES,
        "analyzer": best_config["analyzer"],
        "ngram_range": list(best_config["ngram_range"]),
        "text_column": TEXT_COLUMN,
        "selection_metric": (
            "validation accuracy on messages with phrase evidence, "
            "subject to minimum Spam precision; 3-fold CV breaks ties"
        ),
        "manual_training_example_count": int(
            train_df[ID_COLUMN].astype(str).str.startswith("manual_").sum()
        ),
        "minimum_evidence_ngram_size": 2,
        "validation_accuracy": float(best_result["validation_accuracy"]),
        "cv_accuracy_mean": float(best_result["cv_accuracy_mean"]),
        "cv_f1_spam_mean": float(best_result["cv_f1_spam_mean"]),
        "validation_f1_spam": float(best_result["validation_f1_spam"]),
    }
    with open(
        OUTPUT_DIR / "model_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, ensure_ascii=False, indent=4)

    metrics = {
        "accuracy": float(accuracy),
        "precision_spam": float(precision),
        "recall_spam": float(recall),
        "f1_spam": float(f1),
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
        "true_negative_ham": int(tn),
        "false_positive_ham_as_spam": int(fp),
        "false_negative_spam_as_ham": int(fn),
        "true_positive_spam": int(tp),
        "alpha": float(best_alpha),
        "threshold": float(best_threshold),
        "analyzer": best_config["analyzer"],
        "ngram_range": list(best_config["ngram_range"]),
        "cv_accuracy_mean": float(best_result["cv_accuracy_mean"]),
        "cv_f1_spam_mean": float(best_result["cv_f1_spam_mean"]),
        "validation_accuracy": float(best_result["validation_accuracy"]),
        "validation_f1_spam": float(best_result["validation_f1_spam"]),
        "validation_phrase_coverage": float(best_result["validation_coverage"]),
        "test_phrase_coverage": float(test_has_phrase_evidence.mean()),
    }
    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    pd.DataFrame(
        cm,
        index=["Actual_Ham", "Actual_Spam"],
        columns=["Predicted_Ham", "Predicted_Spam"],
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    test_predictions_df = pd.DataFrame(
        {
            "message_id": test_df[ID_COLUMN].to_numpy(),
            "actual_label": y_test,
            "predicted_label": pd.array(
                [
                    prediction if has_evidence else pd.NA
                    for prediction, has_evidence in zip(
                        test_predictions,
                        test_has_phrase_evidence,
                    )
                ],
                dtype="Int64",
            ),
            "evidence_sufficient": test_has_phrase_evidence,
            "spam_probability": test_spam_probabilities,
            "threshold": best_threshold,
        }
    )
    test_predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 60)
    print("MNB TRAINING COMPLETED")
    print("=" * 60)
    print("Output directory:", OUTPUT_DIR)
    print("Model: mnb_model.joblib")
    print("Vectorizer: tfidf_vectorizer.joblib")
    print("Metrics: test_metrics.json")
    print("Experiments: validation_experiments.csv")


if __name__ == "__main__":
    main()
