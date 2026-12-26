import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model_postprocessing import apply_risk_override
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
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Long_Short_Term_Memory import train_long_short_term_memory as sequence_training


OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "bilstm_model.pt"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"
VOCABULARY_PATH = OUTPUT_DIR / "vocabulary.json"

POSITIVE_LABEL = sequence_training.POSITIVE_LABEL
TEXT_COLUMN = sequence_training.TEXT_COLUMN
LABEL_COLUMN = sequence_training.LABEL_COLUMN
ID_COLUMN = sequence_training.ID_COLUMN
RANDOM_STATE = sequence_training.RANDOM_STATE
CV_FOLDS = sequence_training.CV_FOLDS
MODEL_CONFIGURATIONS = (
    {"embedding_dim": 64, "hidden_size": 64, "dropout": 0.3},
    {"embedding_dim": 64, "hidden_size": 128, "dropout": 0.3},
    {"embedding_dim": 128, "hidden_size": 64, "dropout": 0.3},
    {"embedding_dim": 128, "hidden_size": 128, "dropout": 0.3},
)


class BidirectionalTextLSTM(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_dim,
        hidden_size,
        dropout=0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dim,
            padding_idx=sequence_training.PAD_ID,
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 2)

    def forward(self, token_ids, lengths):
        embedded = self.embedding_dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden_state, _) = self.lstm(packed)
        bidirectional_state = torch.cat(
            [hidden_state[-2], hidden_state[-1]],
            dim=1,
        )
        return self.classifier(self.dropout(bidirectional_state))


def save_evaluation_outputs(
    output_dir,
    y_true,
    probabilities,
    predicted_labels,
    cm,
    metrics,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy = metrics["accuracy"]
    precision = metrics["precision_spam"]
    recall = metrics["recall_spam"]
    f1 = metrics["f1_spam"]
    roc_auc = metrics["roc_auc"]
    average_precision = metrics["average_precision"]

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
        output_dir / "bilstm_evaluation_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    metric_values = [accuracy, precision, recall, f1, roc_auc]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5", "#5B9BD5"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(metric_names, metric_values, color=colors)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Gia tri")
    ax.set_title(
        "Bang ket qua danh gia - Bidirectional LSTM",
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
    fig.tight_layout()
    fig.savefig(output_dir / "bilstm_metrics_bar_chart.png", dpi=180)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"BiLSTM (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ngau nhien")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Duong cong ROC - Bidirectional LSTM")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "bilstm_roc_curve.png", dpi=180)
    plt.close(fig)

    pr_precision, pr_recall, _ = precision_recall_curve(
        y_true,
        probabilities,
        pos_label=POSITIVE_LABEL,
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        pr_recall,
        pr_precision,
        label=f"BiLSTM (AP = {average_precision:.4f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Duong cong Precision-Recall - Bidirectional LSTM")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "bilstm_pr_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["HAM", "SPAM/SCAM"],
    ).plot(cmap="Blues", values_format="d", ax=ax)
    ax.set_title("Confusion Matrix - Bidirectional LSTM")
    fig.tight_layout()
    fig.savefig(output_dir / "bilstm_confusion_matrix.png", dpi=180)
    plt.close(fig)


def build_model(vocabulary_size, configuration):
    return BidirectionalTextLSTM(
        vocabulary_size=vocabulary_size,
        embedding_dim=configuration["embedding_dim"],
        hidden_size=configuration["hidden_size"],
        dropout=configuration["dropout"],
    )


def cross_validated_probabilities(
    texts,
    labels,
    max_length,
    configuration,
    epochs,
    batch_size,
    device,
):
    probabilities = np.empty(len(labels), dtype=np.float64)
    folds = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    for fold_index, (train_indices, validation_indices) in enumerate(
        folds.split(texts, labels)
    ):
        sequence_training.seed_everything(RANDOM_STATE + fold_index)
        fold_vocabulary = sequence_training.build_vocabulary(
            texts[train_indices]
        )
        train_sequences, train_lengths = sequence_training.encode_texts(
            texts[train_indices],
            fold_vocabulary,
            max_length,
        )
        validation_sequences, validation_lengths = sequence_training.encode_texts(
            texts[validation_indices],
            fold_vocabulary,
            max_length,
        )
        model = build_model(len(fold_vocabulary), configuration).to(device)
        sequence_training.fit_model(
            model,
            train_sequences,
            train_lengths,
            labels[train_indices],
            device,
            epochs,
            batch_size,
        )
        probabilities[validation_indices] = (
            sequence_training.predict_probabilities(
                model,
                validation_sequences,
                validation_lengths,
                batch_size,
                device,
            )
        )
    return probabilities


def load_trained_model(model_dir=OUTPUT_DIR, device_name="auto"):
    model_dir = Path(model_dir)
    model_path = model_dir / MODEL_PATH.name
    config_path = model_dir / CONFIG_PATH.name
    vocabulary_path = model_dir / VOCABULARY_PATH.name
    for path in (model_path, config_path, vocabulary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Trained model file not found: {path}")

    device = sequence_training.resolve_device(device_name)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)
    threshold = float(config["decision_threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be finite and between 0 and 1")

    model = build_model(len(vocabulary), config["architecture"]).to(device)
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return (
        model,
        vocabulary,
        int(config["max_length"]),
        threshold,
        device,
    )


def predict_message(
    message,
    model,
    vocabulary,
    max_length,
    threshold,
    device,
):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")
    sequences, lengths = sequence_training.encode_texts(
        [message],
        vocabulary,
        max_length,
    )
    probability = float(
        sequence_training.predict_probabilities(
            model,
            sequences,
            lengths,
            batch_size=1,
            device=device,
        )[0]
    )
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


def train_and_evaluate(epochs, batch_size, device_name):
    sequence_training.seed_everything(RANDOM_STATE)
    device = sequence_training.resolve_device(device_name)
    data = sequence_training.load_data()
    train_df = data[data["split"] == "train"]
    validation_df = data[data["split"] == "validation"]
    test_df = data[data["split"] == "test"]
    train_text = train_df[TEXT_COLUMN].to_numpy()
    train_labels = train_df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    validation_text = validation_df[TEXT_COLUMN].to_numpy()
    validation_labels = validation_df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    test_text = test_df[TEXT_COLUMN].to_numpy()
    test_labels = test_df[LABEL_COLUMN].to_numpy(dtype=np.int64)

    vocabulary = sequence_training.build_vocabulary(train_text)
    max_length = sequence_training.choose_max_length(train_text)
    train_sequences, train_lengths = sequence_training.encode_texts(
        train_text,
        vocabulary,
        max_length,
    )
    validation_sequences, validation_lengths = sequence_training.encode_texts(
        validation_text,
        vocabulary,
        max_length,
    )

    print("Device:", device)
    print("Vocabulary size:", len(vocabulary))
    print("Sequence length:", max_length)
    print(
        "Train/validation/test:",
        len(train_df),
        len(validation_df),
        len(test_df),
    )
    experiments = []
    best_candidate = None

    for configuration in MODEL_CONFIGURATIONS:
        sequence_training.seed_everything(RANDOM_STATE)
        model = build_model(len(vocabulary), configuration).to(device)
        best_epoch, best_validation_loss = sequence_training.fit_model(
            model,
            train_sequences,
            train_lengths,
            train_labels,
            device,
            epochs,
            batch_size,
            validation_data=(
                validation_sequences,
                validation_lengths,
                validation_labels,
            ),
            patience=sequence_training.EARLY_STOPPING_PATIENCE,
        )
        validation_probabilities = sequence_training.predict_probabilities(
            model,
            validation_sequences,
            validation_lengths,
            batch_size,
            device,
        )
        threshold = sequence_training.select_threshold(
            validation_labels,
            validation_probabilities,
        )
        validation_predictions = (
            validation_probabilities >= threshold
        ).astype(np.int64)
        result = {
            "embedding_dim": configuration["embedding_dim"],
            "hidden_size": configuration["hidden_size"],
            "dropout": configuration["dropout"],
            "best_epoch": best_epoch,
            "best_validation_loss": float(best_validation_loss),
            "validation_threshold": threshold,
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
            -best_validation_loss,
        )
        if best_candidate is None or rank > best_candidate["rank"]:
            best_candidate = {
                "configuration": configuration,
                "epochs": best_epoch,
                "rank": rank,
                "result": result,
            }
        print(
            "embedding_dim={}, hidden_size={}: validation F1={:.4f}, "
            "precision={:.4f}, recall={:.4f}, best_epoch={}".format(
                configuration["embedding_dim"],
                configuration["hidden_size"],
                result["validation_f1_spam"],
                result["validation_precision_spam"],
                result["validation_recall_spam"],
                best_epoch,
            )
        )

    selected_configuration = best_candidate["configuration"]
    selected_epochs = best_candidate["epochs"]
    training_validation_text = np.concatenate([train_text, validation_text])
    training_validation_labels = np.concatenate(
        [train_labels, validation_labels]
    )
    oof_probabilities = cross_validated_probabilities(
        training_validation_text,
        training_validation_labels,
        max_length,
        selected_configuration,
        selected_epochs,
        batch_size,
        device,
    )
    decision_threshold = sequence_training.select_threshold(
        training_validation_labels,
        oof_probabilities,
    )

    vocabulary = sequence_training.build_vocabulary(training_validation_text)
    training_validation_sequences, training_validation_lengths = (
        sequence_training.encode_texts(
            training_validation_text,
            vocabulary,
            max_length,
        )
    )
    test_sequences, test_lengths = sequence_training.encode_texts(
        test_text,
        vocabulary,
        max_length,
    )
    sequence_training.seed_everything(RANDOM_STATE)
    model = build_model(len(vocabulary), selected_configuration).to(device)
    sequence_training.fit_model(
        model,
        training_validation_sequences,
        training_validation_lengths,
        training_validation_labels,
        device,
        selected_epochs,
        batch_size,
    )
    test_probabilities = sequence_training.predict_probabilities(
        model,
        test_sequences,
        test_lengths,
        batch_size,
        device,
    )
    test_predictions = (test_probabilities >= decision_threshold).astype(np.int64)
    test_confusion = confusion_matrix(
        test_labels,
        test_predictions,
        labels=[0, 1],
    )
    tn, fp, fn, tp = test_confusion.ravel()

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
        "true_negative_ham": int(tn),
        "false_positive_ham_as_spam": int(fp),
        "false_negative_spam_as_ham": int(fn),
        "true_positive_spam": int(tp),
        "embedding_dim": int(selected_configuration["embedding_dim"]),
        "hidden_size": int(selected_configuration["hidden_size"]),
        "dropout": float(selected_configuration["dropout"]),
        "epochs": int(selected_epochs),
        "decision_threshold": float(decision_threshold),
        "vocabulary_size": int(len(vocabulary)),
        "max_length": int(max_length),
        "train_count": int(len(train_df)),
        "validation_count": int(len(validation_df)),
        "test_count": int(len(test_df)),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, MODEL_PATH)
    with VOCABULARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(vocabulary, file, ensure_ascii=False, indent=2)
    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": "BidirectionalTextLSTM",
                "architecture": {
                    "embedding_dim": int(selected_configuration["embedding_dim"]),
                    "hidden_size": int(selected_configuration["hidden_size"]),
                    "dropout": float(selected_configuration["dropout"]),
                    "bidirectional": True,
                },
                "max_length": int(max_length),
                "decision_threshold": float(decision_threshold),
                "positive_label": POSITIVE_LABEL,
                "vocabulary_size": int(len(vocabulary)),
                "tokenization": (
                    "same tokenization and normalization as unidirectional LSTM; "
                    "vocabulary learned from train and validation only"
                ),
                "selection_metric": (
                    "validation Spam/Scam F1; final threshold selected from "
                    "3-fold out-of-fold train+validation probabilities"
                ),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    pd.DataFrame(experiments).to_csv(
        OUTPUT_DIR / "validation_experiments.csv",
        index=False,
        encoding="utf-8-sig",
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
    save_evaluation_outputs(
        OUTPUT_DIR,
        test_labels,
        test_probabilities,
        test_predictions,
        test_confusion,
        metrics,
    )

    print("\nSelected BiLSTM architecture:", selected_configuration)
    print("Training epochs:", selected_epochs)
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
        description="Train and use a word-tokenized Bidirectional LSTM classifier."
    )
    parser.add_argument(
        "--text",
        help="Classify one message using the trained model instead of training.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training or inference device (default: auto).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=sequence_training.MAX_EPOCHS,
        help="Maximum epochs per validation experiment.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=sequence_training.BATCH_SIZE,
        help="Training and evaluation batch size.",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.text is None:
        train_and_evaluate(args.epochs, args.batch_size, args.device)
    else:
        loaded = load_trained_model(device_name=args.device)
        print(
            json.dumps(
                predict_message(args.text, *loaded),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()