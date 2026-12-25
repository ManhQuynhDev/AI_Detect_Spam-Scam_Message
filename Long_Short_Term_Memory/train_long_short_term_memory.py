import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model_postprocessing import apply_risk_override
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
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Multinomial_Naive_Bayes.text_normalization import (
    normalize_vietnamese_text,
)

DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = OUTPUT_DIR / "lstm_model.pt"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"
VOCABULARY_PATH = OUTPUT_DIR / "vocabulary.json"

TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
POSITIVE_LABEL = 1
PAD_TOKEN = "<PAD>"
UNKNOWN_TOKEN = "<UNK>"
PAD_ID = 0
UNKNOWN_ID = 1
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 160
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 25
EARLY_STOPPING_PATIENCE = 4
RANDOM_STATE = 42
CV_FOLDS = 3
TOKEN_PATTERN = re.compile(
    r"\[[^\]]+\]|https?://[^\s]+|www\.[^\s]+|"
    r"[^\W_]+(?:[_'-][^\W_]+)*|[^\w\s]",
    flags=re.UNICODE | re.IGNORECASE,
)

MODEL_CONFIGURATIONS = (
    {"embedding_dim": 64, "hidden_size": 64, "dropout": 0.3},
    {"embedding_dim": 64, "hidden_size": 128, "dropout": 0.3},
    {"embedding_dim": 128, "hidden_size": 64, "dropout": 0.3},
    {"embedding_dim": 128, "hidden_size": 128, "dropout": 0.3},
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(device_name)


def tokenize_text(text):
    normalized = normalize_vietnamese_text(str(text)).lower()
    return TOKEN_PATTERN.findall(normalized)


def load_data():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(f"Split report not found: {SPLIT_FILE}")

    data = pd.read_csv(DATA_FILE)
    split = pd.read_csv(SPLIT_FILE)
    missing_data = {ID_COLUMN, LABEL_COLUMN, TEXT_COLUMN} - set(data.columns)
    missing_split = {ID_COLUMN, LABEL_COLUMN, "split"} - set(split.columns)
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

    merged[LABEL_COLUMN] = merged[f"{LABEL_COLUMN}_split"].astype(int)
    merged[TEXT_COLUMN] = merged[TEXT_COLUMN].fillna("").astype(str)
    if set(merged[LABEL_COLUMN].unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 (Ham) and 1 (Spam/Scam)")
    if set(merged["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Split report must contain train, validation and test")
    if merged[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError("Dataset contains empty messages")
    return merged


def build_vocabulary(texts):
    token_counts = Counter(
        token
        for text in texts
        for token in tokenize_text(text)
    )
    ordered_tokens = sorted(
        token_counts,
        key=lambda token: (-token_counts[token], token),
    )[: MAX_VOCAB_SIZE - 2]
    return {
        PAD_TOKEN: PAD_ID,
        UNKNOWN_TOKEN: UNKNOWN_ID,
        **{
            token: index
            for index, token in enumerate(ordered_tokens, start=2)
        },
    }


def choose_max_length(texts):
    lengths = [max(1, len(tokenize_text(text))) for text in texts]
    percentile_length = int(np.ceil(np.percentile(lengths, 95)))
    return min(MAX_SEQUENCE_LENGTH, max(16, percentile_length))


def encode_texts(texts, vocabulary, max_length):
    sequences = np.full((len(texts), max_length), PAD_ID, dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    for row_index, text in enumerate(texts):
        tokens = tokenize_text(text)
        token_ids = [
            vocabulary.get(token, UNKNOWN_ID)
            for token in tokens[:max_length]
        ]
        if not token_ids:
            token_ids = [UNKNOWN_ID]
        lengths[row_index] = len(token_ids)
        sequences[row_index, : len(token_ids)] = token_ids
    return sequences, lengths


class EncodedMessages(Dataset):
    def __init__(self, sequences, lengths, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sequences[index], self.lengths[index], self.labels[index]


class TextLSTM(nn.Module):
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
            padding_idx=PAD_ID,
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, token_ids, lengths):
        embedded = self.embedding_dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden_state, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden_state[-1]))


def make_loader(sequences, lengths, labels, batch_size, shuffle):
    return DataLoader(
        EncodedMessages(sequences, lengths, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def calculate_class_weights(labels, device):
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError("Each training split must contain both labels")
    weights = len(labels) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probabilities = []
    labels = []
    with torch.no_grad():
        for token_ids, lengths, batch_labels in loader:
            token_ids = token_ids.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            logits = model(token_ids, lengths)
            total_loss += criterion(logits, batch_labels).item() * len(batch_labels)
            probabilities.append(
                torch.softmax(logits, dim=1)[:, POSITIVE_LABEL].cpu()
            )
            labels.append(batch_labels.cpu())
    return (
        total_loss / len(loader.dataset),
        torch.cat(probabilities).numpy(),
        torch.cat(labels).numpy(),
    )


def fit_model(
    model,
    train_sequences,
    train_lengths,
    train_labels,
    device,
    epochs,
    batch_size,
    validation_data=None,
    patience=None,
):
    train_loader = make_loader(
        train_sequences,
        train_lengths,
        train_labels,
        batch_size,
        shuffle=True,
    )
    class_weights = calculate_class_weights(train_labels, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    validation_loader = None
    if validation_data is not None:
        validation_loader = make_loader(
            validation_data[0],
            validation_data[1],
            validation_data[2],
            batch_size,
            shuffle=False,
        )

    best_loss = float("inf")
    best_epoch = epochs
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for token_ids, lengths, batch_labels in train_loader:
            token_ids = token_ids.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(token_ids, lengths), batch_labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if validation_loader is None:
            continue

        validation_loss, _, _ = evaluate_model(
            model,
            validation_loader,
            criterion,
            device,
        )
        if not np.isfinite(validation_loss):
            raise ValueError("Validation loss became non-finite during training")
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, best_loss


def build_model(vocabulary_size, configuration):
    return TextLSTM(
        vocabulary_size=vocabulary_size,
        embedding_dim=configuration["embedding_dim"],
        hidden_size=configuration["hidden_size"],
        dropout=configuration["dropout"],
    )


def select_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        labels,
        probabilities,
        pos_label=POSITIVE_LABEL,
    )
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from empty scores")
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
    return float(thresholds[best_index])


def predict_probabilities(model, sequences, lengths, batch_size, device):
    loader = make_loader(
        sequences,
        lengths,
        np.zeros(len(sequences), dtype=np.int64),
        batch_size,
        shuffle=False,
    )
    model.eval()
    probabilities = []
    with torch.no_grad():
        for token_ids, batch_lengths, _ in loader:
            logits = model(
                token_ids.to(device, non_blocking=True),
                batch_lengths,
            )
            probabilities.append(
                torch.softmax(logits, dim=1)[:, POSITIVE_LABEL].cpu()
            )
    return torch.cat(probabilities).numpy()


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
        seed_everything(RANDOM_STATE + fold_index)
        fold_vocabulary = build_vocabulary(texts[train_indices])
        train_sequences, train_lengths = encode_texts(
            texts[train_indices],
            fold_vocabulary,
            max_length,
        )
        validation_sequences, validation_lengths = encode_texts(
            texts[validation_indices],
            fold_vocabulary,
            max_length,
        )
        model = build_model(len(fold_vocabulary), configuration).to(device)
        fit_model(
            model,
            train_sequences,
            train_lengths,
            labels[train_indices],
            device,
            epochs,
            batch_size,
        )
        probabilities[validation_indices] = predict_probabilities(
            model,
            validation_sequences,
            validation_lengths,
            batch_size,
            device,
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

    device = resolve_device(device_name)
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
    sequences, lengths = encode_texts([message], vocabulary, max_length)
    probability = float(
        predict_probabilities(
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
    seed_everything(RANDOM_STATE)
    device = resolve_device(device_name)
    data = load_data()
    train_df = data[data["split"] == "train"]
    validation_df = data[data["split"] == "validation"]
    test_df = data[data["split"] == "test"]
    train_text = train_df[TEXT_COLUMN].to_numpy()
    train_labels = train_df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    validation_text = validation_df[TEXT_COLUMN].to_numpy()
    validation_labels = validation_df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    test_text = test_df[TEXT_COLUMN].to_numpy()
    test_labels = test_df[LABEL_COLUMN].to_numpy(dtype=np.int64)

    vocabulary = build_vocabulary(train_text)
    max_length = choose_max_length(train_text)
    train_sequences, train_lengths = encode_texts(
        train_text,
        vocabulary,
        max_length,
    )
    validation_sequences, validation_lengths = encode_texts(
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
        seed_everything(RANDOM_STATE)
        model = build_model(len(vocabulary), configuration).to(device)
        best_epoch, best_validation_loss = fit_model(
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
            patience=EARLY_STOPPING_PATIENCE,
        )
        validation_probabilities = predict_probabilities(
            model,
            validation_sequences,
            validation_lengths,
            batch_size,
            device,
        )
        threshold = select_threshold(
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
    decision_threshold = select_threshold(
        training_validation_labels,
        oof_probabilities,
    )

    vocabulary = build_vocabulary(training_validation_text)
    training_validation_sequences, training_validation_lengths = encode_texts(
        training_validation_text,
        vocabulary,
        max_length,
    )
    test_sequences, test_lengths = encode_texts(
        test_text,
        vocabulary,
        max_length,
    )
    seed_everything(RANDOM_STATE)
    model = build_model(len(vocabulary), selected_configuration).to(device)
    fit_model(
        model,
        training_validation_sequences,
        training_validation_lengths,
        training_validation_labels,
        device,
        selected_epochs,
        batch_size,
    )
    test_probabilities = predict_probabilities(
        model,
        test_sequences,
        test_lengths,
        batch_size,
        device,
    )
    test_predictions = (test_probabilities >= decision_threshold).astype(np.int64)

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
                "model": "TextLSTM",
                "architecture": {
                    "embedding_dim": int(selected_configuration["embedding_dim"]),
                    "hidden_size": int(selected_configuration["hidden_size"]),
                    "dropout": float(selected_configuration["dropout"]),
                },
                "max_length": int(max_length),
                "decision_threshold": float(decision_threshold),
                "positive_label": POSITIVE_LABEL,
                "vocabulary_size": int(len(vocabulary)),
                "tokenization": (
                    "regex tokenization after Vietnamese diacritic normalization; "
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

    print("\nSelected architecture:", selected_configuration)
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
        description="Train and use a word-tokenized LSTM Spam/Scam classifier."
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
        default=MAX_EPOCHS,
        help="Maximum epochs per validation experiment.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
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