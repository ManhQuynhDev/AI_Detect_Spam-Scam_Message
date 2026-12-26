import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_FILE = PROJECT_DIR / "output" / "cleaned_dataset.csv"
SPLIT_FILE = PROJECT_DIR / "output" / "splits" / "split_report.csv"
OUTPUT_DIR = PROJECT_DIR / "output" / "phobert_mlp"

MODEL_NAME = "vinai/phobert-base-v2"
TEXT_COLUMN = "text_clean"
LABEL_COLUMN = "label"
ID_COLUMN = "message_id"
LABEL_NAMES = {0: "HAM", 1: "SPAM"}
POSITIVE_LABEL = 1

try:
    from underthesea import word_tokenize as vietnamese_word_tokenize
except ImportError:
    vietnamese_word_tokenize = None

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None

if vietnamese_word_tokenize is not None:
    WORD_SEGMENTER = "underthesea.word_tokenize"
elif ViTokenizer is not None:
    WORD_SEGMENTER = "pyvi.ViTokenizer"
else:
    WORD_SEGMENTER = "raw_text"


def tokenize_vietnamese(text, **kwargs):
    if vietnamese_word_tokenize is not None:
        return vietnamese_word_tokenize(text, format="text")
    if ViTokenizer is not None:
        return ViTokenizer.tokenize(text)
    return text


class PhoBERTMLP(torch.nn.Module):
    def __init__(
        self,
        model_name,
        mlp_hidden_size=None,
        dropout=0.3,
        pooling="cls",
        encoder_config=None,
    ):
        super().__init__()
        if encoder_config is None:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            self.encoder = AutoModel.from_config(encoder_config)
        hidden_size = int(self.encoder.config.hidden_size)
        mlp_hidden_size = mlp_hidden_size or max(hidden_size // 2, 128)
        self.pooling = pooling
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, mlp_hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(mlp_hidden_size, 2),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state

        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            pooled = (hidden_states * mask).sum(dim=1)
            pooled = pooled / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden_states[:, 0, :]

        logits = self.classifier(self.dropout(pooled))
        result = {"logits": logits}
        if labels is not None:
            result["loss"] = torch.nn.functional.cross_entropy(
                logits,
                labels,
            )
        return result


class EncodedMessages(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = int(self.labels[index])
        return item


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    if not SPLIT_FILE.exists():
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
        raise ValueError("Dataset and split report do not contain the same messages")
    if not (
        merged[f"{LABEL_COLUMN}_data"].to_numpy()
        == merged[f"{LABEL_COLUMN}_split"].to_numpy()
    ).all():
        raise ValueError("Label mismatch between dataset and split report")

    merged[LABEL_COLUMN] = merged[f"{LABEL_COLUMN}_split"].astype(int)
    merged[TEXT_COLUMN] = merged[TEXT_COLUMN].fillna("").astype(str)
    if set(merged[LABEL_COLUMN].unique()) != set(LABEL_NAMES):
        raise ValueError("Expected binary labels 0 (HAM) and 1 (SPAM)")
    if set(merged["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Split report must contain train, validation and test")
    return merged


def encode_texts(texts, tokenizer, max_length):
    segmented_texts = [
        tokenize_vietnamese(text, format="text") if text.strip() else ""
        for text in texts
    ]
    return tokenizer(
        segmented_texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )


def make_collator(tokenizer):
    def collate(examples):
        labels = torch.tensor(
            [example["labels"] for example in examples],
            dtype=torch.long,
        )
        features = [
            {key: value for key, value in example.items() if key != "labels"}
            for example in examples
        ]
        batch = tokenizer.pad(features, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    return collate


def choose_threshold(y_true, probabilities, min_spam_precision):
    candidates = []
    threshold_values = np.unique(
        np.concatenate((np.arange(0.05, 0.951, 0.01), probabilities))
    )
    threshold_values = threshold_values[
        (threshold_values >= 0.05) & (threshold_values <= 0.95)
    ]
    for threshold in threshold_values:
        predictions = (probabilities >= threshold).astype(int)
        candidates.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_true, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, predictions)
            ),
            "matthews_correlation": float(
                matthews_corrcoef(y_true, predictions)
            ),
            "precision_spam": float(
                precision_score(
                    y_true,
                    predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            ),
            "recall_spam": float(
                recall_score(
                    y_true,
                    predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            ),
            "f1_spam": float(
                f1_score(
                    y_true,
                    predictions,
                    pos_label=POSITIVE_LABEL,
                    zero_division=0,
                )
            ),
        })

    eligible = [
        item for item in candidates
        if item["precision_spam"] >= min_spam_precision
    ]
    pool = eligible or candidates
    best = max(
        pool,
        key=lambda item: (
            item["f1_spam"],
            item["balanced_accuracy"],
            item["matthews_correlation"],
            item["precision_spam"],
            item["accuracy"],
            -abs(item["threshold"] - 0.5),
        ),
    )
    best["precision_constraint_met"] = bool(eligible)
    return best


def evaluate(model, loader, device, loss_function):
    model.eval()
    all_labels = []
    all_probabilities = []
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }
            logits = model(**inputs)["logits"]
            loss = loss_function(logits, labels)
            probabilities = torch.softmax(logits, dim=1)[:, POSITIVE_LABEL]
            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    return (
        np.asarray(all_labels, dtype=int),
        np.asarray(all_probabilities, dtype=float),
        total_loss / max(total_examples, 1),
    )


def evaluate_at_threshold(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "matthews_correlation": float(
            matthews_corrcoef(y_true, predictions)
        ),
        "precision_spam": float(
            precision_score(
                y_true,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "recall_spam": float(
            recall_score(
                y_true,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "f1_spam": float(
            f1_score(
                y_true,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(
                (y_true == POSITIVE_LABEL).astype(int),
                probabilities,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
            zero_division=0,
            output_dict=True,
        ),
    }


def save_evaluation_outputs(output_dir, y_true, probabilities, predictions, metrics):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(metrics["confusion_matrix"], dtype=int)

    pd.DataFrame(
        [
            {"metric": "Accuracy", "value": metrics["accuracy"]},
            {"metric": "Precision (Spam)", "value": metrics["precision_spam"]},
            {"metric": "Recall (Spam)", "value": metrics["recall_spam"]},
            {"metric": "F1-score (Spam)", "value": metrics["f1_spam"]},
            {"metric": "ROC-AUC", "value": metrics["roc_auc"]},
            {"metric": "Average Precision (PR)", "value": metrics["average_precision"]},
        ]
    ).to_csv(
        output_dir / "phobert_mlp_evaluation_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    names = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    values = [
        metrics["accuracy"],
        metrics["precision_spam"],
        metrics["recall_spam"],
        metrics["f1_spam"],
        metrics["roc_auc"],
    ]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5", "#5B9BD5"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(names, values, color=colors)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Gia tri")
    ax.set_title("Bang ket qua danh gia - PhoBERT-base + MLP", pad=24)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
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
    fig.savefig(output_dir / "phobert_mlp_metrics_bar_chart.png", dpi=180)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"PhoBERT+MLP (AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ngau nhien")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Duong cong ROC - PhoBERT-base + MLP")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "phobert_mlp_roc_curve.png", dpi=180)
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
        label=f"PhoBERT+MLP (AP = {metrics['average_precision']:.4f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Duong cong Precision-Recall - PhoBERT-base + MLP")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "phobert_mlp_pr_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["HAM", "SPAM/SCAM"],
    ).plot(cmap="Blues", values_format="d", ax=ax)
    ax.set_title("Confusion Matrix - PhoBERT-base + MLP")
    fig.tight_layout()
    fig.savefig(output_dir / "phobert_mlp_confusion_matrix.png", dpi=180)
    plt.close(fig)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune PhoBERT-base with an MLP classifier."
    )
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--trainable-encoder-layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--mlp-hidden-size", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--pooling",
        choices=("cls", "mean"),
        default="cls",
    )
    parser.add_argument("--min-spam-precision", type=float, default=0.80)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size and patience must be positive")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient-accumulation-steps must be positive")
    if args.max_length < 8:
        raise ValueError("max-length must be at least 8")
    if args.trainable_encoder_layers < 0:
        raise ValueError("trainable-encoder-layers cannot be negative")
    if args.mlp_hidden_size < 1:
        raise ValueError("mlp-hidden-size must be positive")
    if not 0 <= args.dropout < 1:
        raise ValueError("dropout must be between 0 and 1")
    if not 0 <= args.min_spam_precision <= 1:
        raise ValueError("min-spam-precision must be between 0 and 1")
    if not 0 <= args.label_smoothing < 1:
        raise ValueError("label-smoothing must be between 0 and 1")
    if not 0 <= args.warmup_ratio < 1:
        raise ValueError("warmup-ratio must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")

    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    set_seed(args.seed)

    print("PhoBERT model:", args.model_name)
    print("Architecture: PhoBERT-base + MLP")
    print("Pooling:", args.pooling)
    print("Device:", device)
    print("Dataset:", DATA_FILE)
    print("Output:", output_dir)
    print("Vietnamese word segmenter:", WORD_SEGMENTER)
    if WORD_SEGMENTER == "raw_text":
        print(
            "Warning: no Vietnamese word segmenter is installed; "
            "install requirements_phobert.txt for better PhoBERT input."
        )

    data = load_data()
    split_frames = {
        name: data[data["split"] == name].copy()
        for name in ("train", "validation", "test")
    }
    for name, frame in split_frames.items():
        print(f"{name.title()} samples: {len(frame)}")

    print("\nLoading tokenizer and MLP model...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
    )
    model = PhoBERTMLP(
        args.model_name,
        mlp_hidden_size=args.mlp_hidden_size,
        dropout=args.dropout,
        pooling=args.pooling,
    )

    encoder_layers = getattr(
        getattr(model.encoder, "encoder", None),
        "layer",
        None,
    )
    if encoder_layers is None:
        raise RuntimeError(
            "The selected model does not expose encoder layers "
            "for partial fine-tuning"
        )
    if args.trainable_encoder_layers > len(encoder_layers):
        raise ValueError(
            f"trainable-encoder-layers cannot exceed {len(encoder_layers)}"
        )

    model.encoder.requires_grad_(False)
    if args.trainable_encoder_layers:
        for layer in encoder_layers[-args.trainable_encoder_layers:]:
            layer.requires_grad_(True)

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(
        f"Trainable encoder layers: {args.trainable_encoder_layers}/"
        f"{len(encoder_layers)}"
    )
    print(f"Trainable parameters: {trainable_parameter_count:,}")

    max_positions = getattr(model.encoder.config, "max_position_embeddings", None)
    if max_positions and args.max_length > max_positions:
        raise ValueError(
            f"max-length {args.max_length} exceeds model limit {max_positions}"
        )

    print("Word-segmenting and tokenizing messages...")
    encoded_splits = {
        name: encode_texts(
            frame[TEXT_COLUMN].tolist(),
            tokenizer,
            args.max_length,
        )
        for name, frame in split_frames.items()
    }
    datasets = {
        name: EncodedMessages(
            encoded_splits[name],
            frame[LABEL_COLUMN].to_numpy(dtype=int),
        )
        for name, frame in split_frames.items()
    }

    collate = make_collator(tokenizer)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
    )
    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    train_labels = split_frames["train"][LABEL_COLUMN].to_numpy(dtype=int)
    class_counts = np.bincount(train_labels, minlength=2)
    if (class_counts == 0).any():
        raise ValueError("Training split must contain both classes")
    class_weights = len(train_labels) / (2.0 * class_counts)
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        ),
        label_smoothing=args.label_smoothing,
    )

    model.to(device)
    optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    optimizer_steps_per_epoch = (
        len(train_loader) + args.gradient_accumulation_steps - 1
    ) // args.gradient_accumulation_steps
    total_steps = max(args.epochs * optimizer_steps_per_epoch, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def learning_rate_scale(step):
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        remaining_steps = total_steps - step
        return max(
            0.0,
            remaining_steps / max(total_steps - warmup_steps, 1),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_scale,
    )
    use_amp = (
        args.mixed_precision
        and device.type == "cuda"
        and torch.cuda.is_available()
    )
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(output_dir)
    history = []
    best_score = None
    best_epoch = 0
    best_threshold = None
    epochs_without_improvement = 0

    print("\nStarting fine-tuning...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_examples = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_index, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }
            if batch_index == len(train_loader):
                remainder = (
                    len(train_loader) % args.gradient_accumulation_steps
                )
                accumulation_count = (
                    remainder or args.gradient_accumulation_steps
                )
            else:
                accumulation_count = args.gradient_accumulation_steps

            if use_amp:
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                    autocast_context = torch.amp.autocast(
                        "cuda",
                        dtype=torch.float16,
                    )
                else:
                    autocast_context = torch.cuda.amp.autocast(
                        dtype=torch.float16,
                    )
            else:
                autocast_context = nullcontext()

            with autocast_context:
                logits = model(**inputs)["logits"]
                loss = loss_function(logits, labels)
                raw_loss = loss.detach()
                loss = loss / accumulation_count

            scaler.scale(loss).backward()
            batch_size = labels.size(0)
            total_train_loss += raw_loss.item() * batch_size
            total_train_examples += batch_size

            should_step = (
                batch_index % args.gradient_accumulation_steps == 0
                or batch_index == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == len(train_loader)
            ):
                progress = batch_index / len(train_loader) * 100
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"batch {batch_index}/{len(train_loader)} "
                    f"({progress:.1f}%) | loss={raw_loss.item():.4f}",
                    flush=True,
                )

        y_val, val_probabilities, val_loss = evaluate(
            model,
            validation_loader,
            device,
            loss_function,
        )
        threshold_result = choose_threshold(
            y_val,
            val_probabilities,
            args.min_spam_precision,
        )
        score = (
            threshold_result["f1_spam"],
            threshold_result["precision_spam"],
            threshold_result["accuracy"],
        )
        epoch_result = {
            "epoch": epoch,
            "train_loss": total_train_loss / max(total_train_examples, 1),
            "validation_loss": val_loss,
            **threshold_result,
        }
        history.append(epoch_result)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={epoch_result['train_loss']:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_f1_spam={threshold_result['f1_spam']:.4f} | "
            f"threshold={threshold_result['threshold']:.2f}"
        )

        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_threshold = threshold_result
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model_name,
                },
                output_dir / "pytorch_model.bin",
            )
            tokenizer.save_pretrained(output_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation score did not improve.")
                break

    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if best_threshold is None:
        raise RuntimeError("Training completed without a best validation model")

    model_config = {
        "model_name": args.model_name,
        "architecture": "PhoBERT-base + MLP classifier",
        "pooling": args.pooling,
        "text_column": TEXT_COLUMN,
        "label_column": LABEL_COLUMN,
        "label_mapping": LABEL_NAMES,
        "positive_label": POSITIVE_LABEL,
        "threshold": best_threshold["threshold"],
        "max_length": args.max_length,
        "word_segmenter": WORD_SEGMENTER,
        "mlp_hidden_size": args.mlp_hidden_size,
        "dropout": args.dropout,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "trainable_encoder_layers": args.trainable_encoder_layers,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "label_smoothing": args.label_smoothing,
        "warmup_ratio": args.warmup_ratio,
        "mixed_precision": use_amp,
        "seed": args.seed,
    }
    with open(output_dir / "model_config.json", "w", encoding="utf-8") as file:
        json.dump(model_config, file, ensure_ascii=False, indent=2)

    checkpoint = torch.load(
        output_dir / "pytorch_model.bin",
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    test_loader = DataLoader(
        datasets["test"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )
    y_test, test_probabilities, test_loss = evaluate(
        model,
        test_loader,
        device,
        loss_function,
    )
    test_metrics = evaluate_at_threshold(
        y_test,
        test_probabilities,
        best_threshold["threshold"],
    )
    test_metrics.update({
        "test_loss": float(test_loss),
        "best_epoch": int(best_epoch),
        "threshold": float(best_threshold["threshold"]),
    })
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(test_metrics, file, ensure_ascii=False, indent=2)

    predictions = (
        test_probabilities >= best_threshold["threshold"]
    ).astype(int)
    pd.DataFrame({
        ID_COLUMN: split_frames["test"][ID_COLUMN].to_numpy(),
        "actual_label": y_test,
        "predicted_label": predictions,
        "spam_probability": test_probabilities,
        "threshold": best_threshold["threshold"],
    }).to_csv(
        output_dir / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_evaluation_outputs(
        output_dir,
        y_test,
        test_probabilities,
        predictions,
        test_metrics,
    )

    print("\nTest metrics:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
            zero_division=0,
        )
    )
    print("Threshold selected on validation:", best_threshold["threshold"])
    print("Best epoch:", best_epoch)
    print("Test accuracy:", test_metrics["accuracy"])
    print("Test Spam precision:", test_metrics["precision_spam"])
    print("Test Spam recall:", test_metrics["recall_spam"])
    print("Test Spam F1:", test_metrics["f1_spam"])
    print("Test balanced accuracy:", test_metrics["balanced_accuracy"])
    print("Test Matthews correlation:", test_metrics["matthews_correlation"])
    print("Saved model and reports to:", output_dir)


if __name__ == "__main__":
    main()