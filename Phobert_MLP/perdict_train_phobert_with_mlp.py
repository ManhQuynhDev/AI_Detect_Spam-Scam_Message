import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

from .train_phobert_with_mlp import PhoBERTMLP
from model_postprocessing import apply_risk_override


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DEFAULT_MODEL_DIR = PROJECT_DIR / "output" / "phobert_mlp"
TEXT_COLUMN = "text_clean"

try:
    from underthesea import word_tokenize as vietnamese_word_tokenize
except ImportError:
    vietnamese_word_tokenize = None

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None


def get_word_tokenizer(segmenter_name):
    if segmenter_name == "underthesea.word_tokenize":
        if vietnamese_word_tokenize is None:
            raise RuntimeError(
                "This model was trained with Underthesea. Install "
                "requirements_phobert.txt to use the matching segmenter."
            )
        return lambda text: vietnamese_word_tokenize(text, format="text")
    if segmenter_name == "pyvi.ViTokenizer":
        if ViTokenizer is None:
            raise RuntimeError(
                "This model was trained with PyVi. Install "
                "requirements_phobert.txt to use the matching segmenter."
            )
        return ViTokenizer.tokenize
    if segmenter_name == "raw_text":
        return lambda text: text
    raise ValueError(f"Unsupported word segmenter in model config: {segmenter_name}")


def load_model(model_dir, device_name="auto"):
    model_dir = Path(model_dir)
    config_path = model_dir / "model_config.json"
    checkpoint_path = model_dir / "pytorch_model.bin"
    tokenizer_config_path = model_dir / "tokenizer_config.json"
    required_files = [config_path, checkpoint_path, tokenizer_config_path]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Trained PhoBERT+MLP model files not found:\n" + "\n".join(missing)
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    required_config = {
        "model_name",
        "threshold",
        "positive_label",
        "max_length",
        "word_segmenter",
        "mlp_hidden_size",
        "dropout",
        "pooling",
    }
    missing_config = required_config - set(config)
    if missing_config:
        raise ValueError(
            f"Missing keys in model config: {sorted(missing_config)}"
        )

    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        use_fast=False,
    )
    config_source = str(model_dir) if (model_dir / "config.json").is_file() else None
    if config_source is None:
        local_base_model_dir = (
            PROJECT_DIR / "Phobert" / "output" / "phobert_spam_scam"
        )
        local_base_config = local_base_model_dir / "config.json"
        local_base_metadata = local_base_model_dir / "model_config.json"
        if local_base_config.is_file() and local_base_metadata.is_file():
            with open(local_base_metadata, "r", encoding="utf-8") as file:
                local_base_model_name = json.load(file).get("model_name")
            if local_base_model_name == config["model_name"]:
                config_source = str(local_base_model_dir)
        if config_source is None:
            config_source = config["model_name"]
    try:
        encoder_config = AutoConfig.from_pretrained(config_source)
    except OSError as error:
        raise RuntimeError(
            "Could not load the PhoBERT architecture config. Re-train with "
            "the updated script to save config.json, or authenticate with "
            "`hf auth login` to access the configured model."
        ) from error

    model = PhoBERTMLP(
        config["model_name"],
        mlp_hidden_size=int(config["mlp_hidden_size"]),
        dropout=float(config["dropout"]),
        pooling=config["pooling"],
        encoder_config=encoder_config,
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    word_tokenize = get_word_tokenizer(config["word_segmenter"])
    return (
        model,
        tokenizer,
        float(config["threshold"]),
        int(config["positive_label"]),
        int(config["max_length"]),
        device,
        word_tokenize,
    )


def predict_message(
    message,
    model,
    tokenizer,
    threshold,
    positive_label,
    max_length,
    device,
    word_tokenize,
):
    if not isinstance(message, str) or not message.strip():
        return {
            "predicted_label": None,
            "prediction": "CHUA DU CAN CU",
            "spam_probability": None,
            "threshold": threshold,
        }

    encoded = tokenizer(
        [word_tokenize(message)],
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded)["logits"]
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    spam_probability = float(probabilities[positive_label])
    predicted_label = (
        positive_label
        if spam_probability >= threshold
        else 1 - positive_label
    )
    result = {
        "predicted_label": int(predicted_label),
        "prediction": "SPAM/SCAM" if predicted_label == positive_label else "HAM",
        "spam_probability": round(spam_probability, 6),
        "threshold": round(threshold, 6),
    }
    apply_risk_override(
        message,
        result["predicted_label"],
        result["spam_probability"],
        result,
    )
    return result


def predict_csv(input_path, output_path, loaded):
    (
        model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    ) = loaded
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    frame = pd.read_csv(input_path)
    text_column = "message" if "message" in frame.columns else TEXT_COLUMN
    if text_column not in frame.columns:
        raise ValueError(
            f"Input CSV must contain a 'message' or '{TEXT_COLUMN}' column"
        )

    predictions = [
        predict_message(
            message,
            model,
            tokenizer,
            threshold,
            positive_label,
            max_length,
            device,
            word_tokenize,
        )
        for message in frame[text_column].fillna("").astype(str)
    ]
    for column in (
        "predicted_label",
        "prediction",
        "spam_probability",
        "threshold",
    ):
        frame[column] = [result[column] for result in predictions]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    print("CSV prediction completed.")
    print("Results saved:", output_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test a trained PhoBERT-base + MLP Spam/Scam model."
    )
    parser.add_argument("--text", "-t", help="Message text to classify")
    parser.add_argument(
        "--input-csv",
        help="CSV file containing a 'message' or 'text_clean' column",
    )
    parser.add_argument(
        "--output-csv",
        help="Prediction output CSV (defaults to the model directory)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory created by train_phobert_with_mlp.py",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()
    if args.text is not None and args.input_csv:
        parser.error("Use either --text or --input-csv, not both.")
    if args.text is None and not args.input_csv:
        parser.error("Provide --text or --input-csv.")
    return args


def main():
    args = parse_args()
    loaded = load_model(args.model_dir, args.device)
    (
        model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    ) = loaded
    print("PhoBERT+MLP model loaded.")
    print("Device:", device)
    print("Spam threshold:", threshold)

    if args.input_csv:
        output_path = (
            Path(args.output_csv)
            if args.output_csv
            else args.model_dir / "manual_test_results.csv"
        )
        predict_csv(args.input_csv, output_path, loaded)
        return

    result = predict_message(
        args.text,
        model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    )
    print("\nPrediction:", result["prediction"])
    print("Predicted label:", result["predicted_label"])
    if result["spam_probability"] is not None:
        print("Spam probability:", f'{result["spam_probability"]:.2%}')
    print("Threshold:", f'{result["threshold"]:.2%}')


if __name__ == "__main__":
    main()