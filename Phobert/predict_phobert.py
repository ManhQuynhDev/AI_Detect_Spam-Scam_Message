import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from model_postprocessing import apply_risk_override


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output" / "phobert_spam_scam"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"
TEXT_COLUMN = "text_clean"

try:
    from underthesea import word_tokenize as vietnamese_word_tokenize
except ImportError:
    vietnamese_word_tokenize = None

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None


def get_word_tokenizer(model_dir=None):
    model_dir = Path(model_dir) if model_dir else OUTPUT_DIR
    with open(model_dir / "model_config.json", "r", encoding="utf-8") as file:
        segmenter_name = json.load(file).get("word_segmenter", "raw_text")

    if segmenter_name == "underthesea.word_tokenize":
        if vietnamese_word_tokenize is None:
            raise RuntimeError(
                "This model was trained with Underthesea. Install "
                "requirements_phobert.txt to use the matching segmenter."
            )
        return lambda text, **kwargs: vietnamese_word_tokenize(
            text,
            format="text",
        )
    if segmenter_name == "pyvi.ViTokenizer":
        if ViTokenizer is None:
            raise RuntimeError(
                "This model was trained with PyVi. Install "
                "requirements_phobert.txt to use the matching segmenter."
            )
        return lambda text, **kwargs: ViTokenizer.tokenize(text)
    if segmenter_name == "raw_text":
        return lambda text, **kwargs: text
    raise ValueError(f"Unsupported word segmenter in model config: {segmenter_name}")


def load_model(model_dir=None, device_name="auto"):
    model_dir = Path(model_dir) if model_dir else OUTPUT_DIR
    config_path = model_dir / "model_config.json"

    required_files = [
        model_dir / "config.json",
        model_dir / "tokenizer_config.json",
        config_path,
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "PhoBERT model files not found:\n" + "\n".join(missing)
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    threshold = float(config["threshold"])
    positive_label = int(config.get("positive_label", 1))
    max_length = int(config.get("max_length", 256))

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
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
    )
    model.to(device)
    model.eval()

    return model, tokenizer, threshold, positive_label, max_length, device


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
        raise ValueError("Message cannot be empty.")

    segmented_message = word_tokenize(message, format="text")
    encoded = tokenizer(
        [segmented_message],
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    positive_index = positive_label
    spam_probability = float(probabilities[positive_index])
    predicted_label = (
        positive_label
        if spam_probability >= threshold
        else 1 - positive_label
    )

    if predicted_label == positive_label:
        prediction = "SPAM/SCAM"
        warning = "CANH BAO: Tin nhan co dau hieu Spam/Scam"
    else:
        prediction = "HAM"
        warning = "Tin nhan duoc phan loai la hop le"

    result = {
        "message": message,
        "prediction": prediction,
        "predicted_label": int(predicted_label),
        "spam_probability": round(spam_probability, 6),
        "threshold": round(threshold, 6),
        "warning": warning,
    }
    apply_risk_override(
        message,
        result["predicted_label"],
        result["spam_probability"],
        result,
    )
    return result


def print_result(result):
    print("\nKET QUA PHAN LOAI")
    print("-" * 40)
    print("Prediction:", result["prediction"])
    print("Spam probability:", f'{result["spam_probability"]:.2%}')
    print("Threshold:", f'{result["threshold"]:.2%}')
    print("Warning:", result["warning"])


def predict_csv(input_path, output_path, loaded, word_tokenize):
    model, tokenizer, threshold, positive_label, max_length, device = loaded
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    frame = pd.read_csv(input_path)
    text_column = "message" if "message" in frame.columns else TEXT_COLUMN
    if text_column not in frame.columns:
        raise ValueError(
            f"Input CSV must contain a '{text_column}' or '{TEXT_COLUMN}' column"
        )

    results = []
    for row_index, message in enumerate(frame[text_column].fillna("").astype(str)):
        try:
            result = predict_message(
                message,
                model,
                tokenizer,
                threshold,
                positive_label,
                max_length,
                device,
                word_tokenize,
            )
        except ValueError:
            result = {
                "message": message,
                "prediction": "CHUA DU CAN CU",
                "predicted_label": None,
                "spam_probability": None,
                "threshold": round(threshold, 6),
                "warning": "Tin nhan rong, khong the phan loai",
            }

        output_row = {}
        for column in (
            "message_id",
            "category",
            "actual_label",
            "is_correct",
        ):
            if column in frame.columns:
                output_row[column] = frame.iloc[row_index][column]
        output_row.update(
            {
                "message": message,
                "predicted_label": result["predicted_label"],
                "prediction": result["prediction"],
                "spam_probability": result["spam_probability"],
                "threshold": result["threshold"],
            }
        )
        results.append(output_row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print("CSV prediction completed.")
    print("Results saved:", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Du doan tin nhan Spam/Scam bang PhoBERT"
    )
    parser.add_argument("--text", "-t", type=str)
    parser.add_argument(
        "--input-csv",
        type=str,
        help="CSV co cot message hoac text_clean",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(
            OUTPUT_DIR / "manual_test_results.csv"
        ),
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(OUTPUT_DIR),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()

    loaded = load_model(args.model_dir, args.device)
    model, tokenizer, threshold, positive_label, max_length, device = loaded
    word_tokenize = get_word_tokenizer(args.model_dir)

    print("=" * 55)
    print("AI SPAM/SCAM MESSAGE DETECTION")
    print("PhoBERT")
    print("=" * 55)
    print("\nModel loaded successfully.")
    print("Threshold:", threshold)
    print("Device:", device)

    if args.input_csv:
        predict_csv(args.input_csv, args.output_csv, loaded, word_tokenize)
        return

    if args.text is not None:
        try:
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
        except ValueError as error:
            parser.error(str(error))
        print_result(result)
        return

    while True:
        print("\n" + "-" * 55)
        message = input(
            "Nhap noi dung tin nhan (exit de thoat): "
        )
        if message.strip().lower() == "exit":
            print("Ket thuc chuong trinh.")
            break

        try:
            result = predict_message(
                message,
                model,
                tokenizer,
                threshold,
                positive_label,
                max_length,
                device,
                word_tokenize,
            )
            print_result(result)
        except ValueError as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
