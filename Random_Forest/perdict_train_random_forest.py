import argparse
from model_postprocessing import apply_risk_override
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
from model_postprocessing import apply_risk_override
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
SPLIT_DIR = PROJECT_DIR / "output" / "splits"
MODEL_PATH = OUTPUT_DIR / "random_forest_pipeline.joblib"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"

DEFAULT_EMBEDDING_MODEL = "bert-base-multilingual-cased"
DEFAULT_EMBEDDING_MAX_LENGTH = 128
POSITIVE_LABEL = 1
SEGMENT_PATTERN = re.compile(r"(?<=[.!?;])\s+|\s+-\s+")
NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")
NUMBER_PLACEHOLDER_PATTERN = re.compile(r"\[NUMBER\]", re.IGNORECASE)

OTP_KEYWORDS = [
    "otp",
    "ma xac thuc",
    "ma xac minh",
    "ma bao mat",
    "ma giao dich",
    "ma kich hoat",
    "mat khau mot lan",
    "xac thuc giao dich",
]
MONEY_KEYWORDS = [
    "vnd",
    "vnđ",
    "dong",
    "tien",
    "so tien",
    "thanh toan",
    "chuyen khoan",
    "nap tien",
    "rut tien",
    "gia tri giao dich",
]
PHONE_KEYWORDS = [
    "so dien thoai",
    "sdt",
    "dien thoai",
    "hotline",
    "lien he",
    "goi den",
    "zalo",
    "sms",
]
ACCOUNT_KEYWORDS = [
    "so tai khoan",
    "tai khoan",
    "stk",
    "account",
    "the ngan hang",
    "tai khoan thanh toan",
]
URL_PATTERN = re.compile(
    r"(https?://|www\.|(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}\b)",
    re.IGNORECASE,
)
PRIZE_CLAIM_PATTERNS = (
    r"\bso dien thoai cua ban\b.{0,60}\bda trung giai\b",
    r"\bban da trung giai\b",
    r"\bban da trung thuong\b",
)
REWARD_CLAIM_PATTERN = re.compile(r"\bnhan (?:thuong|qua)\b")
DEPOSIT_TO_CLAIM_PATTERN = re.compile(
    r"\b(?:dat coc|coc tien|nop tien coc|chuyen tien coc)\b"
    r".{0,40}\bnhan (?:thuong|qua)\b"
)

OTP_BEFORE = (
    r"\bma\s+otp\b",
    r"\bma\s+xac\s+thuc\b",
    r"\bma\s+xac\s+minh\b",
    r"\bma\s+xac\s+nhan\b",
    r"\bma\s+bao\s+mat\b",
    r"\bverification\s+code\b",
    r"\bsecurity\s+code\b",
    r"\bauthenticator\s*[:=]?\s*$",
    r"\b(doc|doc lai)\s+ma\s*$",
)
OTP_AFTER = (
    r"^\s*(la\s+ma\s+otp|la\s+ma\s+xac\s+thuc|la\s+ma\s+xac\s+minh|la\s+ma\s+xac\s+nhan)\b",
    r"^\s*(verification\s+code|security\s+code)\b",
    r"\bma\s+otp\b",
    r"\bma\s+xac\s+thuc\b",
    r"\bma\s+xac\s+minh\b",
    r"\bma\s+xac\s+nhan\b",
)
COMPONENT_RULES = (
    (
        "DOCUMENT_NUMBER",
        (
            r"\bso\s+giay\s+to\s*$",
            r"\bso\s+cmnd\s*$",
            r"\bso\s+cccd\s*$",
            r"\bso\s+ho\s+so\s*$",
            r"\bma\s+ho\s+so\s*$",
            r"\bso\s+hop\s+dong\s*$",
            r"\bso\s+van\s+ban\s*$",
            r"\b(thong\s+tu|nghi\s+dinh|quyet\s+dinh|van\s+ban)\s+\d+/\s*$",
        ),
    ),
    (
        "YEAR",
        (
            r"\bthang\s+(0?[1-9]|1[0-2])/\s*$",
            r"\b(nam|giap\s+thin|tet\s+nguyen\s+dan)\s*$",
            r"\b(ngay\s+chuyen\s+doi\s+so\s+quoc\s+gia|khuyen\s+mai\s+tap\s+trung\s+quoc\s+gia)\s*$",
            r"\b(euro|world\s+cup)\s*$",
        ),
    ),
    (
        "CARD_REFERENCE",
        (
            r"\bso\s+the\s*$",
            r"\bthe\s+ngan\s+hang\s*$",
            r"\bcard\s+number\s*$",
            r"\bthe\s+(visa|mastercard|atm)\s*$",
            r"\blien\s+ket\s+the\s*$",
            r"\bthe\s+[a-z0-9]+\s*$",
        ),
    ),
    (
        "ACCOUNT_NUMBER",
        (
            r"\bso\s+tai\s+khoan\s*$",
            r"\bstk\s*$",
            r"\bsdtk\s*$",
            r"\btai\s+khoan\s+so\s*$",
            r"\baccount\s+number\s*$",
            r"\bchuyen\s+(tien\s+)?vao\s+(tk|tai\s+khoan)\s*$",
            r"\bvao\s+(tk|tai\s+khoan)\s+(ngan\s+hang\s*)?$",
        ),
    ),
    (
        "TRANSACTION_ID",
        (
            r"\bma\s+giao\s+dich\s*$",
            r"\bma\s+gd\s*$",
            r"\btransaction\s+id\s*$",
            r"\bma\s+tham\s+chieu\s*$",
        ),
    ),
    (
        "ORDER_ID",
        (
            r"\bma\s+don\s+hang\s*$",
            r"\bso\s+don\s+hang\s*$",
            r"\bdon\s+hang\s+so\s*$",
            r"\bdh\s+cua\s+ban\s+la\s*$",
            r"\border\s+id\s*$",
        ),
    ),
    (
        "SUBSCRIBER_ID",
        (
            r"\bma\s+thue\s+bao\s*$",
            r"\bso\s+thue\s+bao\s*$",
            r"\bsubscriber\s+id\s*$",
            r"\bma\s+khach\s+hang\s*$",
            r"\bcustomer\s+id\s*$",
            r"\bthue\s+bao\s*$",
        ),
    ),
    (
        "SHORTCODE",
        (
            r"\bsoan\b.{0,50}\bgui\s*[,.:;]?\s*$",
            r"\b(gui|send)\s*[,.:;]?\s*$",
            r"\b[1-9]\s+gui\s*$",
        ),
    ),
    (
        "CONTACT",
        (
            r"\blh\s*[,.:;]?\s*$",
            r"\blien\s+he\s*[,.:;]?\s*$",
            r"\bchi\s+tiet\s+lh\s*[,.:;]?\s*$",
            r"\bhotline\s*[,.:;]?\s*$",
            r"\btong\s+dai\s*[,.:;]?\s*$",
            r"\bgoi\s*[,.:;]?\s*$",
            r"\bso\s+dien\s+thoai\s*[,.:;]?\s*$",
            r"\bdien\s+thoai\s*[,.:;]?\s*$",
            r"\bcskh\s*[,.:;]?\s*$",
            r"\bhotro\s*[,.:;]?\s*$",
            r"\bcall\s*[,.:;]?\s*$",
            r"\bzalo\s*[,.:;]?\s*$",
            r"\btelegram\s*[,.:;]?\s*$",
            r"\bsdt\s*[,.:;]?\s*$",
            r"\bso dt\s*[,.:;]?\s*$",
            r"\bnhan\s+tin\s+qua\s+zalo\s*[,.:;]?\s*$",
        ),
    ),
    (
        "RECIPIENT_INFO",
        (
            r"\bnguoi\s+nhan\s*[:=]?\s*$",
            r"\bnguoi\s+thu\s+huong\s*[:=]?\s*$",
            r"\bchuyen\s+cho\s*$",
            r"\bnhan\s+vao\s+tai\s+khoan\s*$",
        ),
    ),
    (
        "SERVICE_QUOTA",
        (
            r"\b(mb|gb|kb)\s*$",
            r"\b(phut\s+goi|dung\s+luong|luu\s+luong|data)\s*$",
            r"\b(tin\s+nhan|sms)\s+(noi\s+mang|ngoai\s+mang)\s+va\s*$",
        ),
    ),
    (
        "DEVICE_ID",
        (
            r"\bthiet\s+bi\s+co\s+ten\s*[:=]?\s*$",
            r"\bdevice\s+id\s*$",
            r"\bma\s+thiet\s+bi\s*$",
            r"\bserial\s+number\s*$",
        ),
    ),
)


def normalize_text(text):
    text = str(text).lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Mn"
    )
    return re.sub(r"\s+", " ", text).strip()


def has_any(patterns, text):
    return any(re.search(pattern, text) for pattern in patterns)


def classify_number(text, start, end):
    before = normalize_text(text[max(0, start - 120):start])
    after = normalize_text(text[end:min(len(text), end + 120)])
    full_text = normalize_text(text)

    if re.search(r"(https?://|www\.)[^\s]*$", before):
        return "URL_COMPONENT"
    if re.search(r"(https?://|www\.)[^\s]*$", before) and re.match(
        r"^[^\s]*(\.|/|%[0-9a-f]{2})",
        after,
    ):
        return "URL_COMPONENT"
    if re.search(r"https?://[^\s]*/$", before):
        return "URL_COMPONENT"

    if has_any(OTP_BEFORE, before) or has_any(OTP_AFTER, after):
        return "OTP"

    for component, patterns in COMPONENT_RULES[:9]:
        if has_any(patterns, before):
            return component

    if re.search(r"\bhoac\s*$", before) and re.search(
        r"\bgoi\s+\[number\]",
        full_text,
    ):
        return "CONTACT"
    if re.search(r"\b(goi|lien he|hotline)\b", full_text) and re.search(
        r"\[number\].{0,80}\bhoac\b.{0,40}\[number\]",
        full_text,
    ):
        return "CONTACT"

    for component, patterns in COMPONENT_RULES[9:]:
        if has_any(patterns, before):
            return component

    return "NUMBER_UNKNOWN"


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = (
        text.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\xa0", " ")
        .replace("\t", " ")
        .replace("\n", " ")
        .replace("\r", " ")
    )
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(
        r"\[([A-Za-z_]+)\]",
        lambda match: f"[{match.group(1).upper()}]",
        text,
    )


def segment_text(text):
    segments = [
        segment.strip()
        for segment in SEGMENT_PATTERN.split(text)
        if segment.strip()
    ]
    return segments or [text]


def extract_embedding(text, tokenizer, encoder, device, max_length):
    token_vectors = []
    for segment in segment_text(text):
        encoded = tokenizer(
            segment,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }
        with torch.inference_mode():
            hidden_states = encoder(**encoded).last_hidden_state[0]
        token_vectors.append(hidden_states.cpu().numpy())

    if not token_vectors:
        raise ValueError("Text did not produce any mBERT tokens")
    return np.concatenate(token_vectors, axis=0).mean(axis=0).astype(np.float32)


def extract_component_features(text, feature_names):
    masked_text = NUMBER_PATTERN.sub("[NUMBER]", text)
    categories = []
    for match in NUMBER_PLACEHOLDER_PATTERN.finditer(masked_text):
        category = classify_number(masked_text, *match.span())
        if f"count_{category}" not in feature_names:
            category = "NUMBER_UNKNOWN"
        categories.append(category)

    counts = Counter(categories)
    total_components = sum(
        counts[name.removeprefix("count_")]
        for name in feature_names
        if name.startswith("count_")
    )
    values = {}
    for name in feature_names:
        if name.startswith("count_"):
            values[name] = counts[name.removeprefix("count_")]
        elif name.startswith("has_"):
            values[name] = int(counts[name.removeprefix("has_")] > 0)
        elif name == "total_components":
            values[name] = total_components
        elif name == "unknown_components":
            values[name] = counts["NUMBER_UNKNOWN"]
        elif name == "known_components":
            values[name] = total_components - counts["NUMBER_UNKNOWN"]
    return values


def extract_numeric_features(text):
    numbers = NUMBER_PATTERN.findall(text)
    digit_lengths = [
        len(re.sub(r"\D", "", number))
        for number in numbers
    ]
    lower_text = text.lower()

    return {
        "numeric_count": len(numbers),
        "total_numeric_digits": sum(digit_lengths),
        "has_4_to_8_digit_number": int(
            any(4 <= length <= 8 for length in digit_lengths)
        ),
        "has_6_digit_number": int(any(length == 6 for length in digit_lengths)),
        "has_otp_context": int(
            any(keyword in lower_text for keyword in OTP_KEYWORDS)
        ),
        "has_money_context": int(
            any(keyword in lower_text for keyword in MONEY_KEYWORDS)
        ),
        "has_phone_context": int(
            any(keyword in lower_text for keyword in PHONE_KEYWORDS)
        ),
        "has_account_context": int(
            any(keyword in lower_text for keyword in ACCOUNT_KEYWORDS)
        ),
        "has_url": int(bool(URL_PATTERN.search(text))),
    }


def has_high_risk_prize_claim(text):
    normalized_text = normalize_text(text)
    has_prize_claim = any(
        re.search(pattern, normalized_text)
        for pattern in PRIZE_CLAIM_PATTERNS
    )
    if not has_prize_claim:
        return False

    has_reward_link = (
        bool(REWARD_CLAIM_PATTERN.search(normalized_text))
        and bool(URL_PATTERN.search(normalized_text))
    )
    requests_deposit = bool(
        DEPOSIT_TO_CLAIM_PATTERN.search(normalized_text)
    )
    return has_reward_link or requests_deposit


def load_feature_columns(config):
    feature_columns = config.get("numeric_feature_columns")
    if feature_columns:
        return list(feature_columns)

    train_split_path = SPLIT_DIR / "train_dataset.npz"
    if not train_split_path.is_file():
        raise FileNotFoundError(
            "The model config does not contain numeric_feature_columns and "
            f"the training split is missing: {train_split_path}"
        )
    with np.load(train_split_path, allow_pickle=False) as archive:
        return archive["feature_columns"].astype(str).tolist()


def load_model(device_name="auto"):
    missing = [
        str(path)
        for path in (MODEL_PATH, CONFIG_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Trained Random Forest files not found:\n" + "\n".join(missing)
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_columns = load_feature_columns(config)
    model = joblib.load(MODEL_PATH)
    embedding_model_name = config.get(
        "embedding_model",
        DEFAULT_EMBEDDING_MODEL,
    )
    max_length = int(
        config.get("embedding_max_length", DEFAULT_EMBEDDING_MAX_LENGTH)
    )
    tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
    encoder = AutoModel.from_pretrained(embedding_model_name)
    encoder.to(device)
    encoder.eval()

    expected_features = encoder.config.hidden_size + len(feature_columns)
    if model.n_features_in_ != expected_features:
        raise ValueError(
            f"Model expects {model.n_features_in_} features, but the "
            f"embedding and metadata define {expected_features}"
        )
    return model, tokenizer, encoder, feature_columns, config, device, max_length


def prepare_features(text, tokenizer, encoder, feature_columns, device, max_length):
    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise ValueError("Message cannot be empty.")

    embedding = extract_embedding(
        cleaned_text,
        tokenizer,
        encoder,
        device,
        max_length,
    )
    engineered = extract_component_features(cleaned_text, feature_columns)
    engineered.update(extract_numeric_features(cleaned_text))
    missing_features = set(feature_columns) - set(engineered)
    if missing_features:
        raise ValueError(
            f"Cannot construct model features: {sorted(missing_features)}"
        )
    numeric = np.asarray(
        [engineered[name] for name in feature_columns],
        dtype=np.float32,
    )
    return np.concatenate((embedding, numeric)).reshape(1, -1)


def predict_message(
    text,
    model,
    tokenizer,
    encoder,
    feature_columns,
    config,
    device,
    max_length,
):
    features = prepare_features(
        text,
        tokenizer,
        encoder,
        feature_columns,
        device,
        max_length,
    )
    positive_label = int(config.get("positive_label", POSITIVE_LABEL))
    if positive_label not in model.classes_:
        raise ValueError("Positive label is not available in the trained model")
    positive_index = list(model.classes_).index(positive_label)
    spam_probability = float(model.predict_proba(features)[0, positive_index])
    threshold = float(config["threshold"])
    rule_based_override = (
        spam_probability < threshold and has_high_risk_prize_claim(text)
    )
    predicted_label = (
        positive_label
        if spam_probability >= threshold or rule_based_override
        else 1 - positive_label
    )
    result = {
        "prediction": "SPAM/SCAM" if predicted_label == POSITIVE_LABEL else "HAM",
        "predicted_label": int(predicted_label),
        "spam_probability": round(spam_probability, 6),
        "threshold": round(threshold, 6),
        "rule_based_override": rule_based_override,
    }
    apply_risk_override(
        text,
        result["predicted_label"],
        result["spam_probability"],
        result,
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Classify a message with the trained Random Forest model."
    )
    parser.add_argument("--text", "-t", required=True, help="Message text")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()

    loaded = load_model(args.device)
    result = predict_message(args.text, *loaded)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()