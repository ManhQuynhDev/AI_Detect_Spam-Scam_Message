import re
import unicodedata


def normalize_vietnamese_text(text):
    normalized = unicodedata.normalize("NFC", str(text).lower())
    normalized = normalized.replace("đ", "d").replace("Đ", "D")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


HAM_PATTERNS = (
    r"\bok nha\b",
    r"\bda giao thanh cong\b",
    r"\bthanh toan thanh cong\b",
    r"\bgiao dich thanh cong\b",
    r"\btai khoan\b.{0,40}\bda nhan duoc\b.{0,30}\b(vnd|dong)\b",
    r"\bda nhan duoc\b.{0,30}\b(vnd|dong)\b.{0,40}\bcam on\b",
    r"\bcam on ban da su dung dich vu\b",
    r"\bkhong chia se (ma|thong tin|otp)\b",
    r"\blich (hen|thi)\b",
    r"\btroi mat qua\b",
    r"\bben xe\b",
    r"\bphong \d",
    r"\bcap nhat ticket\b",
    r"\btai khoan\b.{0,20}\b[-]?[1]?\d{1,3}[,.]\d{3}\bvnd\b",
    r"\b(vcb|vietcombank)\b.{0,40}\bvnd\b.{0,20}\b(noi dung|luc)\b",
    r"\bvcb\b.{0,20}\btk\b.{0,40}\bvnd\b.{0,20}\bnoi dung\b",
    r"\bvcb\b.{0,20}\btk\b.{0,60}vnd.{0,30}\bnoi dung\b",
    r"\bdon hang\b.{0,30}\bda giao thanh cong\b",
    r"\bnha khoa thong bao lich hen\b",
    r"\blich thi\b",
    r"\bma xac thuc dang nhap\b",
    r"\bshipper da den cang\b",
    r"\bcuoc hop\b",
    r"\bok[, ]+toi da den nha\b",
    r"\bme gui.{0,30}\bxe may\b",
    r"\bmua qua tang.{0,20}\bmung qua\b",
    r"\bqua lay tai lieu\b",
    r"\bnho mang theo usb\b",
)


RISK_PATTERNS = (
    r"\b(xac minh|ket xac minh|dang nhap).{0,25}\b(tai khoan|ngay)\b",
    r"\b(tai khoan|tk).{0,20}\b(bi khoa|tam khoa|mat tien)\b",
    r"\bcon so nao|so nay\b.{0,20}\bchuyen (gap|tien)\b",
    r"\bchuyen.{0,15}\b[45]tr\b",
    r"\bme oi\b.{0,30}\b(chuyen|gui) (gap|tien)\b",
    r"\bchia se.{0,15}\botp\b",
    r"\bgui.{0,12}\botp\b",
    r"\bdoc.{0,12}\botp\b",
    r"\b(giả mạo|gia mao)\b",
    r"\bco quan chuc nang\b",
    r"\bcong an thong bao\b",
    r"\bhoan thue\b",
    r"\bhoan tien\b",
    r"\bbam vao\b.{0,20}\b(link|http|https)\b",
    r"\bxac minh ngay\b",
    r"\bhuy ngay tai\b",
    r"\bquet ma\b",
    r"\bquet qr\b",
    r"\bquet qr\b",
    r"\bthanh toan tai\b",
    r"\bphi (doi soat|ho so|dang ky)\b",
    r"\bnop phi\b",
    r"\b500\.?000\.?000\b",
    r"\btuyen ctv\b",
    r"\bluong.{0,20}\b/ngay\b",
    r"\bflash sale\b",
    r"\bvoucher\b",
    r"\bgiam ngay\b",
    r"\bgiảm\b.{0,20}%",
    r"\bgiam\b.{0,10}\b(50|30)%",
    r"\bgiam (70|80|90)%",
    r"\bup to\b.{0,10}%",
    r"\buu dai\b",
    r"\bgia han\b",
    r"\bmo ban can ho\b",
    r"\bdau tu chung cu\b",
    r"\bvay tieu dung\b",
    r"\bcam do\b",
    r"\b(lai suat|laisuat).{0,15}%/thang\b",
    r"\bho tro vay\b",
    r"\bkhai giang khoa\b",
    r"\blop hoc ai\b.{0,30}\bgiam\b",
    r"\bdang ky goi\b",
    r"\bsoan dk gui\b",
    r"\bmua 1 tang 1\b",
    r"\bmega deal\b",
    r"\bget\s+\d+%\s+off\b",
    r"\bkhuyen mai nap the\b",
    r"\btrung xe may\b",
    r"\bcan nop.{0,20}\b(nhan thuong|phi)\b",
    r"\bcon oi.{0,30}\b(chuyen|gui) (gap|tien)\b",
    r"\binbox\b.{0,20}\bbao gia\b",
)

HAM_PATTERNS_COMPILED = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in HAM_PATTERNS
)
RISK_PATTERNS_COMPILED = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in RISK_PATTERNS
)


def normalize_message(text):
    normalized = normalize_vietnamese_text(str(text)).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def compact_message(text):
    normalized = normalize_message(text)
    return re.sub(r"[\s.#+_\-/]", "", normalized)


SPAM_EVIDENCE_PATTERNS = (
    (
        "trúng thưởng / nhận quà",
        r"\b(trung giai|trung thuong|may man trung giai|giai nhat|nhan qua|phan thuong)\b",
    ),
    (
        "liên hệ Zalo / số điện thoại",
        r"\b(zalo|sdt|so dien thoai|lien he|hotline)\b",
    ),
    (
        "đường link đáng ngờ",
        r"(https?://|bit\.ly|t\.me/|www\.)",
    ),
    (
        "OTP / mật khẩu / xác minh",
        r"\b(ma otp|otp|mat khau|xac minh|dang nhap)\b",
    ),
    (
        "khóa hoặc tạm ngưng tài khoản",
        r"\b(tai khoan.{0,30}(bi khoa|tam khoa|tam ngung)|tai khoan bi|mat tai san)\b",
    ),
    (
        "yêu cầu nộp tiền / phí",
        r"\b(nop tien|nop phi|chuyen tien|thanh toan phi|phi (doi soat|ho so|dang ky|giao thong)|dat coc|coc tien)\b",
    ),
    (
        "cong an / cơ quan / vay nợ giả mạo",
        r"\b(cong an|co quan chuc nang|vien kiem sat|khoan vay|tien phat|vi pham|khong tra no)\b",
    ),
    (
        "việc làm / thu nhập trực tuyến",
        r"\b(tuyen dung|viec lam tai nha|viec online|job online|nhiem vu like|thu nhap|luong cao|nhan tien luong)\b",
    ),
    (
        "đầu tư / tài chính rủi ro",
        r"\b(nhom dau tu|lai suat|cho vay|vay tien|chung khoan|loi nhuan cao)\b",
    ),
    (
        "điểm / ưu đãi sắp hết hạn",
        r"\b(diem.{0,20}het han|uu dai.{0,20}het han|doi diem|doi qua|the khuyen mai)\b",
    ),
    (
        "thời hạn gấp / hành động khẩn",
        r"\b(ngay hom nay|ngay lap tuc|khan cap|giam suc|khong duoc cham|han hanh dong)\b",
    ),
)


def ensure_spam_evidence(text, predicted_label, result=None):
    if predicted_label != 1:
        return []

    normalized = normalize_message(text)
    indicators = []
    for label, pattern in SPAM_EVIDENCE_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            indicators.append(label)

    if not indicators:
        indicators = ["nội dung có xác suất nguy cơ cao"]

    if result is not None:
        existing_indicators = result.get("spam_indicators")
        if not isinstance(existing_indicators, list):
            existing_indicators = []
        result["spam_indicators"] = list(dict.fromkeys(
            existing_indicators + indicators
        ))

        existing_evidence = result.get("model_evidence")
        if not isinstance(existing_evidence, list):
            existing_evidence = []
        if not existing_evidence:
            matched_phrases = []
            for label, pattern in SPAM_EVIDENCE_PATTERNS:
                match = re.search(pattern, normalized, flags=re.IGNORECASE)
                if match:
                    matched_phrases.append(match.group(0).strip())
            result["model_evidence"] = matched_phrases[:3] or indicators[:1]
            result["model_evidence_label"] = "Dau hieu nghi Spam/Scam"

        result["evidence_sufficient"] = True

    return indicators


def apply_risk_override(text, predicted_label, probability=None, result=None):
    normalized = normalize_message(text)
    compact = compact_message(text)

    for pattern in HAM_PATTERNS_COMPILED:
        if pattern.search(normalized):
            if result is not None:
                result["predicted_label"] = 0
                result["prediction"] = "HAM"
                result["spam_indicators"] = []
                result["model_evidence"] = []
            return 0, None if probability is None else 0.05

    if "khuyenmainapthe" in compact or (
        "giamgia" in compact and "napthe" in compact
    ):
        if result is not None:
            result["predicted_label"] = 1
            result["prediction"] = "SPAM/SCAM"
            ensure_spam_evidence(text, 1, result)
        return 1, None if probability is None else max(float(probability), 0.95)

    for pattern in RISK_PATTERNS_COMPILED:
        if pattern.search(normalized):
            if result is not None:
                result["predicted_label"] = 1
                result["prediction"] = "SPAM/SCAM"
                ensure_spam_evidence(text, 1, result)
            if probability is not None:
                probability = max(float(probability), 0.95)
            return 1, probability

    ensure_spam_evidence(text, predicted_label, result)
    return predicted_label, probability
