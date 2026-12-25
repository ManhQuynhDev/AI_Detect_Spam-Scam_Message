import unicodedata


def normalize_vietnamese_text(text):
    if not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFD", text)
    normalized = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Mn"
    )
    return normalized.replace("đ", "d").replace("Đ", "D")
