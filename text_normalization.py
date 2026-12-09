import re
import unicodedata

def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()

    cyrillic_to_latin = {
        "а": "a", "б": "b", "в": "v", "г": "g",
        "д": "d", "ѓ": "gj", "е": "e", "ж": "zh",
        "з": "z", "ѕ": "dz", "и": "i", "ј": "j",
        "к": "k", "л": "l", "љ": "lj", "м": "m",
        "н": "n", "њ": "nj", "о": "o", "п": "p",
        "р": "r", "с": "s", "т": "t", "ќ": "kj",
        "у": "u", "ф": "f", "х": "h", "ц": "c",
        "ч": "ch", "џ": "dzh", "ш": "sh"
    }

    text = "".join(
        cyrillic_to_latin.get(char, char)
        for char in text
    )

    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z])(\d)", r"\1 \2", text)

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

if __name__ == "__main__":
    print(normalize_text("ПЛАЗМА 300Г"))
    print(normalize_text("PLAZMA 300G"))
    print(normalize_text("ФЕРИ 450МЛ"))
    print(normalize_text("КОЛГЕЈТ"))
    print(normalize_text("БИМИЛK МЛЕКО 1Л"))