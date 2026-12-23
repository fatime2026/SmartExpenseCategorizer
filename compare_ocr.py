import pandas as pd
import re
import unicodedata

from pathlib import Path
from difflib import SequenceMatcher
from decimal import Decimal
from datetime import datetime
from functools import lru_cache


# ==================== CONFIGURATION ====================

ground_truth = pd.read_csv("dataset/ocr_ground_truth.csv")

ocr_folder = Path("results/psm_experiments")
output_folder = Path("results")

output_folder.mkdir(exist_ok=True)

methods = [
    "grayscale_psm3",
    "grayscale_psm4",
    "grayscale_psm6",
    "grayscale_psm11",
    "upscaling_psm3",
    "upscaling_psm4",
    "upscaling_psm6",
    "upscaling_psm11"
]

SIMILARITY_THRESHOLD = 0.80


# ==================== TEXT NORMALIZATION ====================

def normalize(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    mapping = str.maketrans({
        "а": "a",
        "в": "b",
        "е": "e",
        "к": "k",
        "м": "m",
        "н": "h",
        "о": "o",
        "р": "p",
        "с": "c",
        "т": "t",
        "х": "x",
        "у": "y",
        "ј": "j"
    })

    text = text.translate(mapping)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def similarity(expected, detected):

    return SequenceMatcher(
        None,
        normalize(expected),
        normalize(detected),
        autojunk=False
    ).ratio()


# ==================== PRICE EXTRACTION ====================

PRICE_PATTERN = (
    r"(?<![\d.,])"
    r"\d+[.,]\s*\d{2}"
    r"(?![\d.,])"
)


def extract_prices(text):

    matches = re.findall(PRICE_PATTERN, text)

    return [
        Decimal(
            value.replace(" ", "").replace(",", ".")
        )
        for value in matches
    ]


def clean_product_name(text):

    # Remove quantity multiplied by unit price
    text = re.sub(
        r"\d+(?:[.,]\d+)?\s*[xXхХ×]\s*"
        r"\d+(?:[.,]\s*\d+)?",
        " ",
        text
    )

    # Remove monetary value and optional tax suffix
    text = re.sub(
        r"\s+\d+[.,]\s*\d{2}"
        r"\s*[A-Za-zА-Яа-я0-9]?\s*$",
        "",
        text
    )

    return text.strip()


# ==================== LOAD OCR RESULTS ====================

def load_ocr_results(file_path):

    content = file_path.read_text(encoding="utf-8")

    pattern = (
        r"={60}\s*\n"
        r"RECEIPT:\s*([^\n]+)\n"
        r"={60}\s*\n"
    )

    parts = re.split(pattern, content)

    receipts = {}

    for i in range(1, len(parts), 2):

        image_name = parts[i].strip()
        text = parts[i + 1].strip()

        receipts[image_name] = text

    return receipts


# ==================== PRODUCT CANDIDATES ====================

def create_candidates(lines):

    candidates = []

    for start in range(len(lines)):

        # Support descriptions split across multiple lines
        for size in [1, 2, 3]:

            end = start + size

            if end > len(lines):
                continue

            raw_text = " ".join(lines[start:end])
            cleaned_name = clean_product_name(raw_text)

            if not cleaned_name:
                continue

            candidates.append({
                "start": start,
                "end": end,
                "text": raw_text,
                "name": cleaned_name
            })

    return candidates


# ==================== ORDERED PRODUCT MATCHING ====================

def match_products(descriptions, lines):

    candidates = create_candidates(lines)

    scores = [
        [
            similarity(description, candidate["name"])
            for candidate in candidates
        ]
        for description in descriptions
    ]

    @lru_cache(maxsize=None)
    def solve(product_index, minimum_line):

        if product_index == len(descriptions):
            return 0, ()

        # Allow a product to remain unmatched
        best_score, remaining = solve(
            product_index + 1,
            minimum_line
        )

        best_matches = (None,) + remaining

        for candidate_index, candidate in enumerate(candidates):

            if candidate["start"] < minimum_line:
                continue

            score = scores[product_index][candidate_index]

            if score < SIMILARITY_THRESHOLD:
                continue

            next_score, next_matches = solve(
                product_index + 1,
                candidate["end"]
            )

            total_score = score + next_score

            if total_score > best_score:

                best_score = total_score

                best_matches = (
                    candidate_index,
                ) + next_matches

        return best_score, best_matches

    _, selected = solve(0, 0)

    matches = []

    for product_index, candidate_index in enumerate(selected):

        if candidate_index is None:

            best_similarity = max(
                scores[product_index],
                default=0
            )

            matches.append({
                "matched": False,
                "score": best_similarity,
                "candidate": None
            })

        else:

            matches.append({
                "matched": True,
                "score": scores[product_index][candidate_index],
                "candidate": candidates[candidate_index]
            })

    return matches


# ==================== PRODUCT PRICE MATCHING ====================

def find_product_price(candidate, lines, next_start):

    if candidate is None:
        return None, ""

    raw_text = candidate["text"]

    # Remove quantity and unit-price expressions
    price_text = re.sub(
        r"\d+(?:[.,]\d+)?\s*[xXхХ×]\s*"
        r"\d+(?:[.,]\s*\d+)?",
        " ",
        raw_text
    )

    prices = extract_prices(price_text)

    if prices:
        return prices[-1], raw_text

    # Check nearby lines without crossing the next product
    limit = min(
        candidate["end"] + 2,
        next_start,
        len(lines)
    )

    for index in range(candidate["end"], limit):

        line = lines[index].strip()

        # Standalone monetary value with optional tax suffix
        if re.fullmatch(
            PRICE_PATTERN + r"\s*[A-Za-zА-Яа-я]?",
            line
        ):

            prices = extract_prices(line)

            if prices:
                return prices[-1], raw_text + " | " + line

    return None, raw_text


# ==================== DATE EXTRACTION ====================

def extract_dates(text):

    detected_dates = set()

    patterns = [
        (
            r"(?<!\d)(\d{1,2})\s*[-./]\s*"
            r"(\d{1,2})\s*[-./]\s*(\d{4})(?!\d)",
            "dmy"
        ),
        (
            r"(?<!\d)(\d{4})\s*[-./]\s*"
            r"(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)",
            "ymd"
        ),
        (
            r"(?<!\d)(\d{1,2})\s*[-./]\s*"
            r"(\d{1,2})\s*[-./]\s*(\d{2})(?!\d)",
            "dmy_short"
        )
    ]

    for pattern, date_format in patterns:

        for first, second, third in re.findall(pattern, text):

            try:

                if date_format == "ymd":

                    year = int(first)
                    month = int(second)
                    day = int(third)

                else:

                    day = int(first)
                    month = int(second)
                    year = int(third)

                    if date_format == "dmy_short":
                        year += 2000

                detected_date = datetime(
                    year,
                    month,
                    day
                ).date()

                detected_dates.add(detected_date)

            except ValueError:
                continue

    return detected_dates


# ==================== TOTAL EXTRACTION ====================

def extract_totals(lines):

    labels = [
        "ВКУПЕН ПРОМЕТ",
        "ВКУПНО ЗА ПЛАЌАЊЕ",
        "ВКУПНО ЗА НАПЛАТА",
        "GRAND TOTAL",
        "TOTAL AMOUNT",
        "TOTAL"
    ]

    totals = []

    for index, line in enumerate(lines):

        normalized_line = normalize(line)

        # Avoid VAT totals and subtotals
        if any(
            word in normalized_line
            for word in [
                normalize("ДДВ"),
                "vat",
                "subtotal"
            ]
        ):
            continue

        for label in labels:

            normalized_label = normalize(label)

            prefix = normalized_line[
                :len(normalized_label)
            ]

            if similarity(normalized_label, prefix) < 0.80:
                continue

            prices = extract_prices(line)

            if not prices and index + 1 < len(lines):

                next_line = lines[index + 1].strip()

                if re.fullmatch(PRICE_PATTERN, next_line):

                    prices = extract_prices(next_line)

            if prices:

                totals.append(prices[-1])
                break

    return totals


# ==================== MAIN EVALUATION ====================

summary_results = []
product_details = []
receipt_details = []

total_products = len(ground_truth)
total_receipts = ground_truth["Receipt_ID"].nunique()

print("===== OCR COMPARISON V2 =====")
print("Total products:", total_products)
print("Total receipts:", total_receipts)

for method in methods:

    print("\n" + "=" * 60)
    print("METHOD:", method.upper())
    print("=" * 60)

    ocr_results = load_ocr_results(
        ocr_folder / f"{method}_results.txt"
    )

    correct_products = 0
    correct_prices = 0
    correct_dates = 0
    correct_totals = 0

    similarity_scores = []

    for receipt_id, group in ground_truth.groupby("Receipt_ID"):

        group = group.sort_values("Line_ID").reset_index(
            drop=True
        )

        image_name = group["Image_Name"].iloc[0]

        if image_name not in ocr_results:
            raise ValueError(
                f"Missing OCR result: {method}, {image_name}"
            )

        text = ocr_results[image_name]

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        # ---------- DATE ----------

        expected_date = pd.to_datetime(
            group["Date"].iloc[0]
        ).date()

        detected_dates = extract_dates(text)

        date_correct = expected_date in detected_dates

        correct_dates += int(date_correct)

        # ---------- TOTAL ----------

        expected_total = Decimal(
            str(group["Receipt_Total_MKD"].iloc[0])
        )

        detected_totals = extract_totals(lines)

        total_correct = expected_total in detected_totals

        correct_totals += int(total_correct)

        receipt_details.append({
            "Method": method,
            "Receipt_ID": receipt_id,
            "Image_Name": image_name,
            "Expected_Date": expected_date,
            "Detected_Dates": ", ".join(
                str(date)
                for date in sorted(detected_dates)
            ),
            "Expected_Total": float(expected_total),
            "Detected_Totals": ", ".join(
                str(total)
                for total in detected_totals
            ),
            "Date_Correct": date_correct,
            "Total_Correct": total_correct
        })

        # ---------- PRODUCTS ----------

        descriptions = group["Description"].tolist()

        matches = match_products(
            descriptions,
            lines
        )

        for index, row in group.iterrows():

            match = matches[index]

            product_correct = match["matched"]
            score = match["score"]
            candidate = match["candidate"]

            similarity_scores.append(score)

            detected_price = None
            detected_text = ""

            if product_correct:

                correct_products += 1

                next_start = len(lines)

                # Locate the next matched product
                for following in matches[index + 1:]:

                    if following["candidate"] is not None:

                        next_start = following[
                            "candidate"
                        ]["start"]

                        break

                detected_price, detected_text = (
                    find_product_price(
                        candidate,
                        lines,
                        next_start
                    )
                )

            expected_price = Decimal(
                str(row["Amount_MKD"])
            )

            price_correct = (
                detected_price is not None
                and detected_price == expected_price
            )

            correct_prices += int(price_correct)

            product_details.append({
                "Method": method,
                "Receipt_ID": receipt_id,
                "Line_ID": row["Line_ID"],
                "Expected_Product": row["Description"],
                "Detected_Text": detected_text,
                "Similarity (%)": round(score * 100, 2),
                "Expected_Price": float(expected_price),
                "Detected_Price": (
                    float(detected_price)
                    if detected_price is not None
                    else None
                ),
                "Product_Correct": product_correct,
                "Price_Correct": price_correct,
                "Review_Notes": row["Review_Notes"]
            })

    # ---------- METHOD SUMMARY ----------

    summary_results.append({
        "Method": method,

        "Product Recognition (%)":
            correct_products / total_products * 100,

        "Average Text Similarity (%)":
            sum(similarity_scores) / total_products * 100,

        "Price Recognition (%)":
            correct_prices / total_products * 100,

        "Date Recognition (%)":
            correct_dates / total_receipts * 100,

        "Total Recognition (%)":
            correct_totals / total_receipts * 100,

        "Correct Products": correct_products,
        "Correct Prices": correct_prices,
        "Correct Dates": correct_dates,
        "Correct Totals": correct_totals
    })

    print(f"Products: {correct_products}/{total_products}")
    print(f"Prices: {correct_prices}/{total_products}")
    print(f"Dates: {correct_dates}/{total_receipts}")
    print(f"Totals: {correct_totals}/{total_receipts}")


# ==================== SAVE RESULTS ====================

# ==================== SAVE RESULTS ====================

summary_df = pd.DataFrame(summary_results)
products_df = pd.DataFrame(product_details)
receipts_df = pd.DataFrame(receipt_details)

print("\n===== FINAL PSM COMPARISON =====")

print(
    summary_df.round(2).to_string(index=False)
)

summary_df.to_csv(
    output_folder / "psm_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

products_df.to_csv(
    output_folder / "psm_product_details.csv",
    index=False,
    encoding="utf-8-sig"
)

receipts_df.to_csv(
    output_folder / "psm_receipt_details.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAll PSM comparison results saved successfully!")