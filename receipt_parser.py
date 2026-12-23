import re
import json
import unicodedata

from decimal import Decimal
from datetime import datetime, date
from difflib import SequenceMatcher
from pathlib import Path


# ==================== CONFIGURATION ====================

PRICE_PATTERN = r"(?<![\d.,])\d+[.,]\s*\d{2}(?![\d.,])"

QUANTITY_PATTERN = (
    r"\d+(?:[.,]\d+)?\s*[xXхХ×]+\s*"
    r"\d+(?:[.,]\s*\d+)?"
)

MATCH_THRESHOLD = 0.65


# ==================== NORMALIZATION ====================

def normalize(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    mapping = str.maketrans({
        "а": "a", "в": "b", "е": "e",
        "к": "k", "м": "m", "н": "h",
        "о": "o", "р": "p", "с": "c",
        "т": "t", "х": "x", "у": "y",
        "ј": "j"
    })

    text = text.translate(mapping)
    text = re.sub(r"[^\w\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def similarity(first, second):

    return SequenceMatcher(
        None,
        normalize(first),
        normalize(second),
        autojunk=False
    ).ratio()


def get_lines(text):

    return [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]


# ==================== PRICE EXTRACTION ====================

def extract_prices(text):

    matches = re.findall(PRICE_PATTERN, text)

    return [
        float(Decimal(
            value.replace(" ", "").replace(",", ".")
        ))
        for value in matches
    ]


def find_line_price(line):

    # Price should appear at the end of a product line.
    # A tax-group character may follow the price.

    pattern = (
        PRICE_PATTERN
        + r"\s*(?:[АБВГABCDTГбв68])?\s*[|#.:;]*\s*$"
    )

    match = re.search(pattern, line)

    if match is None:
        return None, line

    # Do not interpret percentages as prices.
    if "%" in match.group():
        return None, line

    prices = extract_prices(match.group())

    if not prices:
        return None, line

    description = line[:match.start()].strip()

    return prices[-1], description


# ==================== HEADER AND FOOTER ====================

def matches_label(line, labels, threshold=0.75):

    normalized_line = normalize(line)

    for label in labels:

        target = normalize(label)

        if target in normalized_line:
            return True

        prefix = normalized_line[:len(target)]

        if similarity(prefix, target) >= threshold:
            return True

    return False


def is_header(line):

    labels = [
        "ДДВ БРОЈ",
        "ДАН БРОЈ",
        "ДАНОЧЕН БРОЈ",
        "ДДВ БР",
        "ANB БРОЈ",
        "ДАНОЧЕН БР",
        "VAT NUMBER",
        "TAX NUMBER"
    ]

    if matches_label(line, labels):
        return True

    if re.search(
        r"(?:MK|МК|MК|МK)\s*[\w@]{8,}",
        line,
        re.IGNORECASE
    ):
        return True

    return False


def is_footer(line):

    labels = [
        "ПРОМЕТ ОД",
        "ПРОМЕТ ОД МАКЕДОНСКИ",
        "ВКУПЕН ПРОМЕТ",
        "ВКУПНО ДДВ",
        "ДДВ ОД МАКЕДОНСКИ",
        "ВКУПНО ЗА ПЛАЌАЊЕ",
        "TOTAL",
        "SUBTOTAL",
        "ВО ГОТОВО",
        "ЗА ВРАЌАЊЕ",
        "ВРАТЕН КУСУР"
    ]

    return matches_label(line, labels, 0.72)


def is_metadata(line):

    labels = [
        "ФИСКАЛНА СМЕТКА",
        "ПОС СМЕТКА",
        "ДАТУМ",
        "ДАТУМ И ВРЕМЕ",
        "ПУМПА БР",
        "ПОВЕЛЕТЕ ПОВТОРНО"
    ]

    if is_header(line):
        return True

    if matches_label(line, labels):
        return True

    if re.search(r"\d{1,2}:\d{2}:\d{2}", line):
        return True

    return False


def is_noise(line):

    letters = [
        character
        for character in line
        if character.isalpha()
    ]

    if not letters:
        return True

    if len(line) > 35 and " " not in line:
        return True

    if len(letters) < 3:
        return True

    return False


def get_product_section(text):

    lines = get_lines(text)

    header_positions = []

    for index, line in enumerate(lines):

        if is_footer(line):
            break

        if is_header(line):
            header_positions.append(index)

    if not header_positions:
        return []

    start = header_positions[-1] + 1

    product_lines = []

    for line in lines[start:]:

        if is_footer(line):
            break

        if is_metadata(line):
            continue

        product_lines.append(line)

    return product_lines


# ==================== PRODUCT CLEANING ====================

def clean_description(text):

    text = re.sub(QUANTITY_PATTERN, " ", text)

    text = re.sub(
        r"^[\s#|:;=*]+",
        "",
        text
    )

    text = re.sub(
        r"[\s#|:;=*]+$",
        "",
        text
    )

    return re.sub(r"\s+", " ", text).strip()


def has_product_name(text):

    return sum(
        character.isalpha()
        for character in text
    ) >= 3


# ==================== PRODUCT EXTRACTION ====================

def extract_products(text, source):

    lines = get_product_section(text)

    products = []
    pending = []

    for line in lines:

        # Remove quantity and unit-price expressions.

        cleaned_line = re.sub(
            QUANTITY_PATTERN,
            " ",
            line
        ).strip()

        if not cleaned_line:
            continue

        price, description_part = find_line_price(
            cleaned_line
        )

        # Preserve percentages and possible package sizes.

        if (
            price is not None
            and re.search(r"\d+[.,]\d{2}$", cleaned_line)
            and description_part
            and "%" not in cleaned_line
            and price < 5
            and not pending
        ):

            # A small amount without a tax marker is
            # ambiguous. Keep it for the following line.

            pending.append(cleaned_line)
            continue

        if price is not None:

            description = clean_description(
                " ".join(pending + [description_part])
            )

            if has_product_name(description):

                products.append({
                    "Description": description,
                    "Amount_MKD": price,
                    "Source": source,
                    "Needs_Review": True
                })

                pending = []

        else:

            if not is_noise(cleaned_line):
                pending.append(cleaned_line)

            elif pending and re.search(
                r"\d",
                cleaned_line
            ):
                pending.append(cleaned_line)

    if pending:

        description = clean_description(
            " ".join(pending)
        )

        if has_product_name(description):

            products.append({
                "Description": description,
                "Amount_MKD": None,
                "Source": source,
                "Needs_Review": True
            })

    return products


# ==================== HYBRID PRODUCT MATCHING ====================

def merge_products(primary, alternatives):

    merged = []

    used = {
        source: set()
        for source in alternatives
    }

    for product in primary:

        result = product.copy()

        result["Alternative_Descriptions"] = []
        result["Alternative_Prices"] = []
        result["Review_Notes"] = []

        for source, candidates in alternatives.items():

            best_index = None
            best_score = 0

            for index, candidate in enumerate(candidates):

                if index in used[source]:
                    continue

                score = similarity(
                    product["Description"],
                    candidate["Description"]
                )

                if score > best_score:

                    best_score = score
                    best_index = index

            if (
                best_index is None
                or best_score < MATCH_THRESHOLD
            ):
                continue

            candidate = candidates[best_index]

            used[source].add(best_index)

            result["Alternative_Descriptions"].append({
                "Text": candidate["Description"],
                "Source": source,
                "Similarity": round(best_score * 100, 2)
            })

            alternative_price = candidate["Amount_MKD"]

            if alternative_price is not None:

                result["Alternative_Prices"].append({
                    "Amount_MKD": alternative_price,
                    "Source": source
                })

                if result["Amount_MKD"] is None:

                    result["Amount_MKD"] = alternative_price
                    result["Source"] = source

                    result["Review_Notes"].append(
                        "Missing price recovered from "
                        + source
                    )

                elif result["Amount_MKD"] != alternative_price:

                    result["Review_Notes"].append(
                        "Price disagreement between OCR methods"
                    )

        merged.append(result)

    # Keep unmatched alternatives separately.
    # Do not automatically add them to the expense list.

    unmatched = []

    for source, candidates in alternatives.items():

        for index, candidate in enumerate(candidates):

            if index not in used[source]:

                unmatched.append(candidate)

    return merged, unmatched


# ==================== DATE EXTRACTION ====================

def extract_date_candidates(text):

    pattern = (
        r"(?<!\d)"
        r"(\d{1,2})\s*[-./]\s*"
        r"(\d{1,2})\s*[-./]\s*"
        r"(\d{4})(?!\d)"
    )

    candidates = []

    for day, month, year in re.findall(pattern, text):

        try:

            detected = datetime(
                int(year),
                int(month),
                int(day)
            ).date()

            # Reject implausible dates for current expenses.
            # Never automatically rewrite incorrect years.

            if detected.year < 2020:
                continue

            if detected > date.today():
                continue

            value = detected.isoformat()

            if value not in candidates:
                candidates.append(value)

        except ValueError:
            continue

    return candidates


def select_date(texts):

    candidates = []

    for source, text in texts.items():

        for value in extract_date_candidates(text):

            candidates.append({
                "Date": value,
                "Source": source
            })

    unique_dates = list(dict.fromkeys(
        item["Date"]
        for item in candidates
    ))

    if len(unique_dates) == 1:
        return unique_dates[0], candidates

    if len(unique_dates) > 1:

        # Accept agreement between at least two methods.

        counts = {
            value: sum(
                item["Date"] == value
                for item in candidates
            )
            for value in unique_dates
        }

        ranked = sorted(
            counts,
            key=counts.get,
            reverse=True
        )

        if (
            counts[ranked[0]] >= 2
            and counts[ranked[0]] > counts[ranked[1]]
        ):
            return ranked[0], candidates

    return None, candidates


# ==================== TOTAL EXTRACTION ====================

def extract_total_candidates(text):

    labels = [
        "ВКУПЕН ПРОМЕТ",
        "ВКУПНО ЗА ПЛАЌАЊЕ",
        "ВКУПНО ЗА НАПЛАТА",
        "GRAND TOTAL",
        "TOTAL AMOUNT",
        "TOTAL"
    ]

    lines = get_lines(text)

    totals = []

    for index, line in enumerate(lines):

        normalized_line = normalize(line)

        if normalize("ДДВ") in normalized_line:
            continue

        if "subtotal" in normalized_line:
            continue

        if not matches_label(line, labels, 0.80):
            continue

        prices = extract_prices(line)

        if prices:

            totals.append(prices[-1])
            continue

        if index + 1 < len(lines):

            next_line = lines[index + 1]

            if re.fullmatch(PRICE_PATTERN, next_line):

                prices = extract_prices(next_line)

                if prices:
                    totals.append(prices[-1])

    return list(dict.fromkeys(totals))


def select_total(texts):

    candidates = []

    for source, text in texts.items():

        for value in extract_total_candidates(text):

            candidates.append({
                "Amount_MKD": value,
                "Source": source
            })

    unique_totals = list(dict.fromkeys(
        item["Amount_MKD"]
        for item in candidates
    ))

    if len(unique_totals) == 1:
        return unique_totals[0], candidates

    if len(unique_totals) > 1:

        counts = {
            value: sum(
                item["Amount_MKD"] == value
                for item in candidates
            )
            for value in unique_totals
        }

        ranked = sorted(
            counts,
            key=counts.get,
            reverse=True
        )

        if (
            counts[ranked[0]] >= 2
            and counts[ranked[0]] > counts[ranked[1]]
        ):
            return ranked[0], candidates

    # Preserve conflicting totals for manual review.

    return None, candidates


# ==================== HYBRID RECEIPT PARSER ====================

def parse_receipt(psm4_text, psm11_text, psm6_text):

    primary = extract_products(
        psm4_text,
        "upscaling_psm4"
    )

    alternative_11 = extract_products(
        psm11_text,
        "upscaling_psm11"
    )

    alternative_6 = extract_products(
        psm6_text,
        "grayscale_psm6"
    )

    # Use PSM 6 as fallback if PSM 4 finds nothing.

    if not primary:

        primary = alternative_6
        alternative_6 = []

    if not primary:

        primary = alternative_11
        alternative_11 = []

    products, unmatched = merge_products(
        primary,
        {
            "upscaling_psm11": alternative_11,
            "grayscale_psm6": alternative_6
        }
    )

    texts = {
        "grayscale_psm6": psm6_text,
        "upscaling_psm4": psm4_text,
        "upscaling_psm11": psm11_text
    }

    receipt_date, date_candidates = select_date(texts)

    receipt_total, total_candidates = select_total(texts)

    calculated_total = round(
        sum(
            product["Amount_MKD"]
            for product in products
            if product["Amount_MKD"] is not None
        ),
        2
    )

    difference = None

    if receipt_total is not None:

        difference = round(
            receipt_total - calculated_total,
            2
        )

    return {
        "Date": receipt_date,
        "Date_Candidates": date_candidates,
        "Receipt_Total_MKD": receipt_total,
        "Total_Candidates": total_candidates,
        "Calculated_Total_MKD": calculated_total,
        "Difference_MKD": difference,
        "Products": products,
        "Unmatched_Candidates": unmatched,
        "Needs_Review": True
    }


# ==================== LOAD OCR RESULTS ====================

def load_ocr_results(file_path):

    content = Path(file_path).read_text(
        encoding="utf-8"
    )

    pattern = (
        r"={60}\s*\n"
        r"RECEIPT:\s*([^\n]+)\n"
        r"={60}\s*\n"
    )

    parts = re.split(pattern, content)

    receipts = {}

    for index in range(1, len(parts), 2):

        receipts[parts[index].strip()] = (
            parts[index + 1].strip()
        )

    return receipts


# ==================== TESTING ====================

if __name__ == "__main__":

    folder = Path("results/psm_experiments")

    output_folder = Path("results")
    output_folder.mkdir(exist_ok=True)

    psm4_results = load_ocr_results(
        folder / "upscaling_psm4_results.txt"
    )

    psm11_results = load_ocr_results(
        folder / "upscaling_psm11_results.txt"
    )

    psm6_results = load_ocr_results(
        folder / "grayscale_psm6_results.txt"
    )

    all_receipts = {}

    total_products = 0
    receipts_with_products = 0

    print("===== HYBRID RECEIPT PARSER V2 =====")

    for image_name in psm4_results:

        receipt = parse_receipt(
            psm4_results.get(image_name, ""),
            psm11_results.get(image_name, ""),
            psm6_results.get(image_name, "")
        )

        all_receipts[image_name] = receipt

        print("\n" + "=" * 60)
        print("RECEIPT:", image_name)
        print("=" * 60)

        print("Date:", receipt["Date"])
        print("Receipt total:", receipt["Receipt_Total_MKD"])
        print("Calculated total:", receipt["Calculated_Total_MKD"])
        print("Difference:", receipt["Difference_MKD"])

        print("\nExtracted products:")

        for index, product in enumerate(
            receipt["Products"],
            start=1
        ):

            print(
                f"{index}. "
                f"{product['Description']} | "
                f"{product['Amount_MKD']} MKD"
            )

            for note in product["Review_Notes"]:
                print("   Review:", note)

        count = len(receipt["Products"])

        total_products += count

        if count > 0:
            receipts_with_products += 1

        print("\nProducts extracted:", count)

        print(
            "Unmatched alternative candidates:",
            len(receipt["Unmatched_Candidates"])
        )

        print("User review required: Yes")

    output_file = (
        output_folder / "receipt_parser_v2.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_receipts,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n===== FINAL SUMMARY =====")

    print("Total receipts:", len(all_receipts))
    print("Receipts with products:", receipts_with_products)
    print("Total extracted products:", total_products)
    print("Results saved:", output_file)

    print("\n===== PARSING COMPLETED =====")