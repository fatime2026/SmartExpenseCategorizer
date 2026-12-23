import json
import cv2
import numpy as np
import pytesseract
import argparse

from pathlib import Path
from PIL import Image, ImageOps

from receipt_parser import parse_receipt
from receipt_classifier import classify_receipt


# ==================== CONFIGURATION ====================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

OCR_LANGUAGE = "mkd+eng"

RESULTS_FOLDER = Path("results")


# ==================== IMAGE PREPROCESSING ====================

def preprocess_image(image_source):

    with Image.open(image_source) as source:

        image = ImageOps.exif_transpose(source)
        image = image.convert("RGB")

        image_array = np.array(image)

    grayscale = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    upscaled = cv2.resize(
        grayscale,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    return grayscale, upscaled


# ==================== OCR ====================

def extract_ocr_text(image, psm):

    text = pytesseract.image_to_string(
        image,
        lang=OCR_LANGUAGE,
        config=f"--psm {psm}"
    )

    return text


# ==================== LIVE PIPELINE ====================

def process_receipt(image_source):

    # Step 1: Image preprocessing

    grayscale, upscaled = preprocess_image(
        image_source
    )

    # Step 2: OCR with three configurations

    psm4_text = extract_ocr_text(
        upscaled,
        psm=4
    )

    psm11_text = extract_ocr_text(
        upscaled,
        psm=11
    )

    psm6_text = extract_ocr_text(
        grayscale,
        psm=6
    )

    # Step 3: Hybrid Receipt Parser

    parsed_receipt = parse_receipt(
        psm4_text,
        psm11_text,
        psm6_text
    )

    # Step 4: AI classification

    classified_receipt = classify_receipt(
        parsed_receipt
    )

    # Step 5: Return structured results

    return classified_receipt


# ==================== TERMINAL TEST ====================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Smart Expense Categorizer"
    )

    parser.add_argument(
        "image",
        help="Path to the receipt image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():

        print("Error: Receipt image not found.")
        print("Path:", image_path)

        raise SystemExit(1)

    print("\n===== LIVE RECEIPT PIPELINE =====")

    print("\nProcessing image:", image_path.name)

    receipt = process_receipt(image_path)

    print("\n===== RECEIPT INFORMATION =====")

    print("Date:", receipt.get("Date"))

    print(
        "Receipt total:",
        receipt.get("Receipt_Total_MKD"),
        "MKD"
    )

    print(
        "Calculated total:",
        receipt.get("Calculated_Total_MKD"),
        "MKD"
    )

    print("\n===== EXTRACTED PRODUCTS =====")

    products = receipt.get("Products", [])

    for index, product in enumerate(
        products,
        start=1
    ):

        print("\nProduct", index)

        print(
            "Description:",
            product.get("Description")
        )

        print(
            "Amount:",
            product.get("Amount_MKD"),
            "MKD"
        )

        print(
            "Naive Bayes:",
            product.get("Naive_Bayes_Category")
        )

        print(
            "Logistic Regression:",
            product.get("Logistic_Regression_Category")
        )

        print(
            "Suggested category:",
            product.get("Suggested_Category")
        )

        print(
            "Needs review:",
            product.get("Needs_Review")
        )

    print("\n===== SUMMARY =====")

    print("Products extracted:", len(products))

    print(
        "User verification required:",
        receipt.get("Needs_Review")
    )

    # Save results

    RESULTS_FOLDER.mkdir(exist_ok=True)

    output_path = (
        RESULTS_FOLDER /
        f"live_{image_path.stem}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            receipt,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nResults saved:", output_path)

    print("\n===== PROCESSING COMPLETED =====")