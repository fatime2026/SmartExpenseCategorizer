import cv2
import numpy as np
import pytesseract
import shutil
import time

from PIL import Image, ImageOps
from pathlib import Path


# ==================== CONFIGURATION ====================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

receipt_folder = Path("receipts")

previous_folder = Path("results/ocr_experiments")

output_folder = Path("results/psm_experiments")

output_folder.mkdir(parents=True, exist_ok=True)

methods = ["grayscale", "upscaling"]

psm_modes = [3, 4, 6, 11]

images = sorted([
    file for file in receipt_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    and "_processed" not in file.stem
])


# ==================== PREPROCESSING ====================

def preprocess_image(image, method):

    gray = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2GRAY
    )

    if method == "grayscale":
        return gray

    if method == "upscaling":

        return cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

    raise ValueError(f"Unknown method: {method}")


# ==================== EXPERIMENTS ====================

print("===== TESSERACT PSM OPTIMIZATION =====")

print("Total receipts:", len(images))
print("Preprocessing methods:", len(methods))
print("PSM configurations:", len(psm_modes))

print(
    "Total combinations:",
    len(images) * len(methods) * len(psm_modes)
)

start_time = time.time()

successful = 0
failed = 0
reused = 0

for method in methods:

    for psm in psm_modes:

        experiment_name = f"{method}_psm{psm}"

        print("\n" + "=" * 60)
        print("EXPERIMENT:", experiment_name.upper())
        print("=" * 60)

        output_file = (
            output_folder /
            f"{experiment_name}_results.txt"
        )

        # Reuse previous PSM 3 results
        if psm == 3:

            previous_file = (
                previous_folder /
                f"{method}_results.txt"
            )

            if previous_file.exists():

                shutil.copyfile(
                    previous_file,
                    output_file
                )

                reused += len(images)

                print("Previous PSM 3 results reused.")

                continue

        # Run new OCR experiments
        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as output:

            for i, file in enumerate(images, start=1):

                print(
                    f"[{i}/{len(images)}] "
                    f"{file.name}"
                )

                try:

                    with Image.open(file) as source:

                        image = ImageOps.exif_transpose(
                            source
                        ).convert("RGB")

                    processed = preprocess_image(
                        image,
                        method
                    )

                    text = pytesseract.image_to_string(
                        processed,
                        lang="mkd+eng",
                        config=f"--psm {psm}"
                    )

                    output.write("\n" + "=" * 60 + "\n")

                    output.write(
                        f"RECEIPT: {file.name}\n"
                    )

                    output.write("=" * 60 + "\n")
                    output.write(text + "\n")

                    successful += 1

                except Exception as error:

                    failed += 1

                    output.write(
                        f"\nERROR: {file.name}: {error}\n"
                    )

                    print("Error:", error)

        print("Results saved:", output_file)


# ==================== FINAL SUMMARY ====================

elapsed = time.time() - start_time

print("\n===== PSM EXPERIMENTS COMPLETED =====")

print("Reused OCR results:", reused)
print("Successful new experiments:", successful)
print("Failed experiments:", failed)
print("Total processed:", reused + successful + failed)

print(f"Execution time: {elapsed:.2f} seconds")

print("Results folder:", output_folder)