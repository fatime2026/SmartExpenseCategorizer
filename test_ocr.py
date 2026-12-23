import pytesseract
from PIL import Image, ImageOps
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

receipt_folder = Path("receipts")
output_folder = Path("results")
output_folder.mkdir(exist_ok=True)

images = sorted([
    file for file in receipt_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    and "_processed" not in file.stem
])

print(f"Total images: {len(images)}")

with open(
    output_folder / "ocr_results.txt",
    "w",
    encoding="utf-8"
) as output:

    for i, file in enumerate(images, start=1):

        print(f"[{i}/{len(images)}] Processing {file.name}...")

        try:
            image = ImageOps.exif_transpose(Image.open(file))

            text = pytesseract.image_to_string(
                image,
                lang="mkd+eng",
                config="--psm 3"
            )

            output.write("\n" + "=" * 60 + "\n")
            output.write(f"RECEIPT: {file.name}\n")
            output.write("=" * 60 + "\n")
            output.write(text + "\n")

        except Exception as error:
            output.write(f"\nERROR: {file.name}: {error}\n")
            print(f"Error: {file.name}")

print("\nOCR testing completed!")
print("Results saved in results/ocr_results.txt")