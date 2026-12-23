# Smart Expense Categorizer

**An AI-powered personal expense management application that turns receipt photos into categorized expenses.**

Smart Expense Categorizer combines optical character recognition (OCR), machine learning and a responsive web interface to help users record, organize and understand their spending. It is designed primarily for Macedonian fiscal receipts, with support for English product names and Latin/Cyrillic text variants.

Developed by **Fatime Jusufi** — Introduction to Artificial Intelligence (ECS-609), South East European University.

## Features

- **Receipt recognition:** upload a receipt photo from a desktop or mobile device, including photos taken through the mobile browser's upload interface.
- **Hybrid OCR parser:** extract product descriptions, amounts, receipt dates and totals using multiple OCR configurations.
- **AI categorization:** compare predictions from Naive Bayes and Logistic Regression across 12 expense categories.
- **Human-in-the-loop verification:** review and correct extracted products, amounts and categories before saving.
- **Personal accounts:** register, sign in and manage monthly income; each user has a separate expense history.
- **Spending dashboard:** visualize monthly expenses, remaining income and spending by category.
- **Overspending alerts:** rule-based warnings informed by income and recent spending history.
- **Responsive interface:** a single Streamlit application styled with CSS for desktop, iPhone and Android browsers.

## How it works

```mermaid
flowchart TD
    A[Receipt photo] --> B[Image preprocessing]
    B --> C[Tesseract OCR]
    C --> D[Hybrid receipt parser]
    D --> E[Naive Bayes and Logistic Regression]
    E --> F[User review and confirmation]
    F --> G[(SQLite database)]
    G --> H[Dashboard and spending alerts]
```

OCR reads the text in a photograph; the parser transforms that text into structured receipt information. The saved machine learning models then predict product categories from the extracted descriptions and amounts. Users verify the results before the application stores the receipt and its products.

## Technology stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Machine learning | scikit-learn, TF-IDF, Naive Bayes, Logistic Regression |
| Data processing | pandas, NumPy |
| OCR and image processing | Tesseract (mkd + eng), OpenCV, Pillow, pytesseract |
| Model persistence | joblib |
| Database | SQLite |
| User interface | Streamlit, CSS |
| Version control | Git, GitHub |

## Machine learning and evaluation

The synthetic dataset contains **5,431 samples in 12 categories**. Product-family grouping prevents variants of the same product from appearing in both training and evaluation sets. The final evaluation uses 4,325 development samples with five-fold stratified group cross-validation, plus a separate test set of 1,106 samples.

Text normalization unifies spelling and script variants. Character n-grams and TF-IDF represent product descriptions numerically, with transaction amounts used as additional information in the final classification experiments.

### Synthetic dataset results

| Model | Mean CV accuracy | Test accuracy | Test balanced accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Naive Bayes | 70.15% | 66.37% | 63.76% | 67.14% |
| Logistic Regression | **77.06%** | **74.23%** | **72.96%** | **71.67%** |

### Real receipt evaluation (manually transcribed)

The real-world evaluation contains **14 receipts and 46 product rows**. It tests classification independently of OCR by using manually transcribed descriptions and amounts.

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Naive Bayes | 78.26% | **64.10%** | 48.40% |
| Logistic Regression | **82.61%** | 48.72% | 48.33% |

Results should be interpreted carefully: 39 of the 46 products belong to Food & Beverages, so a majority-class baseline achieves 84.78%. The sample is small and imbalanced; it does not establish general classification accuracy for all categories.

## OCR optimization

Six image preprocessing configurations were evaluated: original image, grayscale, upscaling, Otsu thresholding, adaptive thresholding, and denoising followed by Otsu. Grayscale and upscaling were selected for further optimization using Tesseract's Page Segmentation Modes (PSM 3, 4, 6 and 11).

The hybrid parser combines three configurations:

| Configuration | Reason for selection | Best measured field |
|---|---|---:|
| Upscaling + PSM 11 | Product recognition | 89.13% |
| Upscaling + PSM 4 | Price recognition | 30.43% |
| Grayscale + PSM 6 | Date and total extraction | 57.14% date recognition |

The parser removes irrelevant text, compares alternative extraction candidates and flags missing or conflicting values for user review.

### Hybrid parser results

| Metric | Result |
|---|---:|
| Expected products | 46 |
| Detected products | 43 |
| Matched products | 36 |
| Product extraction precision | 83.72% |
| Product extraction recall | 78.26% |
| Product extraction F1 | **80.90%** |
| Price recognition | 32.61% |
| Date recognition | 78.57% |
| Receipt total recognition | 14.29% |

### End-to-end OCR + AI results

| Model | Classification accuracy on matched products | End-to-end F1 |
|---|---:|---:|
| Naive Bayes | 77.78% | 63.64% |
| Logistic Regression | **80.56%** | **65.91%** |

End-to-end F1 accounts for errors across the extraction and classification pipeline. These OCR experiments use the same small set of receipts for configuration comparison and evaluation, so the results are exploratory rather than an independent benchmark.

## Database and authentication

The SQLite database connects three main entities:

```mermaid
erDiagram
    USERS ||--o{ RECEIPTS : owns
    RECEIPTS ||--o{ EXPENSES : contains
```

- `users`: account information and monthly income.
- `receipts`: user-associated receipt date, image reference and total.
- `expenses`: receipt-associated products, amounts and confirmed categories.

Account separation was tested manually with two accounts. The prototype uses authentication and session state to keep expense records associated with the corresponding user. This is an academic prototype, not a production security certification.

## Getting started (Windows)

### Prerequisites

- Python (the development environment used Python 3.14).
- Tesseract OCR installed separately, with **Macedonian (mkd)** and **English (eng)** language data.
- Git, if cloning the repository.

### Installation

Clone the repository and change to the branch containing the latest implementation:

```powershell
git clone https://github.com/fatime2026/SmartExpenseCategorizer.git
cd SmartExpenseCategorizer
git switch feature/model-improvement
```

Install the Python dependencies:

```powershell
python -m pip install streamlit pandas numpy scikit-learn joblib pytesseract Pillow opencv-python plotly
```

For reliable model loading, use the same scikit-learn version as the environment that created the serialized models. The installation command above lists the project's main dependencies; it is not a pinned lockfile.

Verify the Tesseract installation and installed languages (adjust the executable path if necessary):

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

### Run the application

```powershell
python database.py
python -m streamlit run app.py
```

Open `http://localhost:8501`, create an account and upload a receipt image.

### Test on a phone

On a trusted local Wi-Fi network, run:

```powershell
python -m streamlit run app.py --server.address 0.0.0.0
```

Open the network URL printed by Streamlit on a phone connected to the same network. This is local browser access, not a native mobile app or a public deployment.

## Project structure

```text
SmartExpenseCategorizer/
├── app.py                     # Streamlit application
├── auth.py                    # Login, registration and profile
├── dashboard.py               # Spending visualizations
├── database.py                # SQLite persistence
├── spending_alerts.py         # Rule-based spending warnings
├── style.css                  # Responsive styling
├── text_normalization.py      # Product description normalization
├── evaluate_improved.py       # Final model training and evaluation
├── evaluate_ocr.py            # OCR optimization experiments
├── compare_ocr.py             # OCR comparison metrics
├── receipt_parser.py          # Hybrid receipt extraction
├── receipt_classifier.py      # ML inference
├── receipt_pipeline.py        # End-to-end workflow
├── evaluate_parser.py         # Parser evaluation
├── evaluate_pipeline.py       # OCR + AI evaluation
├── models/                    # Serialized classification models
├── dataset/                   # Dataset and supporting data
└── results/                   # Evaluation summaries
```

## Privacy, limitations and future work

Real receipt images, personal financial records and the local SQLite database are excluded from the public repository. Reproducing the real-receipt evaluation requires separately supplied local receipt data and ground truth.

OCR quality depends on image clarity and receipt layout. Price and total recognition remain the primary limitations, so user confirmation is essential. Mobile processing can take over a minute in local testing; runtime optimization is a future improvement.

Future work includes collecting a larger and more balanced real-world evaluation set, improving OCR extraction and speed, and exploring monthly spending forecasts. Forecasting has **not yet been implemented**.

---

**Fatime Jusufi** · BSc Computer Science and Technologies  
South East European University · 2026
