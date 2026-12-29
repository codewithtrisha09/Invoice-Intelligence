
<div align="center">

# 📄 Invoice Intelligence

### From imperfect invoice images to structured data.

**Computer Vision · Document Intelligence · Machine Learning**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_Demo-FF4B4B?logo=streamlit)
![OCR](https://img.shields.io/badge/Tesseract-OCR-blue)
![CPU](https://img.shields.io/badge/Execution-CPU_Only-green)
![Version](https://img.shields.io/badge/Release-V3.0-purple)

**92.31% Synthetic Macro F1 · 284 Synthetic Invoices · 2 ML Experiments**

</div>

---

## Overview

Invoice Intelligence is an end-to-end experimental document
understanding system that transforms invoice photographs and
scanned images into structured JSON.

It combines adaptive OpenCV preprocessing, layout-aware OCR,
supervised machine learning and rule-based extraction.

The application supports manual verification and correction
of extracted fields before exporting results.

## Key Features

### Computer Vision

- Document boundary detection
- Perspective correction
- Automatic deskewing
- Adaptive shadow removal
- Noise reduction
- Contrast enhancement
- Image quality assessment
- Original-image fallback
- Small-image upscaling

### Optical Character Recognition

- Tesseract OCR
- Multiple preprocessing strategies
- Alternative page segmentation modes
- Word-level bounding boxes
- Spatial text reconstruction
- Coverage-aware OCR selection
- OCR diagnostics and runtime measurement

### Machine Learning

- Random Forest candidate classification
- Logistic Regression candidate classification
- Textual, contextual and spatial features
- Hybrid ML and rule-based extraction
- Field-level prediction probabilities
- Vendor-disjoint dataset evaluation
- Persistent trained models

### Interactive Application

- PNG, JPG, JPEG and JFIF uploads
- Five selectable extraction engines
- Original and enhanced image comparison
- OCR bounding box visualization
- Editable extracted fields
- JSON and OCR text downloads
- Synthetic and external benchmark dashboards

---

## System Architecture

```mermaid
flowchart TD
    A[Invoice Image] --> B[OpenCV Preprocessing]
    B --> C[Multiple Image Variants]
    C --> D[Tesseract OCR]
    D --> E[OCR Strategy Selection]
    E --> F[Spatial Text Reconstruction]
    F --> G[Candidate Feature Extraction]
    G --> H[Random Forest]
    G --> I[Logistic Regression]
    F --> J[Rule-Based Extraction]
    H --> K[Field Predictions]
    I --> K
    J --> K
    K --> L[Human Verification]
    L --> M[Structured JSON]
```

## Example Output

Illustrative JSON format:

```json
{
    "vendor_name": "Example Technologies",
    "invoice_number": "INV-2026-001",
    "date": "2026-12-29",
    "total_amount": "990.00"
}
```

Missing fields are represented by empty strings.

---

## Experimental Evaluation

Two controlled experiments were conducted to investigate
the impact of training-data diversity on invoice extraction.

### Experiment 1 — Initial Dataset

- 84 synthetic invoices
- 63 training invoices
- 21 held-out test invoices
- 12 vendor groups
- Four layout configurations
- Seven image conditions
- Vendor-disjoint and layout-disjoint splits

| Method | Macro F1 |
|---|---:|
| Original Regex | 48.81% |
| Enhanced Rules | 98.81% |
| Random Forest | 98.81% |
| Logistic Regression | 98.81% |

Exact document match: **95.24%**

The initial models performed well on synthetic invoices
but generalized poorly to external invoice samples.

### Experiment 2 — Diverse Dataset

The second dataset introduced:

- Personal and company vendor names
- Multiple invoice identifier formats
- Different date formats
- Customer information
- Multiple line items
- Nonzero taxes and discounts
- Due dates
- Colored headers and dark total boxes
- Additional image distortions

Dataset configuration:

| Property | Value |
|---|---:|
| Total invoices | 200 |
| Training invoices | 150 |
| Held-out test invoices | 50 |
| Vendor groups | 20 |
| Layout configurations | 8 |
| Training candidates | 9,935 |
| Model training time | 14.391 seconds |

### Held-Out Synthetic Results

| Method | Vendor F1 | Invoice F1 | Date F1 | Total F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Original Regex | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Enhanced Rules | 80.00% | 98.00% | 100.00% | 66.67% | 86.17% |
| Experiment 1 RF | 88.89% | 0.00% | 30.51% | 0.00% | 29.85% |
| Experiment 2 RF | 100.00% | 100.00% | 100.00% | 69.23% | **92.31%** |
| Experiment 2 LR | 100.00% | 100.00% | 100.00% | 66.67% | 91.67% |
| Hybrid | 100.00% | 100.00% | 100.00% | 66.67% | 91.67% |

### Key Results

- **92.31%** macro F1 on 50 diverse synthetic test invoices.
- **6.14 percentage-point improvement** over enhanced rules.
- **62.46 percentage-point improvement** over the original
  Random Forest model on the same diverse test set.
- **54.00%** exact document match.
- No overlap between designated training and testing
  vendor groups.

The original regex baseline performed poorly on the diverse
dataset, making enhanced rules the more meaningful comparison.

---

## External Invoice Evaluation

Seven externally sourced invoice examples and templates
were collected.

- One development invoice
- Four completed external test invoices
- Two incomplete external templates

The external samples were excluded from model training.

### Completed External Samples

| Method | Macro F1 |
|---|---:|
| Original Regex | 0.00% |
| Enhanced Rules | 26.67% |
| Experiment 1 Random Forest | 0.00% |
| Experiment 2 Random Forest | 28.33% |
| Experiment 2 Logistic Regression | 38.57% |
| Hybrid | 26.67% |

### All Six External Test Samples

| Method | Macro F1 |
|---|---:|
| Enhanced Rules | 21.11% |
| Experiment 1 Random Forest | 4.17% |
| Experiment 2 Random Forest | 23.39% |
| Experiment 2 Logistic Regression | 30.56% |
| Hybrid | 21.11% |

Experiment 2 Random Forest correctly left all four
annotated absent fields empty in the incomplete templates.

These results reveal a substantial synthetic-to-real
generalization gap.

The application is therefore designed as an experimental
human-in-the-loop extraction system, not a production-ready
automated accounting solution.

---

## Technical Stack

| Component | Technology |
|---|---|
| Language | Python |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |
| OCR | Tesseract, PyTesseract |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas |
| Model Persistence | Joblib |
| Application | Streamlit |

## Project Structure

```text
Invoice-Intelligence/
├── app.py
├── core.py
├── preprocessing.py
├── ocr_engine.py
├── field_extractor.py
├── ml_extractor.py
├── generate_dataset.py
├── generate_diverse.py
├── benchmark_v3.py
├── train_final.py
├── train_diverse.py
├── train_eval.py
├── test_preprocessing.py
├── test_ocr.py
├── test_extraction.py
├── experiment_1/
│   ├── model.joblib
│   ├── logistic_model.joblib
│   └── final_metrics.json
├── experiment_2/
│   ├── model.joblib
│   ├── logistic_model.joblib
│   └── final_metrics.json
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/codewithtrisha09/Invoice-Intelligence.git
cd Invoice-Intelligence
```

Create a Python environment:

```bash
conda create -n invoice python=3.11 -y
conda activate invoice
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install Tesseract OCR separately.

Windows installation instructions:

https://github.com/UB-Mannheim/tesseract/wiki

The application supports the default Windows installation
location:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

On Ubuntu:

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

Select an extraction engine, upload an invoice, analyze
the document, verify the extracted fields and download JSON.

## Reproduce the Experiments

### Experiment 1

```bash
python generate_dataset.py --count 84
python benchmark_v3.py
python train_final.py
```

### Experiment 2

```bash
python generate_diverse.py --count 200
python benchmark_v3.py --dataset dataset_diverse
python train_diverse.py
```

Experiment 2 additionally requires the external invoice
images and their annotation manifest in `real_invoices/`,
as well as the saved Experiment 1 model.

OCR checkpoints allow interrupted benchmark processing
to resume without repeating completed documents.

---

## Limitations

- Synthetic performance does not represent real-world accuracy.
- External evaluation uses a small collection of sample invoices.
- Invoice number extraction remains unreliable on external samples.
- OCR errors propagate into downstream field extraction.
- Vendor and customer identification can be ambiguous.
- Prediction probabilities are not calibrated.
- Experiment 2 shares layout configurations between splits.
- Experiment 2's held-out distortion coverage was limited
  to blur and low-contrast images.
- Human verification is required before using extracted data
  for financial or accounting purposes.

## Future Work

- Training with larger annotated real-invoice datasets
- Layout-aware document transformers
- Improved small-text recognition
- Better seller and customer differentiation
- Calibrated field confidence
- Arithmetic consistency validation
- Multilingual invoice support
- Broader independent evaluation

---

<div align="center">

### Developed by Trisha Shetty

Computer Vision · Artificial Intelligence · Software Engineering

[GitHub](https://github.com/codewithtrisha09) |
[LinkedIn](https://www.linkedin.com/in/trisha-shetty-057a5836a/)

**Build. Test. Evaluate. Improve.**

</div>
