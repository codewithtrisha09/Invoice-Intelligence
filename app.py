from train_diverse import hybrid_predict
import json
import hashlib
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ocr_engine import run_ocr
from field_extractor import extract_fields
from ml_extractor import predict_fields
from core import baseline

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📄",
    layout="wide"
)

# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_models():

    models = {}

    paths = {
        "Random Forest": "experiment_2/model.joblib",
        "Logistic Regression": "experiment_2/logistic_model.joblib"
    }

    for name, filename in paths.items():
        path = BASE_DIR / filename

        if path.exists():
            models[name] = joblib.load(path)

    return models
@st.cache_data
def load_benchmark():

    path = BASE_DIR / "experiment_2" / "final_metrics.json"

    if not path.exists():
        return None

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    report["overall"]["random_forest"] = (
        report["overall"].pop("experiment_2_rf")
    )

    report["overall"]["logistic_regression"] = (
        report["overall"].pop("experiment_2_lr")
    )

    for methods in report["by_distortion"].values():

        methods["random_forest"] = (
            methods.pop("experiment_2_rf")
        )

        methods["logistic_regression"] = (
            methods.pop("experiment_2_lr")
        )

    return report

# ==================================================
# IMAGE VISUALIZATION
# ==================================================

def draw_bounding_boxes(image, words):

    if image.ndim == 2:

        canvas = cv2.cvtColor(
            image, cv2.COLOR_GRAY2RGB
        )

    else:

        canvas = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

    for word in words:

        x = word["x"]
        y = word["y"]
        w = word["width"]
        h = word["height"]

        confidence = word["confidence"]

        if confidence >= 0.85:
            color = (34, 197, 94)

        elif confidence >= 0.60:
            color = (245, 158, 11)

        else:
            color = (239, 68, 68)

        cv2.rectangle(
            canvas,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

    return canvas

# ==================================================
# OCR PIPELINE
# ==================================================

@st.cache_data(max_entries=1, show_spinner=False)
def process_image(file_bytes):

    array = np.frombuffer(
        file_bytes, dtype=np.uint8
    )

    image = cv2.imdecode(
        array, cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Unable to decode uploaded image."
        )

    result = run_ocr(image)

    return image, result

# ==================================================
# EXTRACTION PIPELINE
# ==================================================

def extract_invoice(result, extraction_mode, models):

    start = time.perf_counter()
    lines = result["lines"]

    if extraction_mode in models:

        fields, scores = predict_fields(
            models[extraction_mode], lines
        )

    elif extraction_mode == "Hybrid ML + Rules":

        fields = hybrid_predict(
            models["Random Forest"], lines
        )
        scores = {}

    elif extraction_mode == "Original regex":

        fields = baseline(lines)
        scores = {}

    else:

        fields = extract_fields(lines)
        scores = {}

    elapsed = time.perf_counter() - start

    return fields, scores, elapsed

# ==================================================
# HEADER
# ==================================================

st.title("Invoice Intelligence")

st.caption(
    "V3.0 Final | Adaptive Computer Vision "
    "• Layout-Aware OCR • Machine Learning"
)

available_models = load_models()
benchmark = load_benchmark()

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("System Information")

    st.success("OCR Engine: Tesseract")

    extraction_mode = st.selectbox(
        "Extraction Engine",
        options=[
             *available_models.keys(),
    *(["Hybrid ML + Rules"]
      if "Random Forest" in available_models else []),
    "Enhanced rule-based",
    "Original regex"
        ]
    )

    if extraction_mode in available_models:
        st.success("Trained ML model loaded")
    elif extraction_mode == "Hybrid ML + Rules":
        st.info("Hybrid ML and rules active")
    else:
        st.info("Rule-based extraction active")

    if not available_models:

        st.warning(
            "No trained models found. "
            "Run python train_diverse.py."
        )

    st.divider()

    st.markdown("""
    **Processing Pipeline**

    1. Document detection
    2. Perspective correction
    3. Adaptive image enhancement
    4. Deskewing
    5. Multi-pass OCR
    6. Field extraction
    7. Structured JSON
    """)

    st.divider()

    if benchmark:

        st.subheader("Verified Benchmark")

        rf = benchmark["overall"]["random_forest"]
        lr = benchmark["overall"]["logistic_regression"]
        regex = benchmark["overall"]["regex"]

        improvement = (
            rf["macro_f1"] - regex["macro_f1"]
        ) * 100

        st.metric(
            "Random Forest Macro F1",
            f"{rf['macro_f1']:.2%}",
            delta=f"+{improvement:.2f} pp vs regex"
        )

        st.metric(
            "Exact Document Match",
            f"{rf['exact_match_accuracy']:.2%}"
        )

        st.caption(
            f"Evaluated on "
            f"{benchmark['dataset']['test']} "
            "held-out synthetic invoices."
        )

    st.divider()

    st.caption(
        "CPU-friendly • Local processing "
        "• No external API"
    )

    st.caption("Developed by Trisha Shetty")

# ==================================================
# FILE UPLOAD
# ==================================================

uploaded = st.file_uploader(
    "Upload an invoice photograph or scan",
    type=["png", "jpg", "jpeg", "jfif"],
    help="Supported formats: PNG, JPG, JPEG, JFIF"
)

# ==================================================
# BENCHMARK DASHBOARD
# ==================================================

def show_benchmark():

    if not benchmark:

        st.info("Benchmark results not available.")
        return

    overall = benchmark["overall"]

    st.subheader("Model Performance")

    names = {
        "regex": "Original Regex",
        "enhanced_rules": "Enhanced Rules",
        "random_forest": "Random Forest",
        "logistic_regression": "Logistic Regression"
    }

    rows = []

    for name, metrics in overall.items():

        rows.append({
            "Model": names.get(name, name),
            "Vendor F1": metrics["vendor_name"]["f1"],
            "Invoice F1": metrics["invoice_number"]["f1"],
            "Date F1": metrics["date"]["f1"],
            "Total F1": metrics["total_amount"]["f1"],
            "Macro F1": metrics["macro_f1"],
            "Exact Match": metrics["exact_match_accuracy"]
        })

    df = pd.DataFrame(rows)

    st.dataframe(
        df.style.format({
            "Vendor F1": "{:.2%}",
            "Invoice F1": "{:.2%}",
            "Date F1": "{:.2%}",
            "Total F1": "{:.2%}",
            "Macro F1": "{:.2%}",
            "Exact Match": "{:.2%}"
        }),
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        df.set_index("Model")[
            ["Vendor F1", "Invoice F1",
             "Date F1", "Total F1"]
        ]
    )

    st.subheader("Distortion Robustness")

    distortion_rows = []

    for condition, methods in (
        benchmark["by_distortion"].items()
    ):

        distortion_rows.append({
            "Condition": condition,
            "Regex": methods["regex"]["macro_f1"],
            "Enhanced Rules": methods[
                "enhanced_rules"
            ]["macro_f1"],
            "Random Forest": methods[
                "random_forest"
            ]["macro_f1"],
            "Logistic Regression": methods[
                "logistic_regression"
            ]["macro_f1"]
        })

    distortion_df = pd.DataFrame(
        distortion_rows
    ).set_index("Condition")

    st.bar_chart(distortion_df)

    st.caption(
        "Results are based on synthetic invoices. "
        "They do not establish equivalent accuracy "
        "on real-world invoices."
    )
    st.divider()
    st.subheader("External Invoice Evaluation")

    external = benchmark["external_completed"]

    external_df = pd.DataFrame([
        {
            "Model": name,
            "Macro F1": metrics["macro_f1"]
        }
        for name, metrics in external.items()
    ])

    st.bar_chart(
        external_df.set_index("Model")
    )

    st.warning(
        "External evaluation reveals a substantial "
        "synthetic-to-real performance gap. "
        "Manual verification is required."
    )

    st.caption(
        "External benchmark: four completed invoice "
        "samples. Two incomplete templates were "
        "evaluated separately."
    )

    st.download_button(
        "Download Benchmark Report",
        data=json.dumps(benchmark, indent=4),
        file_name="final_metrics.json",
        mime="application/json",
        width="stretch"
    )

# ==================================================
# LANDING PAGE
# ==================================================

if uploaded is None:

    st.info(
        "Upload an invoice to begin extraction."
    )

    if benchmark:

        st.divider()

        show_benchmark()

    st.stop()

file_bytes = uploaded.getvalue()

image_id = hashlib.sha256(
    file_bytes
).hexdigest()

file_id = hashlib.sha256(
    file_bytes + extraction_mode.encode()
).hexdigest()

if st.session_state.get("image_id") != image_id:

    st.session_state["image_id"] = image_id
    st.session_state["processed"] = False

if st.button(
    "Analyze Invoice",
    type="primary",
    width="stretch"
):

    st.session_state["processed"] = True

if not st.session_state["processed"]:

    st.image(
        file_bytes,
        caption="Uploaded invoice",
        width=450
    )

    st.stop()

# ==================================================
# PROCESS INVOICE
# ==================================================

try:

    with st.spinner(
        "Enhancing document and extracting fields..."
    ):

        original, result = process_image(
            file_bytes
        )

        fields, scores, extraction_time = (
            extract_invoice(
                result,
                extraction_mode,
                available_models
            )
        )

except Exception as error:

    st.error(f"Processing failed: {error}")

    st.stop()

# ==================================================
# EXTRACTION OVERVIEW
# ==================================================

st.divider()

st.subheader("Extraction Overview")

filled_fields = sum(
    bool(value) for value in fields.values()
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Fields Found",
    f"{filled_fields}/4"
)

c2.metric(
    "OCR Selection Score",
    f"{result['ocr_score']:.3f}"
)

c3.metric(
    "Words Recognized",
    result["word_count"]
)

c4.metric(
    "OCR + Extraction Time",
    f"{result['runtime_seconds'] + extraction_time:.2f}s"
)

st.caption(
    f"Active extraction engine: {extraction_mode}"
)

# ==================================================
# APPLICATION TABS
# ==================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Extracted Fields",
    "Image Analysis",
    "OCR Text",
    "Diagnostics",
    "Model Benchmark"
])

# ==================================================
# TAB 1: EXTRACTED FIELDS
# ==================================================

with tab1:

    st.subheader("Structured Invoice Data")

    labels = {
        "vendor_name": "Vendor Name",
        "invoice_number": "Invoice Number",
        "date": "Invoice Date",
        "total_amount": "Total Amount"
    }

    edited_fields = {}

    for field, label in labels.items():

        edited_fields[field] = st.text_input(
            label,
            value=fields.get(field, ""),
            key=f"{file_id}_{field}"
        )

        if not fields.get(field):

            st.caption(
                "Field not automatically detected."
            )

    st.subheader("JSON Output")

    st.json(edited_fields)

    st.download_button(
        "Download JSON",
        data=json.dumps(
            edited_fields,
            indent=4,
            ensure_ascii=False
        ),
        file_name="extracted_invoice.json",
        mime="application/json",
        width="stretch"
    )

    if scores:

        st.divider()

        st.subheader("ML Prediction Scores")

        for field, score in scores.items():

            st.write(
                f"{labels[field]}: {score:.1%}"
            )

            st.progress(
                min(1.0, max(0.0, score))
            )

        st.caption(
            "These are uncalibrated model "
            "probabilities, not guaranteed "
            "extraction accuracy."
        )

    st.info(
        "Review the extracted values before "
        "downloading. Fields can be edited manually."
    )

# ==================================================
# TAB 2: IMAGE ANALYSIS
# ==================================================

with tab2:

    st.subheader("Document Enhancement")

    left, right = st.columns(2)

    with left:

        st.image(
            cv2.cvtColor(
                original,
                cv2.COLOR_BGR2RGB
            ),
            caption="Original invoice",
            width="stretch"
        )

    with right:

        st.image(
            result["image"],
            caption=(
                "Selected preprocessing: "
                + result["selected_variant"]
            ),
            width="stretch"
        )

    st.subheader("OCR Bounding Boxes")

    overlay = draw_bounding_boxes(
        result["image"],
        result["words"]
    )

    st.image(
        overlay,
        width="stretch"
    )

    st.caption(
        "Green: high OCR confidence | "
        "Orange: medium | Red: low"
    )

# ==================================================
# TAB 3: OCR TEXT
# ==================================================

with tab3:

    st.subheader("Recognized Text")

    st.text_area(
        "Raw OCR output",
        value=result["text"],
        height=350,
        key=f"{image_id}_ocr_text"
    )

    st.download_button(
        "Download OCR Text",
        data=result["text"],
        file_name="invoice_ocr.txt",
        mime="text/plain",
        width="stretch"
    )

    st.subheader("Spatial Text Segments")

    rows = []

    for line in result["lines"]:

        rows.append({
            "Text": line["text"],
            "X": round(line["x"], 3),
            "Y": round(line["y"], 3),
            "Confidence": round(
                line["confidence"], 3
            )
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True
    )

# ==================================================
# TAB 4: DIAGNOSTICS
# ==================================================

with tab4:

    st.subheader("Image Quality Assessment")

    st.json(result["quality"])

    st.subheader("OCR Strategy Comparison")

    experiments = pd.DataFrame(
        result["experiments"]
    )

    st.dataframe(
        experiments,
        width="stretch",
        hide_index=True
    )

    chart_data = experiments.copy()

    chart_data["Strategy"] = (
        chart_data["variant"]
        + " / PSM "
        + chart_data["psm"].astype(str)
    )

    st.bar_chart(
        chart_data.set_index("Strategy")["score"]
    )

    st.success(
        f"Selected: {result['selected_variant']} "
        f"| PSM {result['selected_psm']}"
    )

    st.caption(
        "OCR selection scores are heuristic "
        "and do not represent measured accuracy."
    )

    st.metric(
        "Field Extraction Time",
        f"{extraction_time * 1000:.2f} ms"
    )

# ==================================================
# TAB 5: MODEL BENCHMARK
# ==================================================

with tab5:

    show_benchmark()

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Invoice Intelligence V3.0 Final "
    "| Computer Vision & Machine Learning "
    "| Developed by Trisha Shetty"
)