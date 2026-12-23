import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import process_image
from src.evaluate import evaluate as evaluate_fields
from src.preprocess import PreprocessConfig, preprocess_with_steps


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "dataset" / "raw"
GT = ROOT / "dataset" / "ground_truth"
REPORT = ROOT / "reports" / "paddleocr_v6_development.json"


st.set_page_config(
    page_title="LabTrace",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 LabTrace")
st.caption(
    "Handwritten laboratory records → "
    "Verifiable structured data"
)

st.sidebar.title("LabTrace")
st.sidebar.caption("GENESIS 2.0 · NEBULA · CEV × ACM")

page = st.sidebar.radio(
    "Navigation",
    ["Extract records", "Benchmark"]
)


def evaluate(record, expected):
    structured = {
        key: value for key, value in record.items()
        if key != "ocr"
    }
    return evaluate_fields(structured, expected)


def show_benchmark():

    st.header("Development benchmark")

    if not REPORT.exists():
        st.warning("Benchmark report not found.")
        return

    report = json.loads(REPORT.read_text())

    summary = report["summary"]
    raw = summary["raw"]
    processed = summary["processed"]

    a, b, c = st.columns(3)

    a.metric(
        "Raw accuracy",
        f"{raw['accuracy']}%"
    )

    b.metric(
        "Preprocessed accuracy",
        f"{processed['accuracy']}%",
        delta=f"{processed['accuracy'] - raw['accuracy']:.2f} pp"
    )

    c.metric(
        "Samples evaluated",
        report["samples_evaluated"]
    )

    comparison = pd.DataFrame({
        "Mode": ["Raw", "Preprocessed"],
        "Accuracy (%)": [
            raw["accuracy"],
            processed["accuracy"]
        ]
    }).set_index("Mode")

    st.bar_chart(comparison)

    st.subheader("Per-sample performance")

    rows = []

    for item in report["results"]:
        rows.append({
            "Sample": item["sample"],
            "Raw (%)": item["raw"]["accuracy"],
            "Preprocessed (%)": item["processed"]["accuracy"],
            "Improvement (pp)": item["improvement"]
        })

    st.dataframe(rows, hide_index=True)

    st.info(
        "These are development-set results. "
        "The 20 labelled files contain 19 unique "
        "images. Accuracy is measured against "
        "structured ground truth, not OCR confidence."
    )

    st.download_button(
        "Download benchmark report",
        data=json.dumps(report, indent=2),
        file_name="benchmark_report.json",
        mime="application/json"
    )


def show_record(record, expected, mode):

    ocr = record.get("ocr") or {}

    st.subheader(f"{mode} extraction")

    a, b, c = st.columns(3)

    a.metric(
        "Tables detected",
        len(record.get("tables", []))
    )

    confidence = ocr.get("avg_confidence")

    b.metric(
        "OCR confidence",
        f"{confidence:.1%}"
        if isinstance(confidence, (int, float))
        else "N/A"
    )

    if expected is not None:

        scores = evaluate(record, expected)

        c.metric(
            "Extraction accuracy",
            f"{scores['accuracy']}%"
        )

        st.caption(
            f"{scores['correct']} correct out of "
            f"{scores['total']} evaluated values"
        )

    else:
        c.metric("Accuracy", "Not evaluated")

    content_tab, table_tab, text_tab, json_tab = st.tabs([
        "Extracted fields",
        "Observation tables",
        "OCR text",
        "Structured JSON"
    ])

    with content_tab:

        fields = {
            "experiment_name": "Experiment",
            "date": "Date",
            "aim": "Aim",
            "equipment": "Equipment",
            "method": "Method",
            "calculations": "Calculations",
            "result": "Result",
            "precautions": "Precautions",
            "errors": "Errors"
        }

        found = False

        for key, label in fields.items():

            value = record.get(key)

            if not value:
                continue

            found = True
            st.markdown(f"**{label}**")

            if isinstance(value, list):
                for item in value:
                    st.write(f"• {item}")
            else:
                st.write(value)

        if not found:
            st.info("No textual fields were extracted.")

    with table_tab:

        tables = record.get("tables", [])

        if not tables:
            st.info("No tables detected.")

        for index, table in enumerate(tables, 1):

            st.markdown(
                f"**{table.get('title') or f'Table {index}'}**"
            )

            columns = table.get("columns", [])
            rows = table.get("rows", [])

            width = max(
                [len(columns)] + [len(row) for row in rows]
            )

            if width == 0:
                st.info("Empty table")
                continue

            headers = []
            used = set()

            for i in range(width):

                label = (
                    str(columns[i])
                    if i < len(columns) and columns[i]
                    else f"Column {i + 1}"
                )

                while label in used:
                    label += " *"

                used.add(label)
                headers.append(label)

            display_rows = []

            for row in rows:

                values = list(row) + [None] * (width - len(row))

                display_rows.append([
                    "" if value is None else str(value)
                    for value in values
                ])

            df = pd.DataFrame(
                display_rows,
                columns=headers
            )

            st.dataframe(df, hide_index=True)

    with text_tab:

        text = ocr.get("full_text", "")

        if text:
            st.code(text, language=None)
        else:
            st.info("OCR text is not available in this record.")

    with json_tab:

        st.json(record, expanded=False)

    st.download_button(
        f"Download {mode.lower()} JSON",
        data=json.dumps(
            record,
            indent=2,
            ensure_ascii=False
        ),
        file_name=f"labtrace_{mode.lower()}.json",
        mime="application/json",
        key=f"download_{mode}"
    )


if page == "Benchmark":

    show_benchmark()
    st.stop()


st.sidebar.subheader("Extraction settings")

mode = st.sidebar.radio(
    "Processing mode",
    ["Raw", "Preprocessed", "Compare both"]
)

st.sidebar.caption("OCR engine: PaddleOCR PP-OCRv5")

st.subheader("Input laboratory record")

source = st.radio(
    "Image source",
    ["Dataset sample", "Upload image"],
    horizontal=True
)

expected = None

if source == "Dataset sample":

    samples = sorted(RAW.glob("*.jpg"))

    if not samples:
        st.warning("Dataset is empty.")
        st.stop()

    selected = st.selectbox(
        "Choose sample",
        samples,
        format_func=lambda p: p.name
    )

    image_bytes = selected.read_bytes()
    filename = selected.name

    label = GT / f"{selected.stem}.json"

    if label.exists():
        expected = json.loads(label.read_text())

else:

    uploaded = st.file_uploader(
        "Upload laboratory record",
        type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

    label_upload = st.file_uploader(
        "Upload ground truth (optional)",
        type=["json"]
    )

    if label_upload is not None:

        try:
            expected = json.loads(label_upload.getvalue())

            if not isinstance(expected, dict):
                raise ValueError("Expected a JSON object")

        except Exception:
            st.error("Invalid ground-truth JSON.")
            st.stop()

    if uploaded is None:
        st.info("Upload an image to begin.")
        st.stop()

    image_bytes = uploaded.getvalue()
    filename = uploaded.name


signature = hashlib.sha256(
    image_bytes
    + mode.encode()
    + json.dumps(expected, sort_keys=True).encode()
).hexdigest()


left, right = st.columns(2)

with left:

    st.markdown("**Original image**")
    st.image(image_bytes)


with right:

    st.markdown("**Processing settings**")
    st.write("Engine: PaddleOCR")
    st.write(f"Mode: {mode}")
    st.write(f"Input: {filename}")
    st.write(
        "Ground truth: Available"
        if expected is not None
        else "Ground truth: Not provided"
    )


if st.button(
    "Run extraction",
    type="primary"
):

    st.session_state.pop("extraction", None)

    try:

        with st.spinner("Recognizing and extracting data..."):

            with tempfile.TemporaryDirectory() as folder:

                suffix = Path(filename).suffix.lower()

                path = Path(folder) / f"input{suffix}"
                path.write_bytes(image_bytes)

                results = {}
                processed_preview = None

                modes = (
                    ["Raw", "Preprocessed"]
                    if mode == "Compare both"
                    else [mode]
                )

                for current in modes:

                    use_preprocessing = (
                        current == "Preprocessed"
                    )

                    results[current] = process_image(
                        str(path),
                        preprocess=use_preprocessing,
                        engine="paddleocr",
                        include_ocr=True
                    )

                    if use_preprocessing:

                        processed_preview, _, _ = (
                            preprocess_with_steps(
                                str(path),
                                config=PreprocessConfig(
                                    adaptive_threshold=False
                                )
                            )
                        )

        st.session_state["extraction"] = {
            "signature": signature,
            "results": results,
            "processed_preview": processed_preview
        }

    except Exception as error:
        st.error(f"Extraction failed: {error}")


saved = st.session_state.get("extraction")

if saved and saved["signature"] == signature:

    st.success("Extraction completed.")

    if saved["processed_preview"] is not None:

        with st.expander("View preprocessed image"):

            preview = saved["processed_preview"]

            st.image(
                preview,
                channels=(
                    "BGR" if preview.ndim == 3 else "RGB"
                )
            )

    results = saved["results"]

    if len(results) > 1 and expected is not None:

        st.subheader("Accuracy comparison")

        raw_scores = evaluate(results["Raw"], expected)
        processed_scores = evaluate(
            results["Preprocessed"], expected
        )

        a, b = st.columns(2)

        a.metric(
            "Raw",
            f"{raw_scores['accuracy']}%"
        )

        b.metric(
            "Preprocessed",
            f"{processed_scores['accuracy']}%",
            delta=(
                f"{processed_scores['accuracy'] - raw_scores['accuracy']:.2f} pp"
            )
        )

    for current, record in results.items():

        st.divider()
        show_record(record, expected, current)

