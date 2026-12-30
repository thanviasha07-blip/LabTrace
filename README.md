# LabTrace

Verifiable data extraction from handwritten laboratory records.

Developed for GENESIS 2.0 — NEBULA, CEV × ACM.

## Problem Statement

Handwritten laboratory records are difficult to digitize,
organize and verify manually.

LabTrace converts laboratory record images into structured
JSON using OCR, image preprocessing and layout-aware
information extraction.

## Architecture

Raw Image
    -> Optional Image Preprocessing
    -> OCR Engine
    -> Layout-Aware Information Extraction
    -> Structured JSON
    -> Accuracy Evaluation

## Features

- Handwritten and printed laboratory record recognition
- Multiple OCR backends: EasyOCR, TrOCR and PaddleOCR
- OpenCV-based image preprocessing
- Spatial table detection and reconstruction
- Multi-line and hierarchical table header handling
- Heading-independent table extraction
- Structured JSON output
- OCR confidence information
- Automated accuracy benchmarking
- Input validation

## Technology Stack

- Python 3.10
- PaddleOCR PP-OCRv5
- EasyOCR
- OpenCV
- NumPy
- PyTorch (experimental digit recognition and TrOCR)
- Pytest

## Project Structure

    LabTrace/
    ├── dataset/
    │   ├── raw/
    │   └── ground_truth/
    ├── src/
    │   ├── preprocess.py
    │   ├── ocr.py
    │   ├── extract.py
    │   ├── evaluate.py
    │   ├── pipeline.py
    │   ├── benchmark.py
    │   └── schema.py
    ├── tests/
    ├── reports/
    ├── requirements.txt
    ├── requirements-paddle.txt
    └── requirements-experimental.txt

## Installation

Create a separate Python 3.10 virtual environment for PaddleOCR.

```bash
python3.10 -m venv .venv-paddle
source .venv-paddle/bin/activate
python -m pip install -r requirements-paddle.txt
```

The first OCR run may download pretrained models.
Subsequent runs reuse the locally cached models.

EasyOCR and TrOCR have separate dependency files and
should be installed in separate virtual environments.

## Usage

Run extraction without preprocessing:

```bash
python -m src.pipeline dataset/raw/sample01.jpg \
    --engine paddleocr --raw
```

Run extraction with preprocessing:

```bash
python -m src.pipeline dataset/raw/sample01.jpg \
    --engine paddleocr
```

Evaluate against labelled ground truth:

```bash
python -m src.pipeline dataset/raw/sample01.jpg \
    --engine paddleocr --raw \
    --ground-truth dataset/ground_truth/sample01.json
```

Run the automated benchmark:

```bash
python -m src.benchmark --engine paddleocr
```

Run automated tests:

```bash
python -m pytest tests/ -q
```

## Development Benchmark

The following results were obtained on the initial
20-file development dataset using PaddleOCR and
the v6 extraction engine.

| Mode | Correct | Total | Accuracy |
|------|---------|-------|----------|
| Raw | 425 | 1100 | 38.64% |
| Preprocessed | 359 | 1119 | 32.08% |

The evaluation uses structured field comparisons.
These results measure end-to-end extraction accuracy,
not OCR confidence or character recognition accuracy.

Raw input currently performs better overall, so
preprocessing remains optional.

## Dataset

The development dataset includes handwritten and printed
laboratory records, observation tables, calculations,
experimental procedures and pages containing diagrams.

Each image is paired with an expected structured JSON record.

The initial benchmark dataset contains one duplicate image.
Results are preliminary development-set measurements,
not independent unseen-test accuracy.

## Limitations

- Difficult handwriting and low-resolution images
- Dense and irregular table layouts
- Mathematical notation and scientific symbols
- Incomplete recognition of certain textual fields
- Preprocessing may degrade recognition on some images
- Extracted scientific measurements require verification

## Future Improvements

- Adaptive preprocessing
- Improved handwriting recognition
- More robust table reconstruction
- Scientific formula recognition
- Confidence-based human verification
- Independent evaluation on unseen samples

