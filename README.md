# LabTrace

Verifiable data extraction from handwritten laboratory records.

Developed for GENESIS 2.0 — NEBULA, CEV × ACM.

## Problem Statement

Handwritten laboratory records are difficult to digitize, organize, and verify manually.
LabTrace converts laboratory record images into **verifiable** structured JSON using
OCR, layout-aware extraction, independent scientific validation, cross-attempt conflict
detection, field-level confidence scoring, and bounding-box evidence tracking.

## End-to-End Architecture

```text
Raw Image
    -> Optional Image Preprocessing (src/preprocess.py)
    -> OCR Engine: EasyOCR / PaddleOCR / TrOCR (src/ocr.py)
    -> Layout-Aware Information Extraction (src/extract.py)
    -> Independent Verification Layer (src/verification.py)
         ├── Member 1: Scientific & Structural Validation (src/validation.py)
         ├── Member 1: Conflict Detection (src/conflicts.py)
         ├── Member 2: Field-Level Confidence Scoring (src/confidence.py)
         └── Member 2: OCR Evidence & Provenance Linking (src/evidence.py)
    -> Unified Verification JSON + Streamlit Dashboard (dashboard.py)
```

## Team Contributions

| Member | Responsibility | Key Files |
|---|---|---|
| **Member 1** | Independent validation engine & conflict detection | `src/validation.py`, `src/conflicts.py`, `tests/test_validation*.py`, `tests/test_conflicts.py`, `docs/` |
| **Member 2** | Confidence scoring & evidence tracking | `src/confidence.py`, `src/evidence.py`, `tests/test_confidence.py`, `tests/test_evidence.py` |
| **Member 3** | Integration, 30-unique dataset, dashboard & benchmarks | `src/verification.py`, `src/pipeline.py`, `dashboard.py`, `dataset/`, `README.md`, `CHECKS.md`, `reports/final_verification_benchmark.json` |

## Project Structure

```text
LabTrace/
├── dashboard.py                       # Upgraded verification dashboard (Member 3)
├── app.py                             # Original extraction & benchmark dashboard
├── dataset/
│   ├── raw/                           # 31 images (30 unique; sample06 is a duplicate)
│   ├── ground_truth/                  # 31 paired JSON annotations
│   ├── conflicts/                     # Conflict demo pairs with OCR evidence boxes
│   └── MANIFEST.md                    # Dataset provenance & synthetic sample disclosure
├── src/
│   ├── preprocess.py                  # OpenCV preprocessing pipeline
│   ├── ocr.py                         # EasyOCR / TrOCR / PaddleOCR adapters
│   ├── extract.py                     # Layout-aware extraction
│   ├── validation.py                  # Independent physics & schema rules (Member 1)
│   ├── conflicts.py                   # Cross-attempt conflict detector (Member 1)
│   ├── confidence.py                  # Field-level confidence & image quality (Member 2)
│   ├── evidence.py                    # Bounding-box & source-text provenance (Member 2)
│   ├── verification.py                # Unified verification orchestrator (Member 3)
│   ├── pipeline.py                    # CLI & API pipeline (--verify, --compare)
│   └── evaluate.py                    # Structured ground-truth accuracy metric
├── tests/                             # 114 automated tests passing
├── docs/                              # Validation & conflict design docs
├── reports/                           # Development & final verification benchmarks
├── CHECKS.md                          # Verification checklist & demo guide
└── README.md
```

## Confidence Scoring Formula

For every non-missing extracted field:

```text
confidence = 0.40 * S_ocr + 0.25 * S_agree + 0.20 * S_fmt + 0.15 * S_img
```

- `S_ocr`: Matched OCR recognition confidence (`0.35` conservative default if unavailable).
- `S_agree`: Raw vs. preprocessed agreement (`1.0` match, `0.0` conflict, `0.50` single-attempt/inconclusive).
- `S_fmt`: Format & numeric validity (flags suspicious OCR characters such as `€` in units).
- `S_img`: OpenCV image quality score (blur, brightness, contrast, glare, noise).
- Ambiguous evidence (multiple tied OCR boxes) applies a `0.85` multiplier and flags `ambiguous_evidence`.

> **Important:** Confidence scores are reliability indicators, **not** guarantees of correctness.
> Mathematical errors with high OCR confidence are caught by `src/validation.py`.

## Quick Start

### 1. Run Automated Tests (114 passing)

```bash
python -m pytest tests/ -v
```

### 2. Run CLI Pipeline with Full Verification

```bash
python -m src.pipeline dataset/raw/sample22.jpg --engine easyocr --verify --compare
```

### 3. Launch the Verification Dashboard (Judge Demo)

```bash
pip install streamlit pandas
streamlit run dashboard.py
```

Inside `dashboard.py`:
- **Live Verify (Instant Demo)** — Inspect valid records (`sample21`, `sample23`, `sample25`, `sample27`), deliberately erroneous physics records (`sample22`, `sample24`, `sample26`, `sample28`), and conflict pairs (`pendulum_conflict_pair.json`, `ohms_law_conflict_pair.json`) immediately without waiting for slow CPU OCR.
- **Live OCR & Extract** — Upload any image or pick a dataset sample and run live EasyOCR / PaddleOCR / TrOCR with verification and conflict comparison.
- **Dataset & Benchmark** — Explore all 31 files (30 unique images), validation status breakdown, and image-degradation stress tests.

## Dataset Summary (`dataset/MANIFEST.md`)

| Origin | Files | Unique Images | Notes |
|---|---:|---:|---|
| Original development set (`sample01`–`sample20`) | 20 | 19 | `sample06` duplicates an earlier image |
| Synthetic validation & stress set (`sample21`–`sample31`) | 11 | 11 | Covers all 5 physics experiments, deliberate math errors & conflict pairs |
| **Total** | **31** | **30** | Clearly labelled in `dataset/MANIFEST.md` |

## Verification Benchmark Summary (`reports/final_verification_benchmark.json`)

- **Validation statuses across 31 records:** `PASS: 8`, `WARNING: 12`, `FAIL: 8`, `NOT_APPLICABLE: 3`
- **Unified verification statuses:** `VERIFIED: 5`, `WARNING: 18`, `FAIL: 8`
- **Conflict demo pairs:** `2/2 CONFLICTS_FOUND` (`ohms_law_conflict_01`: 7 conflicts; `pendulum_conflict_01`: 11 conflicts)
- **Image quality stress test (`sample21.jpg`):**
  - Clean: `0.9228` (`blur_score: 982.94`, `noise_level: 1.47`)
  - Blurred (`15x15`): `0.5264` (`blur_detected`, `low_contrast`)
  - Rotated (`12°`): `0.9186` (`blur_score: 529.44`)
  - Noisy (`σ=25`): `0.7429` (`high_noise`)

## Known Limitations

- Spherometer curvature rule (`R = l²/(6h) + h/2`) is documented in the dataset (`sample29`–`sample30`) but not yet added to Member 1's `src/validation.py`.
- Synthetic samples (`sample21`–`sample31`) use clean printed fonts to deterministically validate physics rules and conflicts; they are **not** substitutes for real handwritten unseen test evaluations.
- Preprocessing may degrade OCR on certain clean photographs; therefore raw vs. preprocessed comparison remains selectable.
