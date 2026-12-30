"""Unit tests for confidence scoring and image quality degradation (src/confidence.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.confidence import (
    assess_image_quality,
    score_field_confidence,
    score_record_confidence,
)
from src.conflicts import detect_conflicts
from src.evidence import build_evidence_map


def _clean_lab_image(width: int = 800, height: int = 400) -> np.ndarray:
    img = np.full((height, width, 3), 240, dtype=np.uint8)
    for idx, text in enumerate(
        [
            "Simple Pendulum Experiment",
            "L (cm)   10 swings (s)   T (s)",
            "20       9.0             0.90",
            "40       12.7            1.27",
            "60       15.6            1.56",
        ]
    ):
        cv2.putText(
            img,
            text,
            (40, 80 + idx * 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (30, 30, 35),
            2,
            cv2.LINE_AA,
        )
    return img


def test_assess_image_quality_degrades_for_blur_noise_and_rotation() -> None:
    clean = _clean_lab_image()
    q_clean = assess_image_quality(clean)

    # Blur degradation
    blurred = cv2.GaussianBlur(clean, (15, 15), 4.0)
    q_blur = assess_image_quality(blurred)
    assert q_blur["score"] < q_clean["score"]
    assert q_blur["blur_score"] < q_clean["blur_score"]
    assert "blur_detected" in q_blur["warnings"]

    # Heavy Gaussian noise degradation
    rng = np.random.default_rng(12)
    noisy = np.clip(
        clean.astype(np.float32) + rng.normal(0, 28.0, size=clean.shape), 0, 255
    ).astype(np.uint8)
    q_noisy = assess_image_quality(noisy)
    assert q_noisy["noise_level"] > q_clean["noise_level"]
    assert "high_noise" in q_noisy["warnings"]

    # Rotated image remains evaluable and finite (slight blur from resampling)
    mat = cv2.getRotationMatrix2D((400, 200), 12.0, 1.0)
    rotated = cv2.warpAffine(
        clean, mat, (800, 400), borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 240)
    )
    q_rot = assess_image_quality(rotated)
    assert 0.0 <= q_rot["score"] <= 1.0
    assert q_rot["blur_score"] < q_clean["blur_score"]


def test_score_field_confidence_formula_and_flags() -> None:
    high = score_field_confidence(
        "tables[0].rows[0][2]",
        0.90,
        field_kind="table_cell",
        column_header="T (s)",
        ocr_confidence=0.95,
        agreement_score=1.0,
        image_quality_score=0.90,
    )
    assert high["level"] == "HIGH"
    assert high["needs_review"] is False
    expected = 0.40 * 0.95 + 0.25 * 1.0 + 0.20 * 1.0 + 0.15 * 0.90
    assert high["score"] == pytest.approx(round(expected, 4))

    # Suspicious OCR symbol inside value lowers format score and flags review
    bad_fmt = score_field_confidence(
        "tables[0].rows[0][2]",
        "23.4 €C",
        field_kind="table_cell",
        column_header="Temp (C)",
        ocr_confidence=0.90,
        agreement_score=1.0,
        image_quality_score=0.90,
    )
    assert "format_warning" in bad_fmt["flags"]
    assert bad_fmt["needs_review"] is True
    assert bad_fmt["score"] < high["score"]

    # Missing value
    missing = score_field_confidence("result", None)
    assert missing["level"] == "MISSING"
    assert missing["score"] == 0.0
    assert missing["needs_review"] is True

    # Invalid weights rejected
    with pytest.raises(ValueError, match="sum to 1.0"):
        score_field_confidence(
            "date",
            "12 Oct",
            weights={"ocr": 0.5, "agreement": 0.5, "format": 0.5, "image_quality": 0.0},
        )


def test_score_record_confidence_penalizes_conflicts_and_ambiguity() -> None:
    raw = {
        "experiment_name": "The simple pendulum",
        "date": "12 Oct",
        "aim": None,
        "result": None,
        "equipment": [],
        "method": [],
        "calculations": [],
        "precautions": [],
        "errors": [],
        "tables": [
            {
                "title": "Results",
                "columns": ["L (cm)", "T (s)"],
                "rows": [[20, 0.90], [40, 1.27]],
            }
        ],
    }
    processed = {
        **raw,
        "tables": [
            {
                "title": "Results",
                "columns": ["L (cm)", "T (s)"],
                "rows": [[20, 0.90], [40, 1.85]],  # conflict on row 1 col 1
            }
        ],
    }
    ocr = {
        "coordinate_space": "processed",
        "blocks": [
            {"block_id": "b1", "text": "The simple pendulum", "confidence": 0.96, "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"block_id": "b2", "text": "0.90", "confidence": 0.92, "bbox": [[20, 20], [30, 20], [30, 30], [20, 30]]},
            {"block_id": "b3", "text": "1.27", "confidence": 0.89, "bbox": [[20, 40], [30, 40], [30, 50], [20, 50]]},
        ],
    }

    ev = build_evidence_map(raw, ocr)
    conflict_report = detect_conflicts(raw, processed, left_name="raw", right_name="processed")
    q_clean = assess_image_quality(_clean_lab_image())
    report = score_record_confidence(
        raw, evidence_map=ev, conflict_report=conflict_report, image_quality=q_clean
    )

    agreeing = report["fields"]["tables[0].rows[0][1]"]
    conflicting = report["fields"]["tables[0].rows[1][1]"]
    assert agreeing["score"] > conflicting["score"]
    assert "conflict" in conflicting["flags"]
    assert conflicting["needs_review"] is True
    assert report["summary"]["by_level"]["MISSING"] == 2
