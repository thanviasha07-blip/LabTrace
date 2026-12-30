"""Integration tests for unified LabTrace verification (src/verification.py)."""

from __future__ import annotations

import numpy as np

from src.verification import verify_record


def _pendulum_record(t1: float = 1.27) -> dict:
    return {
        "experiment_name": "Simple Pendulum",
        "date": "26 Dec 2026",
        "aim": "Verify period relation.",
        "equipment": ["Bob", "String", "Stopwatch"],
        "method": ["Time 20 oscillations."],
        "tables": [
            {
                "title": "Simple Pendulum Observations",
                "columns": ["L (cm)", "Time for 20 oscillations (s)", "Period T (s)", "T^2 (s^2)"],
                "rows": [
                    [40, 25.4, t1, round(t1 * t1, 2)],
                    [60, 31.0, 1.55, 2.40],
                ],
            }
        ],
        "calculations": ["T = t/20"],
        "result": "Linear relation confirmed.",
        "precautions": [],
        "errors": [],
    }


def _ocr_fixture() -> dict:
    return {
        "coordinate_space": "original",
        "image_size": [600, 900],
        "engine_name": "mock",
        "blocks": [
            {"block_id": "b1", "text": "Simple Pendulum", "confidence": 0.96, "bbox": [[10, 10], [200, 10], [200, 40], [10, 40]]},
            {"block_id": "b2", "text": "1.27", "confidence": 0.94, "bbox": [[300, 100], [360, 100], [360, 130], [300, 130]]},
            {"block_id": "b3", "text": "1.55", "confidence": 0.91, "bbox": [[300, 150], [360, 150], [360, 180], [300, 180]]},
        ],
    }


def test_verify_record_passes_valid_pendulum_without_conflicts() -> None:
    rec = _pendulum_record(1.27)
    img = np.full((300, 500, 3), 235, dtype=np.uint8)
    img[60:240:30, 40:460] = 30  # sharp edges for good quality

    report = verify_record(rec, ocr_result=_ocr_fixture(), image=img)
    assert report["summary"]["validation_status"] == "PASS"
    assert report["summary"]["failed_rule_count"] == 0
    assert report["summary"]["conflict_count"] == 0
    assert report["evidence"]["ocr_available"] is True
    assert report["confidence"]["average_confidence"] > 0.5


def test_verify_record_catches_failed_rule_and_conflict_together() -> None:
    bad = _pendulum_record(1.72)  # violates PEN001 (expected 1.27)
    good = _pendulum_record(1.27)

    report = verify_record(
        bad,
        ocr_result=_ocr_fixture(),
        alternate_record=good,
        alternate_ocr_result=_ocr_fixture(),
        primary_name="raw",
        alternate_name="processed",
    )
    assert report["status"] == "FAIL"
    assert report["review_required"] is True
    assert "PEN001" in report["summary"]["failed_rules"]
    assert report["summary"]["conflict_count"] >= 1
    assert report["conflicts"]["status"] == "CONFLICTS_FOUND"
    assert any(
        obs.get("evidence") is not None
        for c in report["conflicts"]["conflicts"]
        for obs in c["observations"]
    )
