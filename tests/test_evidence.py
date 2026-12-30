"""Unit tests for OCR evidence tracking and provenance linking (src/evidence.py)."""

from __future__ import annotations

from src.conflicts import detect_conflicts
from src.evidence import (
    attach_evidence_to_conflicts,
    attach_evidence_to_validation,
    build_evidence_map,
    get_field_evidence,
)
from src.validation import validate_record


def _sample_record() -> dict:
    return {
        "experiment_name": "The simple pendulum",
        "date": "12 Oct",
        "aim": "Find the period.",
        "equipment": ["String", "Stopwatch"],
        "method": [],
        "tables": [
            {
                "title": "Results",
                "columns": ["L (cm)", "10 swings (s)", "T (s)"],
                "rows": [
                    [20, 9.0, 0.90],
                    [40, 12.7, 1.27],
                ],
            }
        ],
        "calculations": [],
        "result": None,
        "precautions": [],
        "errors": [],
    }


def _sample_ocr() -> dict:
    return {
        "source_path": "dataset/raw/sample01.jpg",
        "engine_name": "easyocr",
        "image_size": [600, 900],
        "coordinate_space": "processed",
        "avg_confidence": 0.88,
        "blocks": [
            {
                "block_id": "b001",
                "text": "The simple pendulum",
                "confidence": 0.95,
                "bbox": [[20, 10], [320, 10], [320, 40], [20, 40]],
                "row_index": 0,
                "reading_order": 0,
                "needs_review": False,
            },
            {
                "block_id": "b002",
                "text": "12 Oct",
                "confidence": 0.72,
                "bbox": [[400, 10], [500, 10], [500, 40], [400, 40]],
                "row_index": 0,
                "reading_order": 1,
                "needs_review": False,
            },
            {
                "block_id": "b003",
                "text": "20",
                "confidence": 0.91,
                "bbox": [[40, 120], [80, 120], [80, 145], [40, 145]],
                "row_index": 2,
                "reading_order": 2,
                "needs_review": False,
            },
            {
                "block_id": "b004",
                "text": "9.0",
                "confidence": 0.86,
                "bbox": [[150, 120], [200, 120], [200, 145], [150, 145]],
                "row_index": 2,
                "reading_order": 3,
                "needs_review": False,
            },
            {
                "block_id": "b005",
                "text": "0.90",
                "confidence": 0.89,
                "bbox": [[260, 120], [320, 120], [320, 145], [260, 145]],
                "row_index": 2,
                "reading_order": 4,
                "needs_review": False,
            },
        ],
    }


def test_build_evidence_map_links_exact_and_numeric_blocks() -> None:
    record = _sample_record()
    ev_map = build_evidence_map(record, _sample_ocr())

    assert ev_map["coordinate_space"] == "processed"
    assert ev_map["ocr_available"] is True
    assert ev_map["summary"]["matched"] >= 5
    assert ev_map["summary"]["missing"] == 1  # result is None

    exp = get_field_evidence(ev_map, "experiment_name")
    assert exp is not None
    assert exp["match_type"] == "exact"
    assert exp["source_text"] == "The simple pendulum"
    assert exp["bbox"] == [[20, 10], [320, 10], [320, 40], [20, 40]]
    assert exp["ocr_confidence"] == 0.95

    cell = get_field_evidence(ev_map, "tables[0].rows[0][2]")
    assert cell is not None
    assert cell["match_type"] == "numeric_exact"
    assert cell["source_text"] == "0.90"
    assert cell["block_ids"] == ["b005"]

    missing = get_field_evidence(ev_map, "result")
    assert missing is not None
    assert missing["match_type"] == "missing"


def test_build_evidence_map_detects_ambiguous_duplicate_blocks() -> None:
    record = _sample_record()
    ocr = _sample_ocr()
    ocr["blocks"].append(
        {
            "block_id": "b006",
            "text": "0.90",
            "confidence": 0.88,
            "bbox": [[260, 200], [320, 200], [320, 225], [260, 225]],
            "row_index": 3,
            "reading_order": 5,
            "needs_review": False,
        }
    )

    ev_map = build_evidence_map(record, ocr)
    cell = get_field_evidence(ev_map, "tables[0].rows[0][2]")
    assert cell is not None
    assert cell["ambiguous"] is True
    assert set(cell["block_ids"]) == {"b005", "b006"}


def test_build_evidence_map_without_ocr_marks_unavailable() -> None:
    ev_map = build_evidence_map(_sample_record(), None)
    assert ev_map["ocr_available"] is False
    exp = get_field_evidence(ev_map, "experiment_name")
    assert exp is not None
    assert exp["match_type"] == "unavailable"


def test_attach_evidence_to_validation_and_conflicts() -> None:
    left = _sample_record()
    right = _sample_record()
    right["tables"][0]["rows"][0][2] = 1.90  # deliberately wrong

    ev_left = build_evidence_map(left, _sample_ocr())
    val_report = validate_record(right)
    enriched_val = attach_evidence_to_validation(val_report, ev_left)
    assert any("evidence" in check for check in enriched_val["checks"])

    conflict_report = detect_conflicts(left, right, left_name="raw", right_name="processed")
    enriched_conflict = attach_evidence_to_conflicts(conflict_report, ev_left, ev_left)
    assert enriched_conflict["status"] == "CONFLICTS_FOUND"
    first_obs = enriched_conflict["conflicts"][0]["observations"][0]
    assert first_obs["evidence"] is not None
    assert first_obs["evidence"]["bbox"] is not None
