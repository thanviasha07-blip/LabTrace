"""Unified verification orchestrator integrating Member 1 and Member 2 modules.

Combines:
- Member 1: ``src.validation.validate_record`` (deterministic scientific checks)
- Member 1: ``src.conflicts.detect_conflicts`` (raw vs. processed disagreements)
- Member 2: ``src.evidence`` (OCR bounding-box & source-text provenance linking)
- Member 2: ``src.confidence`` (weighted field-level confidence & image quality)

Does not modify input records or read ground-truth labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.confidence import assess_image_quality, score_record_confidence
from src.conflicts import detect_conflicts
from src.evidence import (
    attach_evidence_to_conflicts,
    attach_evidence_to_validation,
    build_evidence_map,
)
from src.validation import validate_record


def _strip_ocr_key(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of record without the optional embedded 'ocr' block."""
    return {k: v for k, v in record.items() if k != "ocr"}


def verify_record(
    record: Dict[str, Any],
    *,
    ocr_result: Any = None,
    alternate_record: Optional[Dict[str, Any]] = None,
    alternate_ocr_result: Any = None,
    image: Optional[np.ndarray | str | Path] = None,
    primary_name: str = "raw",
    alternate_name: str = "processed",
    row_key_headers: Sequence[str] = (),
    weights: Optional[Dict[str, float]] = None,
    low_threshold: float = 0.55,
    high_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Run complete independent verification on an extracted LabTrace record.

    Args:
        record: Primary structured extraction record dict.
        ocr_result: Optional OCRResult or dict for ``record`` (for evidence/confidence).
        alternate_record: Optional second extraction attempt (e.g. preprocessed vs raw)
            used for cross-attempt conflict detection.
        alternate_ocr_result: Optional OCRResult or dict for ``alternate_record``.
        image: Optional raw image array or path for image-quality assessment.
        primary_name: Label for primary extraction attempt.
        alternate_name: Label for alternate extraction attempt.
        row_key_headers: Optional caller-confirmed table key headers for conflicts.
        weights: Optional custom confidence formula weights.
        low_threshold: Threshold below which fields are marked ``LOW``.
        high_threshold: Threshold at or above which fields are marked ``HIGH``.

    Returns:
        JSON-compatible unified verification report dictionary.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dictionary.")

    clean_primary = _strip_ocr_key(record)
    clean_alt = _strip_ocr_key(alternate_record) if isinstance(alternate_record, dict) else None

    # 1. Image quality assessment (Member 2)
    image_quality: Optional[Dict[str, Any]] = None
    if image is not None:
        image_quality = assess_image_quality(image)

    # 2. OCR evidence map (Member 2)
    primary_evidence = build_evidence_map(clean_primary, ocr_result)
    alt_evidence = (
        build_evidence_map(clean_alt, alternate_ocr_result)
        if clean_alt is not None
        else None
    )

    # 3. Scientific & structural validation (Member 1) + attached evidence
    raw_validation = validate_record(clean_primary)
    validation = attach_evidence_to_validation(raw_validation, primary_evidence)

    # 4. Conflict detection across attempts (Member 1) + attached evidence
    conflict_report: Optional[Dict[str, Any]] = None
    if clean_alt is not None:
        raw_conflicts = detect_conflicts(
            clean_primary,
            clean_alt,
            left_name=primary_name,
            right_name=alternate_name,
            row_key_headers=row_key_headers,
        )
        conflict_report = attach_evidence_to_conflicts(
            raw_conflicts, primary_evidence, alt_evidence
        )

    # 5. Field-level confidence scoring (Member 2)
    confidence = score_record_confidence(
        clean_primary,
        evidence_map=primary_evidence,
        conflict_report=conflict_report,
        image_quality=image_quality,
        weights=weights,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )

    # 6. Derive unified verification status & human-readable review reasons
    review_reasons: List[str] = []
    val_status = validation.get("status", "NOT_APPLICABLE")
    failed_rules = validation.get("failed_rules", [])
    conflict_count = (
        conflict_report["summary"]["conflict_count"]
        if conflict_report is not None
        else 0
    )
    conflict_status = (
        conflict_report["status"] if conflict_report is not None else "NOT_COMPARED"
    )
    low_conf_count = confidence["summary"]["by_level"]["LOW"]
    flagged_count = confidence["summary"]["flagged_count"]

    if failed_rules:
        review_reasons.append(
            f"Validation failed rule(s): {', '.join(failed_rules)}"
        )
    elif val_status == "WARNING":
        review_reasons.append("Validation returned WARNING (check coverage or tentative mappings).")

    if conflict_count > 0:
        review_reasons.append(
            f"{conflict_count} conflict(s) detected between {primary_name} and {alternate_name} attempts."
        )
    elif conflict_status == "INCONCLUSIVE":
        review_reasons.append("Cross-attempt alignment was inconclusive for at least one table.")

    if low_conf_count > 0:
        review_reasons.append(f"{low_conf_count} extracted field(s) scored LOW confidence.")

    if image_quality and image_quality.get("warnings"):
        review_reasons.append(
            f"Image quality warnings: {', '.join(image_quality['warnings'])}"
        )

    if failed_rules or conflict_count > 0:
        overall_status = "FAIL"
    elif (
        val_status == "WARNING"
        or conflict_status == "INCONCLUSIVE"
        or low_conf_count > 0
        or (image_quality is not None and bool(image_quality.get("warnings")))
    ):
        overall_status = "WARNING"
    elif val_status == "PASS":
        overall_status = "VERIFIED"
    else:
        overall_status = "WARNING"

    return {
        "status": overall_status,
        "review_required": overall_status != "VERIFIED",
        "review_reasons": review_reasons,
        "summary": {
            "verification_status": overall_status,
            "validation_status": val_status,
            "structural_status": validation.get("structural_status"),
            "scientific_status": validation.get("scientific_status"),
            "failed_rule_count": len(failed_rules),
            "failed_rules": failed_rules,
            "conflict_status": conflict_status,
            "conflict_count": conflict_count,
            "average_confidence": confidence["average_confidence"],
            "low_confidence_count": low_conf_count,
            "flagged_field_count": flagged_count,
            "image_quality_score": (
                image_quality["score"] if image_quality is not None else None
            ),
            "matched_evidence_fields": primary_evidence["summary"]["matched"],
        },
        "validation": validation,
        "conflicts": conflict_report,
        "confidence": confidence,
        "evidence": primary_evidence,
        "alternate_evidence": alt_evidence,
        "image_quality": image_quality,
    }
