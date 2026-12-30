"""Field-level confidence scoring and image quality assessment for LabTrace.

Confidence Scoring Formula
--------------------------
For every non-missing extracted field, LabTrace computes a weighted reliability
score in ``[0.0, 1.0]``:

    confidence = (
        w_ocr   * S_ocr
        + w_agree * S_agree
        + w_fmt   * S_fmt
        + w_img   * S_img
    )

Default weights (configurable, must be non-negative and sum to 1.0):
- ``w_ocr   = 0.40`` — OCR recognition confidence (from matched OCR block;
  defaults conservatively to ``0.35`` if unavailable and flags
  ``"ocr_confidence_missing"``).
- ``w_agree = 0.25`` — Raw vs. preprocessed extraction agreement (``1.0`` when
  confirmed identical across attempts, ``0.0`` when flagged as a conflict,
  ``0.50`` when single-attempt or alignment is inconclusive).
- ``w_fmt   = 0.20`` — Data format validity (checks expected types, clean
  numeric format when column/field expects numbers, and penalizes suspicious
  OCR artifacts such as currency symbols inside lab units or stray punctuation).
- ``w_img   = 0.15`` — Source image quality (derived deterministically via
  OpenCV from blur/Laplacian variance, brightness, contrast, and glare).

Important: confidence scores are **indicators of reliability**, not guarantees
of factual correctness. A high-confidence wrong reading is still caught by the
independent scientific validation engine (``src/validation.py``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_WEIGHTS: Dict[str, float] = {
    "ocr": 0.40,
    "agreement": 0.25,
    "format": 0.20,
    "image_quality": 0.15,
}

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SUSPICIOUS_CHAR_RE = re.compile(r"[€£¥§¶~`|\\^<>?]")
_UNIT_IN_HEADER_RE = re.compile(
    r"\(\s*(?:cm|mm|m|km|s|ms|min|g|kg|A|mA|V|mV|Ω|ohm|nm|°C|C|K|s²|s\^2|cm²|cm\^2|mL|L|M)\s*\)",
    re.IGNORECASE,
)


def _validate_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Validate confidence formula weights (non-negative and summing to 1.0)."""
    if weights is None:
        return dict(DEFAULT_WEIGHTS)
    expected_keys = set(DEFAULT_WEIGHTS.keys())
    if set(weights.keys()) != expected_keys:
        raise ValueError(
            f"weights must contain exactly keys {sorted(expected_keys)}, "
            f"got {sorted(weights.keys())}."
        )
    cleaned: Dict[str, float] = {}
    for key, val in weights.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"Weight '{key}' must be a finite number, got {val!r}.")
        if val < 0.0:
            raise ValueError(f"Weight '{key}' must be non-negative, got {val}.")
        cleaned[key] = float(val)
    total = sum(cleaned.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1.0, got {total:.6f}.")
    return cleaned


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _load_gray(image_or_path: np.ndarray | str | Path) -> np.ndarray:
    """Load an image array or file path as a 2D uint8 grayscale array."""
    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError(f"Failed to decode image for quality assessment: {path}")
    elif isinstance(image_or_path, np.ndarray):
        img = image_or_path
    else:
        raise TypeError(
            "image must be a numpy.ndarray or file path, "
            f"got {type(image_or_path).__name__}."
        )

    if img.size == 0 or img.ndim not in (2, 3):
        raise ValueError(f"Invalid image shape for quality assessment: {img.shape}")

    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 1:
        return img[:, :, 0].copy()
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported channel count for quality assessment: {img.shape}")


def assess_image_quality(
    image_or_path: np.ndarray | str | Path,
) -> Dict[str, Any]:
    """Compute a deterministic image-quality score in ``[0.0, 1.0]``.

    Evaluates four photograph degradation signals relevant to OCR reliability:
    - **Blur** (variance of Laplacian): blurred/out-of-focus photos score lower.
    - **Brightness** (mean pixel intensity): very dark or overexposed photos score lower.
    - **Contrast** (pixel standard deviation): washed-out/low-contrast images score lower.
    - **Glare** (fraction of near-saturated pixels ``>= 250``): flash glare lowers score.
    - **Noise estimate** (median absolute Laplacian residual): heavy sensor noise
      reduces effective readability.

    Returns:
        Dictionary with ``score``, individual metrics, and descriptive ``warnings``.
    """
    gray = _load_gray(image_or_path)
    gray_f = gray.astype(np.float64)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())
    brightness = float(np.mean(gray_f))
    contrast = float(np.std(gray_f))
    glare_fraction = float(np.mean(gray >= 250))

    # High-frequency noise proxy using difference between image and gentle median blur.
    median_ref = cv2.medianBlur(gray, 3).astype(np.float64)
    noise_level = float(np.mean(np.abs(gray_f - median_ref)))

    # Normalize each factor to [0, 1].
    # Blur: sharp printed/handwritten docs typically have Laplacian variance > 150.
    s_blur = _clamp(blur_score / 250.0)
    # Brightness: ideal paper background mean around 120–235.
    if 120.0 <= brightness <= 235.0:
        s_bright = 1.0
    elif brightness < 120.0:
        s_bright = _clamp(brightness / 120.0)
    else:
        s_bright = _clamp((255.0 - brightness) / 20.0)
    # Contrast: readable ink-on-paper typically has std >= 30.
    s_contrast = _clamp(contrast / 45.0)
    # Glare: tolerate tiny white margins on scans, penalize blown-out highlights.
    s_glare = 1.0 if glare_fraction <= 0.15 else _clamp(1.0 - (glare_fraction - 0.15) / 0.85)
    # Noise: clean images have MAD < 2.0; heavy grain exceeds 6–10+.
    s_noise = 1.0 if noise_level <= 1.5 else _clamp(1.0 - (noise_level - 1.5) / 10.0)

    score = round(
        0.35 * s_blur + 0.15 * s_bright + 0.20 * s_contrast + 0.10 * s_glare + 0.20 * s_noise,
        4,
    )

    warnings: List[str] = []
    if blur_score < 80.0:
        warnings.append("blur_detected")
    if brightness < 90.0:
        warnings.append("low_brightness")
    if brightness > 242.0:
        warnings.append("overexposed")
    if contrast < 25.0:
        warnings.append("low_contrast")
    if glare_fraction > 0.45:
        warnings.append("high_glare")
    if noise_level > 4.0:
        warnings.append("high_noise")

    return {
        "score": score,
        "blur_score": round(blur_score, 2),
        "brightness_mean": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "glare_fraction": round(glare_fraction, 4),
        "noise_level": round(noise_level, 2),
        "components": {
            "blur": round(s_blur, 4),
            "brightness": round(s_bright, 4),
            "contrast": round(s_contrast, 4),
            "glare": round(s_glare, 4),
            "noise": round(s_noise, 4),
        },
        "warnings": warnings,
    }


def _score_format_validity(
    value: Any,
    *,
    field_kind: str,
    column_header: Optional[str] = None,
) -> Tuple[float, List[str]]:
    """Evaluate syntactic/format plausibility of an extracted field value."""
    flags: List[str] = []

    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0, ["missing"]

    if isinstance(value, bool):
        return 0.2, ["format_warning"]

    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return 0.0, ["format_warning"]
        return 1.0, flags

    text = str(value).strip()
    if _SUSPICIOUS_CHAR_RE.search(text):
        flags.append("format_warning")
        return 0.45, flags

    # Table cells under explicit unit headers should generally be numeric.
    if field_kind == "table_cell" and column_header and _UNIT_IN_HEADER_RE.search(column_header):
        stripped = re.sub(
            r"\s*(?:cm|mm|m|km|s|ms|min|g|kg|A|mA|V|mV|Ω|ohm|nm|°C|C|K|s²|s\^2|cm²|cm\^2|mL|L|M)\s*$",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        if _NUMBER_RE.fullmatch(stripped):
            return 0.95 if stripped != text else 1.0, flags
        flags.append("format_warning")
        return 0.35, flags

    if _NUMBER_RE.fullmatch(text):
        return 1.0, flags

    # Reject placeholder-like garbage strings.
    if re.fullmatch(r"[\W_]+", text):
        flags.append("format_warning")
        return 0.2, flags

    return 0.9, flags


def _conflict_paths_from_report(
    conflict_report: Optional[Dict[str, Any]],
) -> Tuple[set[str], set[str], bool]:
    """Return ``(conflicted_paths, inconclusive_paths, has_comparison)``."""
    if not isinstance(conflict_report, dict):
        return set(), set(), False

    conflicted: set[str] = set()
    for item in conflict_report.get("conflicts") or []:
        if not isinstance(item, dict):
            continue
        for obs in item.get("observations") or []:
            if isinstance(obs, dict) and obs.get("field_path"):
                conflicted.add(obs["field_path"])

    inconclusive: set[str] = set()
    for issue in conflict_report.get("alignment_issues") or []:
        if not isinstance(issue, dict):
            continue
        for key in ("left_table", "right_table"):
            if issue.get(key):
                inconclusive.add(issue[key])

    return conflicted, inconclusive, True


def score_field_confidence(
    field_path: str,
    value: Any,
    *,
    field_kind: str = "scalar",
    column_header: Optional[str] = None,
    ocr_confidence: Optional[float] = None,
    agreement_score: Optional[float] = None,
    image_quality_score: Optional[float] = None,
    ambiguous_evidence: bool = False,
    has_conflict: bool = False,
    weights: Optional[Dict[str, float]] = None,
    low_threshold: float = 0.55,
    high_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Compute a transparent field-level confidence record using the documented formula."""
    w = _validate_weights(weights)
    flags: List[str] = []

    if value is None or (isinstance(value, str) and not value.strip()):
        return {
            "field_path": field_path,
            "field_kind": field_kind,
            "value": value,
            "score": 0.0,
            "level": "MISSING",
            "needs_review": True,
            "flags": ["missing"],
            "components": {
                "ocr": 0.0,
                "agreement": 0.0,
                "format": 0.0,
                "image_quality": 0.0,
            },
            "weights": w,
        }

    # 1. OCR recognition confidence component
    if isinstance(ocr_confidence, (int, float)) and not isinstance(ocr_confidence, bool):
        s_ocr = _clamp(float(ocr_confidence))
    else:
        s_ocr = 0.35
        flags.append("ocr_confidence_missing")

    # 2. Raw vs. preprocessed agreement component
    if has_conflict:
        s_agree = 0.0
        flags.append("conflict")
    elif isinstance(agreement_score, (int, float)) and not isinstance(agreement_score, bool):
        s_agree = _clamp(float(agreement_score))
    else:
        s_agree = 0.50

    # 3. Format validity component
    s_fmt, fmt_flags = _score_format_validity(
        value, field_kind=field_kind, column_header=column_header
    )
    flags.extend(fmt_flags)

    # 4. Image quality component
    if isinstance(image_quality_score, (int, float)) and not isinstance(image_quality_score, bool):
        s_img = _clamp(float(image_quality_score))
        if s_img < 0.45:
            flags.append("poor_image_quality")
    else:
        s_img = 0.70

    if ambiguous_evidence:
        flags.append("ambiguous_evidence")

    raw_score = (
        w["ocr"] * s_ocr
        + w["agreement"] * s_agree
        + w["format"] * s_fmt
        + w["image_quality"] * s_img
    )
    # Apply a small deterministic ambiguity penalty when multiple OCR boxes compete.
    if ambiguous_evidence:
        raw_score *= 0.85

    score = round(_clamp(raw_score), 4)

    if score >= high_threshold:
        level = "HIGH"
    elif score >= low_threshold:
        level = "MEDIUM"
    else:
        level = "LOW"
        flags.append("low_confidence")

    needs_review = level != "HIGH" or bool(
        set(flags) & {"conflict", "ambiguous_evidence", "format_warning", "poor_image_quality", "low_confidence"}
    )

    return {
        "field_path": field_path,
        "field_kind": field_kind,
        "value": value,
        "score": score,
        "level": level,
        "needs_review": needs_review,
        "flags": sorted(set(flags)),
        "components": {
            "ocr": round(s_ocr, 4),
            "agreement": round(s_agree, 4),
            "format": round(s_fmt, 4),
            "image_quality": round(s_img, 4),
        },
        "weights": w,
    }


def score_record_confidence(
    record: Dict[str, Any],
    *,
    evidence_map: Optional[Dict[str, Any]] = None,
    conflict_report: Optional[Dict[str, Any]] = None,
    image_quality: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
    low_threshold: float = 0.55,
    high_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Score every field in a LabTrace record and return a summary report."""
    if not isinstance(record, dict):
        raise ValueError("record must be a dictionary.")
    w = _validate_weights(weights)

    if not (0.0 <= low_threshold < high_threshold <= 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 <= low_threshold < high_threshold <= 1.0."
        )

    conflicted_paths, inconclusive_tables, has_comparison = _conflict_paths_from_report(
        conflict_report
    )
    img_score = (
        image_quality.get("score") if isinstance(image_quality, dict) else None
    )
    ev_fields = (
        evidence_map.get("fields", {}) if isinstance(evidence_map, dict) else {}
    )

    # Collect column headers for unit-aware numeric format checks.
    col_headers: Dict[Tuple[int, int], str] = {}
    tables = record.get("tables")
    if isinstance(tables, list):
        for ti, table in enumerate(tables):
            if not isinstance(table, dict):
                continue
            cols = table.get("columns")
            if isinstance(cols, list):
                for ci, col in enumerate(cols):
                    if isinstance(col, str):
                        col_headers[(ti, ci)] = col

    field_entries: List[Tuple[str, Any, str, Optional[str]]] = []
    for key in ("experiment_name", "date", "aim", "result"):
        field_entries.append((key, record.get(key), "scalar", None))
    for key in ("equipment", "method", "calculations", "precautions", "errors"):
        items = record.get(key)
        if isinstance(items, list):
            for idx, item in enumerate(items):
                field_entries.append((f"{key}[{idx}]", item, "list_item", None))
    if isinstance(tables, list):
        for ti, table in enumerate(tables):
            if not isinstance(table, dict):
                continue
            base = f"tables[{ti}]"
            if table.get("title") is not None:
                field_entries.append((f"{base}.title", table.get("title"), "table_title", None))
            cols = table.get("columns")
            if isinstance(cols, list):
                for ci, col in enumerate(cols):
                    field_entries.append((f"{base}.columns[{ci}]", col, "header", None))
            rows = table.get("rows")
            if isinstance(rows, list):
                for ri, row in enumerate(rows):
                    if not isinstance(row, list):
                        continue
                    for ci, cell in enumerate(row):
                        field_entries.append(
                            (f"{base}.rows[{ri}][{ci}]", cell, "table_cell", col_headers.get((ti, ci)))
                        )

    scored: Dict[str, Dict[str, Any]] = {}
    non_missing_scores: List[float] = []
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "MISSING": 0}
    flagged_fields: List[str] = []

    for path, value, kind, header in field_entries:
        ev = ev_fields.get(path) or {}
        has_conflict = path in conflicted_paths

        if has_comparison:
            table_prefix = path.split(".rows")[0].split(".columns")[0].split(".title")[0]
            if has_conflict:
                agree_score: Optional[float] = 0.0
            elif table_prefix in inconclusive_tables:
                agree_score = 0.50
            else:
                agree_score = 1.0
        else:
            agree_score = 0.50

        entry = score_field_confidence(
            path,
            value,
            field_kind=kind,
            column_header=header,
            ocr_confidence=ev.get("ocr_confidence"),
            agreement_score=agree_score,
            image_quality_score=img_score,
            ambiguous_evidence=bool(ev.get("ambiguous", False)),
            has_conflict=has_conflict,
            weights=w,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
        scored[path] = entry
        counts[entry["level"]] += 1
        if entry["level"] != "MISSING":
            non_missing_scores.append(entry["score"])
        if entry["needs_review"]:
            flagged_fields.append(path)

    avg_score = (
        round(sum(non_missing_scores) / len(non_missing_scores), 4)
        if non_missing_scores
        else 0.0
    )

    return {
        "formula": (
            "confidence = w_ocr*S_ocr + w_agree*S_agree + w_fmt*S_fmt + w_img*S_img "
            "(with 0.85 multiplier when OCR evidence is ambiguous)"
        ),
        "weights": w,
        "thresholds": {"low": low_threshold, "high": high_threshold},
        "note": (
            "Confidence scores are reliability indicators, not guarantees of correctness."
        ),
        "average_confidence": avg_score,
        "summary": {
            "total_fields": len(scored),
            "scored_fields": len(non_missing_scores),
            "flagged_count": len(flagged_fields),
            "by_level": counts,
        },
        "flagged_fields": flagged_fields,
        "fields": scored,
    }
