"""Field-level OCR evidence tracking and provenance linking for LabTrace.

Associates extracted scientific fields and table cells with the original OCR
blocks, bounding boxes, recognition confidence values, and raw source text.
Does not modify the input record, validation report, or conflict report.
"""

from __future__ import annotations

import copy
import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple


_NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SCALAR_FIELDS = ("experiment_name", "date", "aim", "result")
_LIST_FIELDS = ("equipment", "method", "calculations", "precautions", "errors")


def _normalize_text(value: Any) -> str:
    """Normalize text for deterministic evidence matching while keeping signs."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    text = unicodedata.normalize("NFKC", value)
    return " ".join(text.strip().split())


def _canonical_number(value: Any) -> Optional[Decimal]:
    """Parse a finite numeric value without attempting OCR digit repair."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        try:
            dec = Decimal(str(value))
            return dec if dec.is_finite() else None
        except InvalidOperation:
            return None
    if isinstance(value, str):
        cleaned = _normalize_text(value)
        if _NUMBER_PATTERN.fullmatch(cleaned):
            try:
                dec = Decimal(cleaned)
                return dec if dec.is_finite() else None
            except InvalidOperation:
                return None
    return None


def _tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for overlap-based partial matching."""
    return set(re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)?", text.lower()))


def _extract_ocr_blocks(ocr_result: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Normalize an OCRResult instance or dict into block dicts and metadata."""
    if ocr_result is None:
        return [], {}

    if hasattr(ocr_result, "to_dict") and callable(ocr_result.to_dict):
        data = ocr_result.to_dict()
    elif isinstance(ocr_result, dict):
        data = ocr_result
    else:
        raise TypeError(
            "ocr_result must be an OCRResult, dict, or None, "
            f"got {type(ocr_result).__name__}."
        )

    raw_blocks = data.get("blocks") or []
    blocks: List[Dict[str, Any]] = []
    for idx, block in enumerate(raw_blocks):
        if not isinstance(block, dict):
            continue
        text = _normalize_text(block.get("text"))
        if not text:
            continue
        blocks.append(
            {
                "block_id": block.get("block_id") or f"b{idx + 1:03d}",
                "text": text,
                "confidence": block.get("confidence"),
                "bbox": block.get("bbox"),
                "row_index": block.get("row_index"),
                "reading_order": block.get("reading_order", idx),
                "needs_review": bool(block.get("needs_review", False)),
                "engine_name": block.get("engine_name") or data.get("engine_name"),
            }
        )

    meta = {
        "engine_name": data.get("engine_name"),
        "coordinate_space": data.get("coordinate_space", "processed"),
        "image_size": data.get("image_size"),
        "source_path": data.get("source_path", ""),
        "avg_confidence": data.get("avg_confidence"),
    }
    return blocks, meta


def _match_value_to_blocks(
    value: Any,
    blocks: List[Dict[str, Any]],
    *,
    coordinate_space: str,
    image_size: Any,
    engine_name: Optional[str],
) -> Dict[str, Any]:
    """Find OCR block(s) supporting a single extracted field or cell value."""
    if value is None or (isinstance(value, str) and not _normalize_text(value)):
        return {
            "value": value,
            "match_type": "missing",
            "matched": False,
            "ambiguous": False,
            "ocr_confidence": None,
            "source_text": None,
            "bbox": None,
            "block_ids": [],
            "coordinate_space": coordinate_space,
            "image_size": image_size,
            "engine_name": engine_name,
            "candidates": [],
        }

    if not blocks:
        return {
            "value": value,
            "match_type": "unavailable",
            "matched": False,
            "ambiguous": False,
            "ocr_confidence": None,
            "source_text": None,
            "bbox": None,
            "block_ids": [],
            "coordinate_space": coordinate_space,
            "image_size": image_size,
            "engine_name": engine_name,
            "candidates": [],
        }

    target_norm = _normalize_text(value)
    target_lower = target_norm.lower()
    target_num = _canonical_number(value)
    target_tokens = _tokens(target_norm)

    exact_hits: List[Tuple[float, Dict[str, Any], str]] = []
    numeric_hits: List[Tuple[float, Dict[str, Any], str]] = []
    partial_hits: List[Tuple[float, Dict[str, Any], str]] = []

    for block in blocks:
        btext = block["text"]
        blower = btext.lower()

        if target_lower == blower:
            exact_hits.append((1.0, block, "exact"))
            continue

        if target_num is not None:
            nums_in_block = [_canonical_number(m) for m in _NUMBER_PATTERN.findall(btext)]
            if target_num in nums_in_block:
                # Exact numeric cell block scores higher than number inside a longer sentence.
                score = 0.98 if _canonical_number(btext) == target_num else 0.90
                numeric_hits.append((score, block, "numeric_exact"))
                continue

        if len(target_lower) >= 2 and target_lower in blower:
            partial_hits.append((0.88, block, "substring"))
            continue

        if target_tokens:
            btokens = _tokens(btext)
            overlap = len(target_tokens & btokens)
            if overlap > 0:
                ratio = overlap / len(target_tokens)
                if ratio >= 0.5:
                    partial_hits.append((round(ratio * 0.8, 4), block, "partial"))

    ranked = exact_hits or numeric_hits or partial_hits
    if not ranked:
        return {
            "value": value,
            "match_type": "unmatched",
            "matched": False,
            "ambiguous": False,
            "ocr_confidence": None,
            "source_text": None,
            "bbox": None,
            "block_ids": [],
            "coordinate_space": coordinate_space,
            "image_size": image_size,
            "engine_name": engine_name,
            "candidates": [],
        }

    ranked.sort(
        key=lambda item: (
            -item[0],
            -(item[1]["confidence"] if isinstance(item[1]["confidence"], (int, float)) else -1.0),
        )
    )
    best_score, best_block, match_type = ranked[0]

    # Mark ambiguous when multiple distinct OCR blocks share the same top match quality.
    top_tier = [item for item in ranked if abs(item[0] - best_score) < 1e-6]
    ambiguous = len(top_tier) > 1

    candidates = [
        {
            "block_id": blk["block_id"],
            "source_text": blk["text"],
            "bbox": blk["bbox"],
            "ocr_confidence": blk["confidence"],
            "match_type": mtype,
            "match_score": score,
        }
        for score, blk, mtype in ranked[:5]
    ]

    return {
        "value": value,
        "match_type": match_type,
        "matched": True,
        "ambiguous": ambiguous,
        "ocr_confidence": best_block["confidence"],
        "source_text": best_block["text"],
        "bbox": best_block["bbox"],
        "block_ids": [item[1]["block_id"] for item in top_tier],
        "coordinate_space": coordinate_space,
        "image_size": image_size,
        "engine_name": best_block["engine_name"],
        "candidates": candidates,
    }


def _iter_record_fields(record: Dict[str, Any]) -> List[Tuple[str, Any, str]]:
    """Yield ``(field_path, value, field_kind)`` tuples across a LabTrace record."""
    entries: List[Tuple[str, Any, str]] = []

    for key in _SCALAR_FIELDS:
        entries.append((key, record.get(key), "scalar"))

    for key in _LIST_FIELDS:
        items = record.get(key)
        if isinstance(items, list):
            for idx, item in enumerate(items):
                entries.append((f"{key}[{idx}]", item, "list_item"))

    tables = record.get("tables")
    if isinstance(tables, list):
        for ti, table in enumerate(tables):
            if not isinstance(table, dict):
                continue
            base = f"tables[{ti}]"
            if table.get("title") is not None:
                entries.append((f"{base}.title", table.get("title"), "table_title"))
            columns = table.get("columns")
            if isinstance(columns, list):
                for ci, col in enumerate(columns):
                    entries.append((f"{base}.columns[{ci}]", col, "header"))
            rows = table.get("rows")
            if isinstance(rows, list):
                for ri, row in enumerate(rows):
                    if not isinstance(row, list):
                        continue
                    for ci, cell in enumerate(row):
                        entries.append((f"{base}.rows[{ri}][{ci}]", cell, "table_cell"))

    return entries


def build_evidence_map(
    record: Dict[str, Any],
    ocr_result: Any = None,
) -> Dict[str, Any]:
    """Build a JSON-compatible field-to-OCR evidence map for a LabTrace record.

    Args:
        record: Extracted structured record dictionary.
        ocr_result: Optional :class:`src.ocr.OCRResult` or serialized OCR dict
            containing ``blocks`` with ``bbox``, ``confidence``, and ``text``.

    Returns:
        Dictionary containing ``coordinate_space``, ``image_size``, ``engine_name``,
        ``ocr_available``, ``summary``, and ``fields`` keyed by field path.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dictionary.")

    blocks, meta = _extract_ocr_blocks(ocr_result)
    coordinate_space = meta.get("coordinate_space", "processed")
    image_size = meta.get("image_size")
    engine_name = meta.get("engine_name")

    fields: Dict[str, Dict[str, Any]] = {}
    summary = {
        "total_fields": 0,
        "matched": 0,
        "ambiguous": 0,
        "unmatched": 0,
        "missing": 0,
        "unavailable": 0,
    }

    for path, value, kind in _iter_record_fields(record):
        entry = _match_value_to_blocks(
            value,
            blocks,
            coordinate_space=coordinate_space,
            image_size=image_size,
            engine_name=engine_name,
        )
        entry["field_path"] = path
        entry["field_kind"] = kind
        fields[path] = entry

        summary["total_fields"] += 1
        if entry["match_type"] == "missing":
            summary["missing"] += 1
        elif entry["match_type"] == "unavailable":
            summary["unavailable"] += 1
        elif entry["matched"]:
            summary["matched"] += 1
            if entry["ambiguous"]:
                summary["ambiguous"] += 1
        else:
            summary["unmatched"] += 1

    return {
        "source_path": meta.get("source_path", ""),
        "engine_name": engine_name,
        "coordinate_space": coordinate_space,
        "image_size": image_size,
        "ocr_available": bool(blocks),
        "ocr_block_count": len(blocks),
        "summary": summary,
        "fields": fields,
    }


def get_field_evidence(
    evidence_map: Optional[Dict[str, Any]],
    field_path: str,
) -> Optional[Dict[str, Any]]:
    """Retrieve evidence metadata for a specific ``field_path``, if present."""
    if not isinstance(evidence_map, dict):
        return None
    fields = evidence_map.get("fields")
    if not isinstance(fields, dict):
        return None
    entry = fields.get(field_path)
    return copy.deepcopy(entry) if isinstance(entry, dict) else None


def attach_evidence_to_validation(
    validation_report: Dict[str, Any],
    evidence_map: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a copy of a validation report enriched with source evidence per check."""
    enriched = copy.deepcopy(validation_report)
    checks = enriched.get("checks")
    if not isinstance(checks, list):
        return enriched

    for check in checks:
        paths = check.get("field_paths") or []
        evidence_list = []
        for path in paths:
            ev = get_field_evidence(evidence_map, path)
            if ev is not None:
                evidence_list.append(
                    {
                        "field_path": path,
                        "source_text": ev.get("source_text"),
                        "bbox": ev.get("bbox"),
                        "ocr_confidence": ev.get("ocr_confidence"),
                        "match_type": ev.get("match_type"),
                        "ambiguous": ev.get("ambiguous"),
                        "coordinate_space": ev.get("coordinate_space"),
                    }
                )
        check["evidence"] = evidence_list

    return enriched


def attach_evidence_to_conflicts(
    conflict_report: Dict[str, Any],
    left_evidence: Optional[Dict[str, Any]] = None,
    right_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a copy of a conflict report enriched with OCR evidence for both sides."""
    enriched = copy.deepcopy(conflict_report)
    conflicts = enriched.get("conflicts")
    if not isinstance(conflicts, list):
        return enriched

    for item in conflicts:
        observations = item.get("observations")
        if not isinstance(observations, list):
            continue
        for idx, obs in enumerate(observations):
            if not isinstance(obs, dict):
                continue
            ev_map = left_evidence if idx == 0 else right_evidence
            path = obs.get("field_path", "")
            ev = get_field_evidence(ev_map, path)
            if ev is not None:
                obs["evidence"] = {
                    "source_text": ev.get("source_text"),
                    "bbox": ev.get("bbox"),
                    "ocr_confidence": ev.get("ocr_confidence"),
                    "match_type": ev.get("match_type"),
                    "ambiguous": ev.get("ambiguous"),
                    "coordinate_space": ev.get("coordinate_space"),
                }
            else:
                obs["evidence"] = None

    return enriched
