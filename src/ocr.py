"""OCR module for LabTrace.

Extracts text regions, bounding boxes, reading order, and uncertainty indicators
from preprocessed photographs of handwritten laboratory records.

Design highlights:
- **EasyOCR** is the default engine (CPU-friendly, built-in text detection and
  per-region confidence scores).
- **TrOCR** is an optional handwriting-specialist backend paired with an OpenCV
  horizontal-projection line segmenter.
- Both OCR backends use **lazy imports** so this module, its dataclasses, line
  segmentation, and unit tests run without installing either framework.
- By default, :func:`run_ocr_on_image_path` calls ``src.preprocess`` with
  ``PreprocessConfig(adaptive_threshold=False)`` to preserve grayscale detail
  and faint handwritten strokes for neural OCR models.
- All bounding-box coordinates are expressed in ``coordinate_space="processed"``
  by default, matching the ``image_size=(height, width)`` of the processed image
  passed into the OCR engine (not the raw pre-resize/pre-deskew photo).
- Confidence scores are **indicators of OCR uncertainty**, not guarantees of
  correctness. Any block whose confidence is ``None`` or strictly below
  ``OCRConfig.min_confidence`` is flagged with ``needs_review=True`` for human
  verification in downstream extraction.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.preprocess import PreprocessConfig, preprocess_with_steps

SUPPORTED_ENGINES = frozenset({"easyocr", "trocr", "paddleocr"})
SUPPORTED_COORDINATE_SPACES = frozenset({"processed", "original"})
SUPPORTED_COLOR_MODES = frozenset({"rgb", "bgr", "gray"})


@dataclass
class OCRConfig:
    """Configuration controlling OCR engine selection, thresholds, and layout.

    Confidence scores should be treated as uncertainty indicators rather than
    guarantees of accuracy. Blocks with ``confidence is None`` or
    ``confidence < min_confidence`` are marked ``needs_review=True``.
    """

    engine: str = "easyocr"
    languages: Tuple[str, ...] = ("en",)
    gpu: bool = False
    min_confidence: float = 0.6
    paragraph: bool = False
    row_tolerance_ratio: float = 0.5
    trocr_model: str = "microsoft/trocr-base-handwritten"
    max_new_tokens: int = 64
    line_min_height: int = 10
    line_padding: int = 4
    engine_options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise ValueError("engine must be a non-empty string.")
        if not self.languages or any(
            not isinstance(lang, str) or not lang.strip() for lang in self.languages
        ):
            raise ValueError("languages must be a non-empty tuple of language codes.")
        if (
            isinstance(self.min_confidence, bool)
            or not isinstance(self.min_confidence, (int, float))
            or not math.isfinite(float(self.min_confidence))
            or not (0.0 <= float(self.min_confidence) <= 1.0)
        ):
            raise ValueError(
                f"min_confidence must be a finite number in [0.0, 1.0], "
                f"got {self.min_confidence!r}."
            )
        if (
            isinstance(self.row_tolerance_ratio, bool)
            or not isinstance(self.row_tolerance_ratio, (int, float))
            or not math.isfinite(float(self.row_tolerance_ratio))
            or float(self.row_tolerance_ratio) <= 0.0
        ):
            raise ValueError(
                f"row_tolerance_ratio must be positive, got {self.row_tolerance_ratio!r}."
            )
        if not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be a positive integer, got {self.max_new_tokens!r}."
            )
        if not isinstance(self.line_min_height, int) or self.line_min_height < 1:
            raise ValueError(
                f"line_min_height must be a positive integer, got {self.line_min_height!r}."
            )
        if not isinstance(self.line_padding, int) or self.line_padding < 0:
            raise ValueError(
                f"line_padding must be a non-negative integer, got {self.line_padding!r}."
            )


@dataclass
class RawDetection:
    """Unified raw OCR output returned by every :class:`BaseOCREngine` backend.

    Attributes:
        text: Recognized text snippet for the detected region or line.
        confidence: Optional uncertainty score in ``[0.0, 1.0]`` (higher means
            more confident, never a guarantee of correctness). ``None`` indicates
            the backend could not provide a score for this detection.
        bbox: Bounding box in the coordinates of the image passed to the engine,
            either as a 4-point polygon ``[[x1, y1], ..., [x4, y4]]`` or a
            4-element rectangle ``[x1, y1, x2, y2]``.
    """

    text: str
    confidence: Optional[float]
    bbox: Any


@dataclass
class OCRBlock:
    """Structured OCR region ready for Person 2's extraction and provenance links.

    Bounding-box coordinates refer to the image dimensions recorded in the
    enclosing :class:`OCRResult` (``coordinate_space="processed"`` by default).
    """

    block_id: str
    text: str
    confidence: Optional[float]
    bbox: List[List[float]]
    reading_order: int
    row_index: int
    needs_review: bool
    engine_name: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this block to a JSON-compatible dictionary."""
        return {
            "block_id": self.block_id,
            "text": self.text,
            "confidence": self.confidence,
            "bbox": [list(point) for point in self.bbox],
            "reading_order": self.reading_order,
            "row_index": self.row_index,
            "needs_review": self.needs_review,
            "engine_name": self.engine_name,
        }


@dataclass
class OCRResult:
    """Complete OCR output for a single laboratory record image.

    Attributes:
        source_path: Original image path string (empty if invoked from an array).
        engine_name: Identifier of the OCR backend that produced the result.
        image_size: ``(height, width)`` of the image passed to OCR. When
            ``coordinate_space == "processed"`` (the default), all block
            bounding boxes are relative to these processed image dimensions.
        coordinate_space: ``"processed"`` (default) or ``"original"``.
        full_text: Reading-order text grouped by row and joined with newlines.
        blocks: Ordered list of :class:`OCRBlock` records with stable IDs.
        avg_confidence: Mean confidence across blocks with non-``None`` scores,
            or ``None`` if no confidence values are available. Treat as an
            uncertainty indicator, not a correctness guarantee.
        low_confidence_count: Number of blocks with ``needs_review=True``.
        metadata: Processing metadata (skew angle, preprocessing steps, thresholds).
    """

    source_path: str
    engine_name: str
    image_size: Tuple[int, int]
    coordinate_space: str
    full_text: str
    blocks: List[OCRBlock]
    avg_confidence: Optional[float]
    low_confidence_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return {
            "source_path": self.source_path,
            "engine_name": self.engine_name,
            "image_size": [self.image_size[0], self.image_size[1]],
            "coordinate_space": self.coordinate_space,
            "full_text": self.full_text,
            "avg_confidence": self.avg_confidence,
            "low_confidence_count": self.low_confidence_count,
            "metadata": dict(self.metadata),
            "blocks": [block.to_dict() for block in self.blocks],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize this result to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save_json(
        self,
        output_path: str | Path,
        source_path: Optional[str | Path] = None,
        indent: int = 2,
    ) -> Path:
        """Write OCR output as JSON, creating parent dirs and guarding source files.

        Args:
            output_path: Destination ``.json`` path.
            source_path: Optional original image path; raises ``ValueError`` if
                ``output_path`` resolves to the same file.
            indent: JSON indentation level.

        Returns:
            Resolved ``Path`` of the saved JSON file.
        """
        dest = Path(output_path).resolve()
        guard_path = source_path if source_path is not None else (self.source_path or None)
        if guard_path is not None and dest == Path(guard_path).resolve():
            raise ValueError(f"Refusing to overwrite original source file: {dest}")

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.to_json(indent=indent), encoding="utf-8")
        return dest


def _validate_ocr_image(image: object, name: str = "image") -> np.ndarray:
    """Validate that an object is a non-empty 2D/3D NumPy image array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(
            f"{name} is empty or has unsupported dimensions (shape={image.shape})."
        )
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"{name} has unsupported channel count (shape={image.shape})."
        )
    return image


def _normalize_confidence(value: Optional[float]) -> Optional[float]:
    """Validate and convert an OCR confidence score to a float in ``[0.0, 1.0]``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Confidence cannot be a boolean, got {value!r}.")

    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid confidence value: {value!r}") from exc

    if not math.isfinite(score):
        raise ValueError(f"Confidence must be finite, got {value!r}.")
    if score < -1e-6 or score > 1.0 + 1e-6:
        raise ValueError(f"Confidence must be in [0.0, 1.0], got {score}.")

    return round(min(1.0, max(0.0, score)), 4)


def prepare_image_for_engine(
    image: np.ndarray,
    color_mode: str = "rgb",
) -> np.ndarray:
    """Convert an image into the uint8 format expected by an OCR engine.

    Always returns a new array so the caller's input image is never mutated.

    Args:
        image: Input grayscale, single-channel, BGR, or BGRA NumPy array.
        color_mode: Target channel format: ``"rgb"``, ``"bgr"``, or ``"gray"``.

    Returns:
        A new uint8 NumPy array in the requested color layout.
    """
    _validate_ocr_image(image)

    mode = color_mode.lower()
    if mode not in SUPPORTED_COLOR_MODES:
        supported = ", ".join(sorted(SUPPORTED_COLOR_MODES))
        raise ValueError(f"Unsupported color_mode '{color_mode}'. Supported: {supported}")

    working = image.copy()
    if working.dtype != np.uint8:
        if np.issubdtype(working.dtype, np.floating) and float(np.max(working)) <= 1.0:
            working = np.clip(working * 255.0, 0, 255).astype(np.uint8)
        else:
            working = np.clip(working, 0, 255).astype(np.uint8)

    if working.ndim == 2:
        if mode == "gray":
            return working
        return cv2.cvtColor(working, cv2.COLOR_GRAY2RGB if mode == "rgb" else cv2.COLOR_GRAY2BGR)

    channels = working.shape[2]
    if channels == 1:
        gray = working[:, :, 0]
        if mode == "gray":
            return gray.copy()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB if mode == "rgb" else cv2.COLOR_GRAY2BGR)

    if channels == 3:
        if mode == "bgr":
            return working
        if mode == "rgb":
            return cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

    # 4-channel BGRA
    if mode == "bgr":
        return cv2.cvtColor(working, cv2.COLOR_BGRA2BGR)
    if mode == "rgb":
        return cv2.cvtColor(working, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(working, cv2.COLOR_BGRA2GRAY)


def normalize_bbox(raw_bbox: Any) -> List[List[float]]:
    """Normalize a polygon or rectangle bbox into a 4-point float quad.

    Accepts:
    - A 4-point polygon: ``[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]``
    - A flat rectangle: ``[x1, y1, x2, y2]`` (converted to TL, TR, BR, BL)

    Returns:
        Four ``[x, y]`` float coordinate pairs rounded to 2 decimals.

    Raises:
        ValueError: If ``raw_bbox`` cannot be parsed into valid finite coordinates.
    """
    if raw_bbox is None:
        raise ValueError("Bounding box cannot be None.")

    arr = np.asarray(raw_bbox, dtype=np.float64)

    if arr.shape == (4,):
        x1, y1, x2, y2 = (float(v) for v in arr)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"Bounding box contains non-finite values: {raw_bbox!r}")
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)
        return [
            [round(min_x, 2), round(min_y, 2)],
            [round(max_x, 2), round(min_y, 2)],
            [round(max_x, 2), round(max_y, 2)],
            [round(min_x, 2), round(max_y, 2)],
        ]

    if arr.shape == (4, 2):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Bounding box contains non-finite values: {raw_bbox!r}")
        return [[round(float(x), 2), round(float(y), 2)] for x, y in arr]

    raise ValueError(
        f"Unsupported bounding box shape {arr.shape}; expected (4,) or (4, 2)."
    )


def _bbox_bounds(bbox: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Return ``(min_x, min_y, max_x, max_y)`` for a normalized 4-point bbox."""
    xs = [pt[0] for pt in bbox]
    ys = [pt[1] for pt in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def segment_lines(
    image: np.ndarray,
    min_line_height: int = 10,
    padding: int = 4,
) -> List[Tuple[int, int, int, int]]:
    """Detect horizontal text-line boxes using pure OpenCV projection profiles.

    Primarily used by :class:`TrOCREngine` (which recognizes one line at a time)
    so it can operate without an extra deep-learning detector dependency.

    Args:
        image: Input grayscale or color image (coordinates refer to this image).
        min_line_height: Minimum pixel height for a candidate text line band.
        padding: Extra pixel margin added around each line box (clamped to bounds).

    Returns:
        List of ``(x1, y1, x2, y2)`` integer line boxes sorted top-to-bottom.
    """
    _validate_ocr_image(image)
    if min_line_height < 1:
        raise ValueError(f"min_line_height must be >= 1, got {min_line_height}.")
    if padding < 0:
        raise ValueError(f"padding must be >= 0, got {padding}.")

    gray = prepare_image_for_engine(image, color_mode="gray")
    height, width = gray.shape[:2]
    min_dim = min(height, width)
    if min_dim < 5:
        return []

    block_size = min(31, max(3, (min_dim // 10) | 1))
    binary_inv = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        10,
    )

    # Ignore blank or nearly solid images.
    fg_ratio = float(np.count_nonzero(binary_inv)) / float(binary_inv.size)
    if fg_ratio < 0.001 or fg_ratio > 0.95:
        return []

    # Horizontal projection: mark rows with enough ink pixels to belong to a text line.
    row_ink = np.count_nonzero(binary_inv, axis=1)
    row_threshold = max(2, int(width * 0.005))
    active = row_ink >= row_threshold

    bands: List[Tuple[int, int]] = []
    in_band = False
    start_y = 0
    for y, is_active in enumerate(active):
        if is_active and not in_band:
            start_y = y
            in_band = True
        elif not is_active and in_band:
            if (y - start_y) >= min_line_height:
                bands.append((start_y, y))
            in_band = False
    if in_band and (height - start_y) >= min_line_height:
        bands.append((start_y, height))

    boxes: List[Tuple[int, int, int, int]] = []
    for y1, y2 in bands:
        band_slice = binary_inv[y1:y2, :]
        col_ink = np.nonzero(np.count_nonzero(band_slice, axis=0))[0]
        if col_ink.size == 0:
            continue
        x1 = max(0, int(col_ink[0]) - padding)
        x2 = min(width, int(col_ink[-1]) + 1 + padding)
        py1 = max(0, y1 - padding)
        py2 = min(height, y2 + padding)
        if x2 > x1 and py2 > py1:
            boxes.append((x1, py1, x2, py2))

    return boxes


def sort_blocks_reading_order(
    blocks: Sequence[OCRBlock],
    row_tolerance_ratio: float = 0.5,
) -> List[OCRBlock]:
    """Sort OCR blocks into top-to-bottom rows and left-to-right reading order.

    Assigns sequential ``row_index``, ``reading_order``, and stable ``block_id``
    values (``"b001"``, ``"b002"``, ...) to fresh :class:`OCRBlock` copies
    without mutating the input sequence or its elements.
    """
    if row_tolerance_ratio <= 0:
        raise ValueError(f"row_tolerance_ratio must be positive, got {row_tolerance_ratio}.")
    if not blocks:
        return []

    items = []
    heights = []
    for block in blocks:
        min_x, min_y, max_x, max_y = _bbox_bounds(block.bbox)
        cy = 0.5 * (min_y + max_y)
        height = max(1.0, max_y - min_y)
        heights.append(height)
        items.append((cy, min_x, block))

    median_height = float(np.median(heights))
    row_tolerance = max(1.0, median_height * row_tolerance_ratio)

    # First sort vertically by center y, then group nearby items into rows.
    items.sort(key=lambda entry: (entry[0], entry[1]))
    rows: List[List[Tuple[float, float, OCRBlock]]] = []
    row_centers: List[float] = []

    for cy, min_x, block in items:
        if rows and abs(cy - row_centers[-1]) <= row_tolerance:
            rows[-1].append((cy, min_x, block))
            row_centers[-1] = sum(e[0] for e in rows[-1]) / len(rows[-1])
        else:
            rows.append([(cy, min_x, block)])
            row_centers.append(cy)

    ordered: List[OCRBlock] = []
    reading_order = 0
    for row_idx, row in enumerate(rows):
        row.sort(key=lambda entry: entry[1])
        for _, _, block in row:
            ordered.append(
                OCRBlock(
                    block_id=f"b{reading_order + 1:03d}",
                    text=block.text,
                    confidence=block.confidence,
                    bbox=[list(pt) for pt in block.bbox],
                    reading_order=reading_order,
                    row_index=row_idx,
                    needs_review=block.needs_review,
                    engine_name=block.engine_name,
                )
            )
            reading_order += 1

    return ordered


def build_full_text(blocks: Sequence[OCRBlock]) -> str:
    """Join ordered OCR blocks into line-separated text grouped by ``row_index``."""
    if not blocks:
        return ""

    rows: Dict[int, List[str]] = {}
    for block in blocks:
        rows.setdefault(block.row_index, []).append(block.text)

    return "\n".join(" ".join(rows[idx]) for idx in sorted(rows.keys()))


def compute_avg_confidence(blocks: Sequence[OCRBlock]) -> Optional[float]:
    """Compute mean confidence across blocks that provide a non-``None`` score."""
    scores = [block.confidence for block in blocks if block.confidence is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


class BaseOCREngine(ABC):
    """Abstract interface implemented by all LabTrace OCR backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for the OCR engine (e.g. ``"easyocr"``, ``"trocr"``)."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> List[RawDetection]:
        """Run OCR on ``image`` and return a list of :class:`RawDetection` items."""


class EasyOCREngine(BaseOCREngine):
    """Default OCR backend using EasyOCR (lazy-imported on first use).

    EasyOCR handles both text detection and recognition and works practically
    on CPU for printed headers and neat handwritten laboratory notes.
    """

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self._config = config if config is not None else OCRConfig(engine="easyocr")
        self._reader: Any = None

    @property
    def name(self) -> str:
        return "easyocr"

    def _load_reader(self) -> Any:
        if self._reader is not None:
            return self._reader
        try:
            import easyocr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "EasyOCR backend requires the optional 'easyocr' package. "
                "Install it (e.g. `pip install easyocr`) or inject another engine."
            ) from exc

        self._reader = easyocr.Reader(
            list(self._config.languages),
            gpu=self._config.gpu,
            **self._config.engine_options,
        )
        return self._reader

    def recognize(self, image: np.ndarray) -> List[RawDetection]:
        """Detect and recognize text regions with EasyOCR."""
        prepared = prepare_image_for_engine(image, color_mode="rgb")
        reader = self._load_reader()
        raw_items = reader.readtext(
            prepared,
            detail=1,
            paragraph=self._config.paragraph,
        )

        detections: List[RawDetection] = []
        for item in raw_items:
            if len(item) == 3:
                bbox, text, confidence = item
            elif len(item) == 2:
                bbox, text = item
                confidence = None
            else:
                raise ValueError(f"Unexpected EasyOCR detection format: {item!r}")

            detections.append(
                RawDetection(
                    text=str(text),
                    confidence=None if confidence is None else float(confidence),
                    bbox=bbox,
                )
            )
        return detections



class PaddleOCREngine(BaseOCREngine):
    """Local PaddleOCR backend using PP-OCRv5."""

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self._config = config or OCRConfig(engine="paddleocr")
        self._reader = None

    @property
    def name(self) -> str:
        return "paddleocr"

    def _load_reader(self):
        if self._reader is not None:
            return self._reader

        from paddleocr import PaddleOCR

        options = {
            "text_detection_model_name": "PP-OCRv5_server_det",
            "text_recognition_model_name": "PP-OCRv5_server_rec",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": "cpu",
        }

        options.update(self._config.engine_options)
        self._reader = PaddleOCR(**options)

        return self._reader

    def recognize(self, image: np.ndarray) -> List[RawDetection]:
        prepared = prepare_image_for_engine(
            image, color_mode="bgr"
        )

        reader = self._load_reader()
        detections = []

        for result in reader.predict(prepared):
            data = result.json["res"]

            texts = data["rec_texts"]
            scores = data["rec_scores"]
            polygons = data["rec_polys"]

            if not (len(texts) == len(scores) == len(polygons)):
                raise ValueError("Inconsistent PaddleOCR output lengths")

            for text, score, polygon in zip(
                texts, scores, polygons
            ):
                detections.append(
                    RawDetection(
                        text=str(text),
                        confidence=float(score),
                        bbox=polygon,
                    )
                )

        return detections


class TrOCREngine(BaseOCREngine):
    """Optional handwriting-specialist backend using TrOCR (lazy-imported).

    TrOCR recognizes a single text line per pass, so this backend first splits
    the page into candidate line crops via :func:`segment_lines` and computes
    a mean generated-token probability as an uncertainty indicator.
    """

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self._config = config if config is not None else OCRConfig(engine="trocr")
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._pil_image: Any = None

    @property
    def name(self) -> str:
        return "trocr"

    def _load_model(self) -> Tuple[Any, Any, Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model, self._torch, self._pil_image

        try:
            import torch  # type: ignore[import-not-found]
            from PIL import Image
            from transformers import (  # type: ignore[import-not-found]
                TrOCRProcessor,
                VisionEncoderDecoderModel,
            )
        except ImportError as exc:
            raise ImportError(
                "TrOCR backend requires optional 'torch', 'transformers', and "
                "'pillow' packages. Install them or use the default 'easyocr' backend."
            ) from exc

        model_name = self._config.trocr_model
        processor = TrOCRProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(
            model_name, **self._config.engine_options
        )
        device = "cuda" if (self._config.gpu and torch.cuda.is_available()) else "cpu"
        model.to(device)
        model.eval()

        self._processor = processor
        self._model = model
        self._torch = torch
        self._pil_image = Image
        return processor, model, torch, Image

    def _score_generation(
        self,
        torch: Any,
        processor: Any,
        outputs: Any,
    ) -> Optional[float]:
        """Estimate line confidence from mean softmax probability of generated tokens."""
        scores = getattr(outputs, "scores", None)
        sequences = getattr(outputs, "sequences", None)
        if not scores or sequences is None:
            return None

        num_steps = len(scores)
        gen_tokens = sequences[0, -num_steps:]
        skip_ids = {
            token_id
            for token_id in (
                getattr(processor.tokenizer, "pad_token_id", None),
                getattr(processor.tokenizer, "eos_token_id", None),
            )
            if token_id is not None
        }

        token_probs: List[float] = []
        for step_logits, token_id in zip(scores, gen_tokens):
            tid = int(token_id.item())
            if tid in skip_ids:
                continue
            probs = torch.softmax(step_logits[0], dim=-1)
            token_probs.append(float(probs[tid].item()))

        if not token_probs:
            return None
        return float(sum(token_probs) / len(token_probs))

    def recognize(self, image: np.ndarray) -> List[RawDetection]:
        """Segment lines with OpenCV and transcribe each crop with TrOCR."""
        prepared = prepare_image_for_engine(image, color_mode="rgb")
        line_boxes = segment_lines(
            prepared,
            min_line_height=self._config.line_min_height,
            padding=self._config.line_padding,
        )
        if not line_boxes:
            return []

        processor, model, torch, pil_image = self._load_model()
        device = next(model.parameters()).device

        detections: List[RawDetection] = []
        for x1, y1, x2, y2 in line_boxes:
            crop = prepared[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            pil_crop = pil_image.fromarray(crop)
            pixel_values = processor(images=pil_crop, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(device)

            with torch.no_grad():
                outputs = model.generate(
                    pixel_values,
                    max_new_tokens=self._config.max_new_tokens,
                    output_scores=True,
                    return_dict_in_generate=True,
                )

            text = processor.batch_decode(
                outputs.sequences, skip_special_tokens=True
            )[0]
            confidence = self._score_generation(torch, processor, outputs)
            detections.append(
                RawDetection(
                    text=str(text),
                    confidence=confidence,
                    bbox=[x1, y1, x2, y2],
                )
            )

        return detections


def create_ocr_engine(
    engine_name: str = "easyocr",
    config: Optional[OCRConfig] = None,
) -> BaseOCREngine:
    """Instantiate an OCR backend by name without eagerly importing heavy deps.

    Args:
        engine_name: ``"easyocr"`` (default) or ``"trocr"``.
        config: Optional :class:`OCRConfig` forwarded to the backend.

    Returns:
        Configured :class:`BaseOCREngine` instance.

    Raises:
        ValueError: If ``engine_name`` is not supported.
    """
    key = engine_name.strip().lower()
    if key == "easyocr":
        return EasyOCREngine(config=config)
    if key == "trocr":
        return TrOCREngine(config=config)
    if key == "paddleocr":
        return PaddleOCREngine(config=config)

    supported = ", ".join(sorted(SUPPORTED_ENGINES))
    raise ValueError(f"Unsupported OCR engine '{engine_name}'. Supported: {supported}")


def run_ocr(
    image: np.ndarray,
    *,
    source_path: str | Path = "",
    engine: str = "easyocr",
    config: Optional[OCRConfig] = None,
    ocr_engine: Optional[BaseOCREngine] = None,
    coordinate_space: str = "processed",
    preprocess_metadata: Optional[Dict[str, Any]] = None,
) -> OCRResult:
    """Run OCR on an in-memory image array and return structured, traceable output.

    Bounding-box coordinates in the returned :class:`OCRResult` correspond to
    ``image.shape[:2]`` (``(height, width)``). When ``coordinate_space="processed"``
    (the default), coordinates refer to the processed image dimensions rather
    than the original pre-resize/pre-deskew photo.

    Args:
        image: Non-empty 2D grayscale or 3D BGR/RGB/BGRA image array.
        source_path: Optional path to the original image file (for provenance).
        engine: Backend name when ``ocr_engine`` is not injected.
        config: Optional :class:`OCRConfig`.
        ocr_engine: Optional pre-built or mock :class:`BaseOCREngine` instance.
        coordinate_space: ``"processed"`` (default) or ``"original"``.
        preprocess_metadata: Optional metadata dict from preprocessing.

    Returns:
        Structured :class:`OCRResult` ready for Person 2's extraction module.
    """
    _validate_ocr_image(image)

    if coordinate_space not in SUPPORTED_COORDINATE_SPACES:
        supported = ", ".join(sorted(SUPPORTED_COORDINATE_SPACES))
        raise ValueError(
            f"Unsupported coordinate_space '{coordinate_space}'. Supported: {supported}"
        )

    cfg = config if config is not None else OCRConfig(engine=engine)
    active_engine = (
        ocr_engine
        if ocr_engine is not None
        else create_ocr_engine(engine_name=cfg.engine if config is not None else engine, config=cfg)
    )

    height, width = image.shape[:2]
    raw_detections = active_engine.recognize(image.copy())

    normalized_blocks: List[OCRBlock] = []
    for detection in raw_detections:
        cleaned_text = str(detection.text).strip()
        if not cleaned_text:
            continue

        confidence = _normalize_confidence(detection.confidence)
        bbox = normalize_bbox(detection.bbox)
        needs_review = (confidence is None) or (confidence < cfg.min_confidence)

        normalized_blocks.append(
            OCRBlock(
                block_id="",
                text=cleaned_text,
                confidence=confidence,
                bbox=bbox,
                reading_order=0,
                row_index=0,
                needs_review=needs_review,
                engine_name=active_engine.name,
            )
        )

    ordered_blocks = sort_blocks_reading_order(
        normalized_blocks,
        row_tolerance_ratio=cfg.row_tolerance_ratio,
    )
    full_text = build_full_text(ordered_blocks)
    avg_confidence = compute_avg_confidence(ordered_blocks)
    low_confidence_count = sum(1 for block in ordered_blocks if block.needs_review)

    metadata: Dict[str, Any] = dict(preprocess_metadata) if preprocess_metadata else {}
    metadata.update(
        {
            "min_confidence_threshold": float(cfg.min_confidence),
            "coordinate_space_note": (
                "Bounding boxes refer to the processed image dimensions (height, width)."
                if coordinate_space == "processed"
                else "Bounding boxes refer to the original image dimensions (height, width)."
            ),
            "confidence_note": (
                "Confidence scores are indicators of OCR uncertainty, "
                "not guarantees of correctness."
            ),
        }
    )

    return OCRResult(
        source_path=str(source_path) if source_path else "",
        engine_name=active_engine.name,
        image_size=(int(height), int(width)),
        coordinate_space=coordinate_space,
        full_text=full_text,
        blocks=ordered_blocks,
        avg_confidence=avg_confidence,
        low_confidence_count=low_confidence_count,
        metadata=metadata,
    )


def recognize_text(
    image: np.ndarray,
    *,
    source_path: str | Path = "",
    engine: str = "easyocr",
    config: Optional[OCRConfig] = None,
    ocr_engine: Optional[BaseOCREngine] = None,
    coordinate_space: str = "processed",
    preprocess_metadata: Optional[Dict[str, Any]] = None,
) -> OCRResult:
    """Compatibility wrapper around :func:`run_ocr` for Person 2 integration.

    Accepts a NumPy image array and delegates directly to :func:`run_ocr`
    without duplicating OCR logic, returning the full :class:`OCRResult`
    (bounding boxes, confidence scores, reading order, and ``full_text``).

    Args:
        image: Non-empty 2D grayscale or 3D BGR/RGB/BGRA image array.
        source_path: Optional path to the original image file (for provenance).
        engine: Backend name when ``ocr_engine`` is not injected.
        config: Optional :class:`OCRConfig`.
        ocr_engine: Optional pre-built or mock :class:`BaseOCREngine` instance.
        coordinate_space: ``"processed"`` (default) or ``"original"``.
        preprocess_metadata: Optional metadata dict from preprocessing.

    Returns:
        Structured :class:`OCRResult` from :func:`run_ocr`.
    """
    return run_ocr(
        image,
        source_path=source_path,
        engine=engine,
        config=config,
        ocr_engine=ocr_engine,
        coordinate_space=coordinate_space,
        preprocess_metadata=preprocess_metadata,
    )


def run_ocr_on_image_path(
    image_path: str | Path,
    *,
    engine: str = "easyocr",
    preprocess_config: Optional[PreprocessConfig] = None,
    ocr_config: Optional[OCRConfig] = None,
    ocr_engine: Optional[BaseOCREngine] = None,
) -> OCRResult:
    """Preprocess an image from disk and run OCR without modifying the source file.

    Uses ``PreprocessConfig(adaptive_threshold=False)`` by default so neural OCR
    engines receive deskewed grayscale imagery that preserves faint handwriting
    and decimal points.

    Args:
        image_path: Path to the raw laboratory record image.
        engine: Backend name when ``ocr_engine`` is not injected.
        preprocess_config: Optional preprocessing configuration override.
        ocr_config: Optional OCR configuration.
        ocr_engine: Optional injected/mock :class:`BaseOCREngine`.

    Returns:
        Structured :class:`OCRResult` with ``coordinate_space="processed"``.
    """
    pre_cfg = (
        preprocess_config
        if preprocess_config is not None
        else PreprocessConfig(adaptive_threshold=False)
    )
    processed_image, steps, applied_angle = preprocess_with_steps(
        image_path, config=pre_cfg
    )

    preprocess_meta: Dict[str, Any] = {
        "applied_skew_angle_deg": float(applied_angle),
        "preprocess_steps": list(steps.keys()),
        "adaptive_threshold_enabled": bool(pre_cfg.adaptive_threshold),
    }

    return run_ocr(
        processed_image,
        source_path=image_path,
        engine=engine,
        config=ocr_config,
        ocr_engine=ocr_engine,
        coordinate_space="processed",
        preprocess_metadata=preprocess_meta,
    )
