"""Unit tests for LabTrace OCR module (src/ocr.py).

All tests use injected mock OCR engines so the suite runs completely offline
without downloading EasyOCR or TrOCR weights.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

import cv2
import numpy as np
import pytest

from src.ocr import (
    BaseOCREngine,
    EasyOCREngine,
    OCRBlock,
    OCRConfig,
    OCRResult,
    RawDetection,
    TrOCREngine,
    build_full_text,
    compute_avg_confidence,
    create_ocr_engine,
    normalize_bbox,
    prepare_image_for_engine,
    recognize_text,
    run_ocr,
    run_ocr_on_image_path,
    segment_lines,
    sort_blocks_reading_order,
)
from src.preprocess import PreprocessConfig


class MockOCREngine(BaseOCREngine):
    """Deterministic mock engine returning caller-supplied RawDetection items."""

    def __init__(
        self,
        detections: List[RawDetection],
        engine_name: str = "mock-ocr",
    ) -> None:
        self._detections = list(detections)
        self._name = engine_name
        self.received_images: List[np.ndarray] = []

    @property
    def name(self) -> str:
        return self._name

    def recognize(self, image: np.ndarray) -> List[RawDetection]:
        self.received_images.append(image.copy())
        return list(self._detections)


def _make_sample_page(width: int = 800, height: int = 420) -> np.ndarray:
    """Create a synthetic BGR lab notebook image for testing."""
    page = np.full((height, width, 3), 245, dtype=np.uint8)
    lines = [
        "Trial 1:  pH = 7.25   Vol = 12.50 mL",
        "Trial 2:  pH = 6.80   Vol = 14.10 mL",
        "Temp = 23.4 C",
    ]
    for idx, text in enumerate(lines):
        cv2.putText(
            page,
            text,
            (40, 95 + idx * 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (35, 35, 45),
            2,
            cv2.LINE_AA,
        )
    return page


def _block_import_monkeypatch(monkeypatch: pytest.MonkeyPatch, blocked: set[str]) -> None:
    """Force ImportError for specific optional packages during lazy-import tests."""
    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        top_level = name.split(".")[0]
        if top_level in blocked:
            raise ImportError(f"Simulated missing package: {top_level}")
        return real_import(name, globals, locals, fromlist, level)

    for mod in list(sys.modules):
        if mod.split(".")[0] in blocked:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", _guarded_import)


# ---------------------------------------------------------------------------
# OCRConfig validation
# ---------------------------------------------------------------------------


def test_ocr_config_defaults_and_validation() -> None:
    cfg = OCRConfig()
    assert cfg.engine == "easyocr"
    assert cfg.min_confidence == 0.6

    with pytest.raises(ValueError, match="min_confidence"):
        OCRConfig(min_confidence=1.5)
    with pytest.raises(ValueError, match="min_confidence"):
        OCRConfig(min_confidence=-0.1)
    with pytest.raises(ValueError, match="row_tolerance_ratio"):
        OCRConfig(row_tolerance_ratio=0.0)
    with pytest.raises(ValueError, match="languages"):
        OCRConfig(languages=())
    with pytest.raises(ValueError, match="max_new_tokens"):
        OCRConfig(max_new_tokens=0)


# ---------------------------------------------------------------------------
# prepare_image_for_engine
# ---------------------------------------------------------------------------


def test_prepare_image_for_engine_modes_and_immutability() -> None:
    gray = np.full((60, 80), 180, dtype=np.uint8)
    gray_copy = gray.copy()
    rgb = prepare_image_for_engine(gray, color_mode="rgb")
    assert rgb.shape == (60, 80, 3)
    assert rgb.dtype == np.uint8
    rgb[0, 0] = 0
    assert np.array_equal(gray, gray_copy)

    bgr = _make_sample_page(100, 60)
    bgr_copy = bgr.copy()
    gray_out = prepare_image_for_engine(bgr, color_mode="gray")
    assert gray_out.shape == (60, 100)
    assert np.array_equal(bgr, bgr_copy)

    bgra = np.dstack([bgr, np.full((60, 100), 255, dtype=np.uint8)])
    rgb_from_bgra = prepare_image_for_engine(bgra, color_mode="rgb")
    assert rgb_from_bgra.shape == (60, 100, 3)


def test_prepare_image_for_engine_invalid_inputs_raise() -> None:
    with pytest.raises(TypeError):
        prepare_image_for_engine("not_an_image")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        prepare_image_for_engine(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError, match="Unsupported color_mode"):
        prepare_image_for_engine(np.zeros((10, 10), dtype=np.uint8), color_mode="hsv")


# ---------------------------------------------------------------------------
# normalize_bbox
# ---------------------------------------------------------------------------


def test_normalize_bbox_rect_and_quad() -> None:
    rect = normalize_bbox([10, 20, 110, 60])
    assert rect == [[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]]

    quad = normalize_bbox([[10.126, 20], [100, 20], [100, 50], [10, 50]])
    assert quad == [[10.13, 20.0], [100.0, 20.0], [100.0, 50.0], [10.0, 50.0]]


def test_normalize_bbox_invalid_raises() -> None:
    with pytest.raises(ValueError, match="None"):
        normalize_bbox(None)
    with pytest.raises(ValueError, match="Unsupported bounding box shape"):
        normalize_bbox([1, 2, 3])
    with pytest.raises(ValueError, match="non-finite"):
        normalize_bbox([0, 0, float("nan"), 10])


# ---------------------------------------------------------------------------
# segment_lines
# ---------------------------------------------------------------------------


def test_segment_lines_detects_three_lines_top_to_bottom() -> None:
    page = _make_sample_page(800, 420)
    boxes = segment_lines(page, min_line_height=10, padding=4)
    assert len(boxes) == 3

    ys = [b[1] for b in boxes]
    assert ys == sorted(ys)
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= 800
        assert 0 <= y1 < y2 <= 420


def test_segment_lines_blank_image_returns_empty() -> None:
    blank = np.full((300, 400), 250, dtype=np.uint8)
    assert segment_lines(blank) == []


# ---------------------------------------------------------------------------
# Reading order, full text, and average confidence
# ---------------------------------------------------------------------------


def test_sort_blocks_reading_order_and_build_full_text() -> None:
    shuffled = [
        OCRBlock("", "Temp = 23.4 C", 0.90, normalize_bbox([40, 200, 260, 235]), 0, 0, False, "mock"),
        OCRBlock("", "Vol = 12.50 mL", 0.85, normalize_bbox([320, 80, 540, 115]), 0, 0, False, "mock"),
        OCRBlock("", "Trial 1: pH = 7.25", 0.92, normalize_bbox([40, 82, 290, 117]), 0, 0, False, "mock"),
    ]

    ordered = sort_blocks_reading_order(shuffled, row_tolerance_ratio=0.5)
    assert [b.block_id for b in ordered] == ["b001", "b002", "b003"]
    assert [b.text for b in ordered] == [
        "Trial 1: pH = 7.25",
        "Vol = 12.50 mL",
        "Temp = 23.4 C",
    ]
    assert [b.row_index for b in ordered] == [0, 0, 1]
    assert [b.reading_order for b in ordered] == [0, 1, 2]
    assert build_full_text(ordered) == "Trial 1: pH = 7.25 Vol = 12.50 mL\nTemp = 23.4 C"
    assert compute_avg_confidence(ordered) == 0.89


def test_compute_avg_confidence_handles_none_and_empty() -> None:
    assert compute_avg_confidence([]) is None
    blocks = [
        OCRBlock("b001", "abc", None, normalize_bbox([0, 0, 10, 10]), 0, 0, True, "mock"),
    ]
    assert compute_avg_confidence(blocks) is None


# ---------------------------------------------------------------------------
# Engine factory & lazy imports
# ---------------------------------------------------------------------------


def test_create_ocr_engine_supported_and_unknown() -> None:
    assert isinstance(create_ocr_engine("easyocr"), EasyOCREngine)
    assert isinstance(create_ocr_engine("TrOCR"), TrOCREngine)

    with pytest.raises(ValueError, match="Unsupported OCR engine"):
        create_ocr_engine("unknown_engine")


def test_lazy_import_missing_easyocr_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_import_monkeypatch(monkeypatch, {"easyocr"})
    engine = EasyOCREngine()
    with pytest.raises(ImportError, match="easyocr"):
        engine.recognize(np.full((40, 80), 255, dtype=np.uint8))


def test_lazy_import_missing_trocr_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_import_monkeypatch(monkeypatch, {"torch", "transformers"})
    engine = TrOCREngine()
    page = _make_sample_page(400, 200)
    with pytest.raises(ImportError, match="transformers"):
        engine.recognize(page)


def test_easyocr_and_trocr_return_shared_raw_detection_type() -> None:
    """Verify both backends return RawDetection when their libs are mocked."""
    # Mock EasyOCR reader directly
    easy = EasyOCREngine()

    class _FakeReader:
        def readtext(self, image: np.ndarray, detail: int = 1, paragraph: bool = False):
            return [([[10, 10], [100, 10], [100, 40], [10, 40]], "pH = 7.25", 0.93)]

    easy._reader = _FakeReader()
    easy_out = easy.recognize(np.full((80, 200), 255, dtype=np.uint8))
    assert len(easy_out) == 1
    assert isinstance(easy_out[0], RawDetection)
    assert easy_out[0].text == "pH = 7.25"
    assert easy_out[0].confidence == pytest.approx(0.93)

    # Mock TrOCR model/processor directly
    trocr = TrOCREngine()

    class _FakeTensor:
        def __init__(self, data: Any) -> None:
            self._data = data

        def to(self, device: Any) -> "_FakeTensor":
            return self

        def item(self) -> float:
            return float(self._data)

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return self

        def __iter__(self):
            for x in self._data:
                yield _FakeTensor(x)

    class _FakeOutputs:
        def __init__(self) -> None:
            self.sequences = [[1, 2]]
            self.scores = None

    class _FakeParam:
        device = "cpu"

    class _FakeModel:
        def parameters(self):
            return iter([_FakeParam()])

        def generate(self, pixel_values: Any, **kwargs: Any) -> _FakeOutputs:
            return _FakeOutputs()

    class _FakeProcessor:
        def __call__(self, images: Any, return_tensors: str = "pt"):
            class _Batch:
                pixel_values = _FakeTensor(0.0)
            return _Batch()

        def batch_decode(self, sequences: Any, skip_special_tokens: bool = True):
            return ["Trial 1: pH = 7.25"]

    class _FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args: Any):
            return False

    class _FakeTorch:
        def no_grad(self):
            return _FakeNoGrad()

    class _FakePIL:
        @staticmethod
        def fromarray(arr: np.ndarray) -> np.ndarray:
            return arr

    trocr._processor = _FakeProcessor()
    trocr._model = _FakeModel()
    trocr._torch = _FakeTorch()
    trocr._pil_image = _FakePIL()

    trocr_out = trocr.recognize(_make_sample_page(800, 420))
    assert len(trocr_out) == 3
    assert all(isinstance(d, RawDetection) for d in trocr_out)
    assert trocr_out[0].text == "Trial 1: pH = 7.25"
    assert trocr_out[0].confidence is None


# ---------------------------------------------------------------------------
# run_ocr & OCRResult serialization
# ---------------------------------------------------------------------------


def test_run_ocr_flags_low_and_missing_confidence_and_skips_blank_text() -> None:
    page = _make_sample_page(800, 420)
    mock = MockOCREngine(
        detections=[
            RawDetection("Vol = 12.50 mL", 0.42, [340, 80, 560, 115]),
            RawDetection("   ", 0.99, [0, 0, 10, 10]),
            RawDetection("Trial 1: pH = 7.25", 0.92, [40, 80, 310, 115]),
            RawDetection("faint pencil note", None, [40, 200, 300, 235]),
        ]
    )

    result = run_ocr(
        page,
        source_path="dataset/raw/sample.png",
        config=OCRConfig(min_confidence=0.6),
        ocr_engine=mock,
    )

    assert isinstance(result, OCRResult)
    assert result.engine_name == "mock-ocr"
    assert result.image_size == (420, 800)
    assert result.coordinate_space == "processed"
    assert len(result.blocks) == 3
    assert [b.text for b in result.blocks] == [
        "Trial 1: pH = 7.25",
        "Vol = 12.50 mL",
        "faint pencil note",
    ]
    assert [b.needs_review for b in result.blocks] == [False, True, True]
    assert result.low_confidence_count == 2
    assert result.avg_confidence == pytest.approx(0.67)
    assert "uncertainty" in result.metadata["confidence_note"].lower()
    assert "processed image dimensions" in result.metadata["coordinate_space_note"].lower()


def test_run_ocr_invalid_coordinate_space_and_confidence_raise() -> None:
    page = np.full((50, 50), 255, dtype=np.uint8)
    mock = MockOCREngine([])

    with pytest.raises(ValueError, match="Unsupported coordinate_space"):
        run_ocr(page, ocr_engine=mock, coordinate_space="world")

    bad_conf = MockOCREngine([RawDetection("oops", 1.7, [0, 0, 10, 10])])
    with pytest.raises(ValueError, match="Confidence must be in"):
        run_ocr(page, ocr_engine=bad_conf)


def test_ocr_result_json_round_trip_and_overwrite_guard(tmp_path: Path) -> None:
    img_path = tmp_path / "source.png"
    cv2.imwrite(str(img_path), _make_sample_page(400, 220))

    result = run_ocr(
        _make_sample_page(400, 220),
        source_path=img_path,
        ocr_engine=MockOCREngine([RawDetection("pH = 7.0", 0.88, [10, 20, 120, 50])]),
    )

    as_dict = result.to_dict()
    assert set(as_dict.keys()) == {
        "source_path",
        "engine_name",
        "image_size",
        "coordinate_space",
        "full_text",
        "avg_confidence",
        "low_confidence_count",
        "metadata",
        "blocks",
    }

    parsed = json.loads(result.to_json())
    assert parsed["blocks"][0]["block_id"] == "b001"

    out_json = tmp_path / "nested" / "ocr_output.json"
    saved = result.save_json(out_json)
    assert saved.exists()
    assert json.loads(saved.read_text(encoding="utf-8"))["full_text"] == "pH = 7.0"

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        result.save_json(img_path)


# ---------------------------------------------------------------------------
# End-to-end integration with src/preprocess.py
# ---------------------------------------------------------------------------


def test_run_ocr_on_image_path_defaults_to_grayscale_no_threshold(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "lab_page.png"
    raw = _make_sample_page(700, 420)
    cv2.imwrite(str(img_path), raw)
    disk_bytes_before = img_path.read_bytes()

    mock = MockOCREngine(
        [RawDetection("Trial 1: pH = 7.25", 0.91, [40, 80, 320, 120])]
    )
    result = run_ocr_on_image_path(img_path, ocr_engine=mock)

    # Default keeps grayscale (adaptive_threshold=False) and does not modify source.
    assert img_path.read_bytes() == disk_bytes_before
    assert result.coordinate_space == "processed"
    assert result.metadata["adaptive_threshold_enabled"] is False
    assert "thresholded" not in result.metadata["preprocess_steps"]
    assert "deskewed" in result.metadata["preprocess_steps"]
    assert mock.received_images[0].ndim == 2
    assert len(np.unique(mock.received_images[0])) > 2


def test_run_ocr_on_image_path_respects_custom_preprocess_config(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "lab_page_bin.png"
    cv2.imwrite(str(img_path), _make_sample_page(500, 320))

    mock = MockOCREngine([])
    result = run_ocr_on_image_path(
        img_path,
        preprocess_config=PreprocessConfig(adaptive_threshold=True, deskew=False),
        ocr_engine=mock,
    )

    assert result.metadata["adaptive_threshold_enabled"] is True
    assert "thresholded" in result.metadata["preprocess_steps"]
    assert "deskewed" not in result.metadata["preprocess_steps"]
    assert set(np.unique(mock.received_images[0])).issubset({0, 255})


def test_run_ocr_on_image_path_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_ocr_on_image_path(tmp_path / "missing.png", ocr_engine=MockOCREngine([]))


# ---------------------------------------------------------------------------
# recognize_text compatibility wrapper
# ---------------------------------------------------------------------------


def test_recognize_text_matches_run_ocr_output() -> None:
    page = _make_sample_page(800, 420)
    detections = [
        RawDetection("Vol = 12.50 mL", 0.91, [330, 80, 560, 115]),
        RawDetection("Trial 1: pH = 7.25", 0.94, [40, 82, 310, 117]),
        RawDetection("Delta = -0.15", 0.45, [580, 80, 740, 115]),
    ]
    cfg = OCRConfig(min_confidence=0.6)

    expected = run_ocr(page, config=cfg, ocr_engine=MockOCREngine(detections))
    actual = recognize_text(page, config=cfg, ocr_engine=MockOCREngine(detections))

    assert isinstance(actual, OCRResult)
    assert actual.to_dict() == expected.to_dict()
    assert actual.full_text == "Trial 1: pH = 7.25 Vol = 12.50 mL Delta = -0.15"
    assert [b.reading_order for b in actual.blocks] == [0, 1, 2]
    assert [b.confidence for b in actual.blocks] == [0.94, 0.91, 0.45]
    assert [b.needs_review for b in actual.blocks] == [False, False, True]


def test_recognize_text_delegates_to_run_ocr_with_single_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _make_sample_page(300, 150)
    sentinel = run_ocr(page, ocr_engine=MockOCREngine([]))
    captured: dict[str, Any] = {}

    def _fake_run_ocr(image: np.ndarray, **kwargs: Any) -> OCRResult:
        captured["image"] = image
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr("src.ocr.run_ocr", _fake_run_ocr)
    result = recognize_text(page)

    assert result is sentinel
    assert captured["image"] is page
    assert captured["kwargs"]["engine"] == "easyocr"
    assert captured["kwargs"]["coordinate_space"] == "processed"


def test_recognize_text_invalid_image_raises() -> None:
    with pytest.raises(TypeError):
        recognize_text("not_an_ndarray")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        recognize_text(np.array([], dtype=np.uint8))
