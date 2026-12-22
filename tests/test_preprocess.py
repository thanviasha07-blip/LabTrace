"""Unit tests for LabTrace image preprocessing (src/preprocess.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocess import (
    PreprocessConfig,
    apply_adaptive_threshold,
    correct_skew,
    denoise_image,
    estimate_skew_angle,
    load_image,
    preprocess_image,
    preprocess_with_steps,
    resize_image,
    save_image,
    to_grayscale,
)


def _make_lab_page(
    width: int = 800,
    height: int = 500,
    angle_deg: float = 0.0,
    add_shadow: bool = False,
    add_noise: bool = False,
) -> np.ndarray:
    """Create a synthetic BGR lab-record image for deterministic unit tests."""
    page = np.full((height, width, 3), 245, dtype=np.uint8)

    lines = [
        "LabTrace Titration Record",
        "Trial 1:  pH = 7.25   Vol = 12.50 mL",
        "Trial 2:  pH = 6.80   Vol = 14.10 mL",
        "Temp: 23.4 C   Buffer: 0.1 M NaOH",
        "Observation: faint pink endpoint.",
    ]
    for idx, text in enumerate(lines):
        y = 95 + idx * 80
        cv2.putText(
            page,
            text,
            (50, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (35, 35, 45),
            2,
            cv2.LINE_AA,
        )

    if add_shadow:
        # Smooth left-to-right lighting gradient simulating phone shadow.
        grad = np.linspace(1.0, 0.55, width, dtype=np.float32)[None, :, None]
        page = np.clip(page.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    if add_noise:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 10.0, size=page.shape)
        page = np.clip(page.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if abs(angle_deg) > 1e-6:
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        page = cv2.warpAffine(
            page,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(245, 245, 245),
        )

    return page


# ---------------------------------------------------------------------------
# load_image
# ---------------------------------------------------------------------------


def test_load_image_valid_png(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    sample = _make_lab_page(200, 120)
    assert cv2.imwrite(str(img_path), sample)

    loaded = load_image(img_path)
    assert isinstance(loaded, np.ndarray)
    assert loaded.shape == sample.shape
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, sample)


def test_load_image_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")


def test_load_image_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a regular file"):
        load_image(tmp_path)


@pytest.mark.parametrize("filename", ["notes.txt", "data.pdf", "noext"])
def test_load_image_unsupported_format_raises(tmp_path: Path, filename: str) -> None:
    file_path = tmp_path / filename
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image format"):
        load_image(file_path)


def test_load_image_empty_file_raises(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.png"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_image(empty_path)


def test_load_image_corrupted_file_raises(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.png"
    bad_path.write_bytes(b"this is definitely not a valid png image")
    with pytest.raises(ValueError, match="corrupted"):
        load_image(bad_path)


# ---------------------------------------------------------------------------
# to_grayscale
# ---------------------------------------------------------------------------


def test_to_grayscale_from_bgr_and_bgra() -> None:
    bgr = _make_lab_page(160, 100)
    bgr_snapshot = bgr.copy()

    gray = to_grayscale(bgr)
    assert gray.ndim == 2
    assert gray.shape == (100, 160)
    assert np.array_equal(bgr, bgr_snapshot)

    alpha = np.full((100, 160, 1), 255, dtype=np.uint8)
    bgra = np.concatenate([bgr, alpha], axis=2)
    gray_from_bgra = to_grayscale(bgra)
    assert gray_from_bgra.ndim == 2
    assert gray_from_bgra.shape == (100, 160)


def test_to_grayscale_already_gray_returns_independent_copy() -> None:
    gray = np.full((50, 60), 120, dtype=np.uint8)
    result = to_grayscale(gray)
    assert np.array_equal(result, gray)
    result[0, 0] = 0
    assert gray[0, 0] == 120


def test_to_grayscale_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="empty"):
        to_grayscale(np.array([], dtype=np.uint8))
    with pytest.raises(TypeError):
        to_grayscale("not_an_image")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# resize_image
# ---------------------------------------------------------------------------


def test_resize_image_preserves_aspect_ratio_when_downscaling() -> None:
    image = np.full((1000, 2000, 3), 255, dtype=np.uint8)
    resized = resize_image(image, max_width=1000, max_height=1000)

    assert resized.shape[:2] == (500, 1000)
    assert image.shape[:2] == (1000, 2000)


def test_resize_image_no_upscale_by_default() -> None:
    image = np.full((200, 400), 200, dtype=np.uint8)
    result = resize_image(image, max_width=1600, max_height=2000, upscale=False)

    assert result.shape == (200, 400)
    result[0, 0] = 0
    assert image[0, 0] == 200


def test_resize_image_upscale_when_enabled() -> None:
    image = np.full((200, 400), 200, dtype=np.uint8)
    result = resize_image(image, max_width=800, max_height=800, upscale=True)
    assert result.shape == (400, 800)


def test_resize_image_invalid_bounds_raise() -> None:
    image = np.full((50, 50), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="positive"):
        resize_image(image, max_width=0, max_height=100)


# ---------------------------------------------------------------------------
# denoise_image
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["bilateral", "median", "nlm"])
def test_denoise_image_methods_preserve_shape_and_original(method: str) -> None:
    noisy = _make_lab_page(200, 120, add_noise=True)
    gray_noisy = to_grayscale(noisy)
    original_copy = gray_noisy.copy()

    denoised = denoise_image(gray_noisy, method=method)
    assert denoised.shape == gray_noisy.shape
    assert denoised.dtype == gray_noisy.dtype
    assert np.array_equal(gray_noisy, original_copy)

    # Check that flat background noise variance decreases without erasing text.
    bg_before = float(np.std(gray_noisy[5:35, 5:180]))
    bg_after = float(np.std(denoised[5:35, 5:180]))
    assert bg_after < bg_before


def test_denoise_image_invalid_method_and_params_raise() -> None:
    gray = np.full((60, 60), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported denoise method"):
        denoise_image(gray, method="magic")
    with pytest.raises(ValueError, match="odd integer"):
        denoise_image(gray, method="median", ksize=4)
    with pytest.raises(ValueError, match="positive"):
        denoise_image(gray, method="bilateral", d=0)


# ---------------------------------------------------------------------------
# estimate_skew_angle & correct_skew
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tilt_deg", [-6.0, 7.0])
def test_skew_estimation_and_correction(tilt_deg: float) -> None:
    tilted = _make_lab_page(800, 500, angle_deg=tilt_deg)
    snapshot = tilted.copy()

    est_angle = estimate_skew_angle(tilted, max_angle=15.0)
    # Rotating CCW by tilt_deg requires correction of roughly -tilt_deg.
    assert abs(est_angle - (-tilt_deg)) <= 1.2

    deskewed, applied_angle = correct_skew(tilted, max_angle=15.0)
    assert abs(applied_angle - (-tilt_deg)) <= 1.2
    assert np.array_equal(tilted, snapshot)

    residual = estimate_skew_angle(deskewed, max_angle=15.0)
    assert abs(residual) <= 1.2


def test_correct_skew_skips_tiny_angle_and_returns_copy() -> None:
    straight = _make_lab_page(500, 320, angle_deg=0.0)
    deskewed, applied_angle = correct_skew(straight, min_angle=0.5)
    assert applied_angle == 0.0
    assert np.array_equal(deskewed, straight)
    deskewed[0, 0] = 0
    assert (straight[0, 0] != 0).all()


def test_estimate_skew_angle_blank_image_is_zero() -> None:
    blank = np.full((300, 400), 250, dtype=np.uint8)
    assert estimate_skew_angle(blank) == 0.0


def test_correct_skew_explicit_angle_expands_canvas() -> None:
    page = np.full((200, 300), 255, dtype=np.uint8)
    rotated, applied = correct_skew(page, angle=10.0)
    assert applied == 10.0
    assert rotated.shape[0] > page.shape[0]
    assert rotated.shape[1] > page.shape[1]


# ---------------------------------------------------------------------------
# apply_adaptive_threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["gaussian", "mean"])
def test_adaptive_threshold_handles_shadow_and_returns_binary(method: str) -> None:
    shadowed = _make_lab_page(600, 400, add_shadow=True)
    snapshot = shadowed.copy()

    binary = apply_adaptive_threshold(shadowed, method=method, block_size=21, c=10)
    assert binary.ndim == 2
    assert binary.shape == (400, 600)
    assert set(np.unique(binary)).issubset({0, 255})
    assert np.array_equal(shadowed, snapshot)

    # Confirm both ink (0) and paper (255) are present across left and right halves.
    left_ink_ratio = float(np.mean(binary[:, :300] == 0))
    right_ink_ratio = float(np.mean(binary[:, 300:] == 0))
    assert 0.01 < left_ink_ratio < 0.4
    assert 0.01 < right_ink_ratio < 0.4


def test_adaptive_threshold_invalid_params_raise() -> None:
    gray = np.full((60, 60), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported threshold method"):
        apply_adaptive_threshold(gray, method="otsu")
    with pytest.raises(ValueError, match="odd integer"):
        apply_adaptive_threshold(gray, block_size=20)
    with pytest.raises(ValueError, match="odd integer"):
        apply_adaptive_threshold(gray, block_size=1)


# ---------------------------------------------------------------------------
# save_image & end-to-end pipeline
# ---------------------------------------------------------------------------


def test_save_image_refuses_overwrite_source(tmp_path: Path) -> None:
    img_path = tmp_path / "orig.png"
    sample = _make_lab_page(100, 80)
    cv2.imwrite(str(img_path), sample)

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        save_image(sample, img_path, source_path=img_path)


def test_preprocess_image_default_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "record.png"
    raw = _make_lab_page(800, 500, angle_deg=5.0, add_shadow=True, add_noise=True)
    cv2.imwrite(str(img_path), raw)
    disk_bytes_before = img_path.read_bytes()

    result = preprocess_image(img_path)
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert set(np.unique(result)).issubset({0, 255})
    assert img_path.read_bytes() == disk_bytes_before


def test_preprocess_with_steps_toggles_and_preserves_original(tmp_path: Path) -> None:
    img_path = tmp_path / "record.png"
    raw = _make_lab_page(400, 260, angle_deg=4.0)
    cv2.imwrite(str(img_path), raw)

    # All steps disabled -> exact copy of original BGR image.
    cfg_none = PreprocessConfig(
        resize=False,
        grayscale=False,
        denoise=False,
        deskew=False,
        adaptive_threshold=False,
    )
    out_none, steps_none, angle_none = preprocess_with_steps(img_path, cfg_none)
    assert angle_none == 0.0
    assert list(steps_none.keys()) == ["original"]
    assert np.array_equal(out_none, raw)
    assert np.array_equal(steps_none["original"], raw)

    # Grayscale + denoise + deskew only (ideal for neural OCR like TrOCR/EasyOCR).
    cfg_neural = PreprocessConfig(adaptive_threshold=False)
    out_neural, steps_neural, angle_neural = preprocess_with_steps(img_path, cfg_neural)
    assert out_neural.ndim == 2
    assert "thresholded" not in steps_neural
    assert "deskewed" in steps_neural
    assert abs(angle_neural - (-4.0)) <= 1.2
    assert np.array_equal(steps_neural["original"], raw)
