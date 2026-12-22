"""Image preprocessing pipeline for LabTrace.

Prepares photographed handwritten laboratory records for downstream OCR
while preserving thin strokes, decimal points, and original source images.
Every transformation returns a new NumPy array without mutating its input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# Image file extensions supported by the loader (checked case-insensitively).
SUPPORTED_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

SUPPORTED_DENOISE_METHODS = frozenset({"bilateral", "nlm", "median"})
SUPPORTED_THRESHOLD_METHODS = frozenset({"gaussian", "mean"})


@dataclass
class PreprocessConfig:
    """Configuration controlling which preprocessing steps run and their tuning.

    Defaults are intentionally conservative to avoid erasing faint pencil marks,
    thin pen strokes, subscripts, or decimal points common in handwritten lab notes.
    """

    # Individual step toggles
    resize: bool = True
    grayscale: bool = True
    denoise: bool = True
    deskew: bool = True
    adaptive_threshold: bool = True

    # Aspect-ratio-preserving resize settings
    max_width: int = 1600
    max_height: int = 2000
    upscale: bool = False

    # Denoising settings (bilateral preserves sharp ink edges better than Gaussian blur)
    denoise_method: str = "bilateral"
    denoise_d: int = 5
    denoise_sigma_color: float = 40.0
    denoise_sigma_space: float = 40.0
    denoise_ksize: int = 3
    denoise_h: float = 7.0

    # Skew/rotation correction settings (degrees)
    max_skew_angle: float = 15.0
    min_skew_angle: float = 0.5
    coarse_angle_step: float = 1.0
    fine_angle_step: float = 0.2

    # Adaptive thresholding settings (block_size must be odd and >= 3)
    threshold_method: str = "gaussian"
    threshold_block_size: int = 21
    threshold_c: float = 10.0


def _validate_image(image: object, name: str = "image") -> np.ndarray:
    """Validate that an object is a non-empty NumPy image array."""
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


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk using OpenCV with strict validation.

    Validates path existence, file type, non-empty size, supported format,
    and successful decoding so callers get clear, actionable exceptions.

    Args:
        image_path: Path to an input image file.

    Returns:
        Loaded image as a new BGR uint8 NumPy array.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
        ValueError: If the path is not a file, has an unsupported extension,
            is empty, or cannot be decoded as a valid image.
    """
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a regular file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported image format '{suffix or '<none>'}' for '{path}'. "
            f"Supported formats: {supported}"
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Image file is empty (0 bytes): {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image (file may be corrupted): {path}")

    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to single-channel grayscale without modifying the input.

    Args:
        image: Input BGR, BGRA, or already-grayscale image array.

    Returns:
        A new 2D grayscale NumPy array.
    """
    _validate_image(image)

    if image.ndim == 2:
        return image.copy()

    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0].copy()
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError(f"Unsupported channel count for grayscale conversion: {channels}")


def resize_image(
    image: np.ndarray,
    max_width: int = 1600,
    max_height: int = 2000,
    upscale: bool = False,
) -> np.ndarray:
    """Resize an image while preserving its aspect ratio.

    Uses ``cv2.INTER_AREA`` when downscaling to avoid aliasing thin pen strokes
    and ``cv2.INTER_CUBIC`` when upscaling is explicitly enabled.

    Args:
        image: Input grayscale or color image array.
        max_width: Maximum allowed output width in pixels.
        max_height: Maximum allowed output height in pixels.
        upscale: If False (default), images already within bounds are returned
            as a copy at their original resolution to avoid unnecessary blurring.

    Returns:
        A new resized (or copied) NumPy array preserving the original aspect ratio.
    """
    _validate_image(image)

    if max_width <= 0 or max_height <= 0:
        raise ValueError(
            f"max_width and max_height must be positive, got ({max_width}, {max_height})."
        )

    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)

    if scale >= 1.0 and not upscale:
        return image.copy()

    if abs(scale - 1.0) < 1e-6:
        return image.copy()

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC

    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    d: int = 5,
    sigma_color: float = 40.0,
    sigma_space: float = 40.0,
    ksize: int = 3,
    h: float = 7.0,
) -> np.ndarray:
    """Remove camera noise and paper grain while preserving handwritten strokes.

    Supported methods:
    - ``"bilateral"`` (default): Edge-preserving smoothing suited to ink on paper.
    - ``"nlm"``: Non-local means denoising for heavier grain (slower on CPU).
    - ``"median"``: Gentle median filter for isolated salt-and-pepper specks.

    Args:
        image: Input grayscale or BGR image array.
        method: Denoising algorithm name.
        d: Pixel neighborhood diameter for bilateral filtering.
        sigma_color: Color/intensity sigma for bilateral filtering.
        sigma_space: Coordinate space sigma for bilateral filtering.
        ksize: Kernel size for median filtering (must be odd and >= 3).
        h: Filter strength for non-local means denoising.

    Returns:
        A new denoised NumPy array with the same shape and dtype as the input.
    """
    _validate_image(image)

    method_key = method.lower()
    if method_key not in SUPPORTED_DENOISE_METHODS:
        supported = ", ".join(sorted(SUPPORTED_DENOISE_METHODS))
        raise ValueError(
            f"Unsupported denoise method '{method}'. Supported: {supported}"
        )

    working = image.copy()

    # OpenCV bilateral/NLM expect 1- or 3-channel images; handle BGRA cleanly.
    if working.ndim == 3 and working.shape[2] == 4:
        alpha = working[:, :, 3]
        bgr = working[:, :, :3]
        denoised_bgr = denoise_image(
            bgr,
            method=method_key,
            d=d,
            sigma_color=sigma_color,
            sigma_space=sigma_space,
            ksize=ksize,
            h=h,
        )
        return np.dstack([denoised_bgr, alpha])

    if method_key == "bilateral":
        if d <= 0:
            raise ValueError(f"bilateral 'd' must be positive, got {d}.")
        if sigma_color <= 0 or sigma_space <= 0:
            raise ValueError("sigma_color and sigma_space must be positive.")
        return cv2.bilateralFilter(working, d, sigma_color, sigma_space)

    if method_key == "median":
        if ksize < 3 or ksize % 2 == 0:
            raise ValueError(
                f"median 'ksize' must be an odd integer >= 3, got {ksize}."
            )
        return cv2.medianBlur(working, ksize)

    # Non-local means ("nlm")
    if h <= 0:
        raise ValueError(f"nlm 'h' must be positive, got {h}.")
    if working.ndim == 2 or (working.ndim == 3 and working.shape[2] == 1):
        gray = working if working.ndim == 2 else working[:, :, 0]
        return cv2.fastNlMeansDenoising(
            gray, None, h=h, templateWindowSize=7, searchWindowSize=21
        )
    return cv2.fastNlMeansDenoisingColored(
        working, None, h=h, hColor=h, templateWindowSize=7, searchWindowSize=21
    )


def _rotate_with_bounds(
    image: np.ndarray,
    angle_deg: float,
    border_value: int | float | Tuple[int, ...],
) -> np.ndarray:
    """Rotate an image counter-clockwise by ``angle_deg`` without clipping corners.

    Args:
        image: Input grayscale or color image.
        angle_deg: Rotation angle in degrees (positive = counter-clockwise).
        border_value: Pixel fill value for exposed corners.

    Returns:
        Rotated image expanded to contain the full rotated frame.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_val = abs(rot_matrix[0, 0])
    sin_val = abs(rot_matrix[0, 1])

    new_width = max(1, int(np.ceil((height * sin_val) + (width * cos_val))))
    new_height = max(1, int(np.ceil((height * cos_val) + (width * sin_val))))

    rot_matrix[0, 2] += (new_width / 2.0) - center[0]
    rot_matrix[1, 2] += (new_height / 2.0) - center[1]

    return cv2.warpAffine(
        image,
        rot_matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _default_border_value(image: np.ndarray) -> int | Tuple[int, ...]:
    """Estimate background paper intensity from image borders for rotation padding."""
    top = image[0, :]
    bottom = image[-1, :]
    left = image[:, 0]
    right = image[:, -1]

    if image.ndim == 2:
        border_pixels = np.concatenate([top, bottom, left, right])
        return int(np.median(border_pixels))

    channels = image.shape[2]
    border_pixels = np.concatenate(
        [
            top.reshape(-1, channels),
            bottom.reshape(-1, channels),
            left.reshape(-1, channels),
            right.reshape(-1, channels),
        ],
        axis=0,
    )
    medians = np.median(border_pixels, axis=0)
    return tuple(int(v) for v in medians)


def _projection_score(binary_inv: np.ndarray, angle_deg: float) -> float:
    """Score how horizontally aligned text rows are after rotating by ``angle_deg``.

    Uses the variance of horizontal projection row sums: upright text produces
    sharp peaks on text lines and deep valleys in whitespace between lines.
    """
    height, width = binary_inv.shape[:2]
    center = (width / 2.0, height / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        binary_inv,
        rot_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    row_sums = np.sum(rotated, axis=1, dtype=np.float64)
    return float(np.var(row_sums))


def estimate_skew_angle(
    image: np.ndarray,
    max_angle: float = 15.0,
    coarse_step: float = 1.0,
    fine_step: float = 0.2,
) -> float:
    """Estimate page skew angle using coarse-to-fine horizontal projection variance.

    Returns the counter-clockwise correction angle (in degrees) that aligns
    handwritten text lines horizontally. For example, if a page is tilted
    5 degrees counter-clockwise, this returns roughly ``-5.0`` so applying
    ``correct_skew`` straightens it.

    Args:
        image: Input grayscale or color image array.
        max_angle: Maximum absolute skew angle (degrees) to search.
        coarse_step: Step size (degrees) for the initial sweep.
        fine_step: Step size (degrees) for the local refinement sweep.

    Returns:
        Estimated correction angle in degrees within ``[-max_angle, +max_angle]``.
    """
    _validate_image(image)

    if max_angle <= 0 or coarse_step <= 0 or fine_step <= 0:
        raise ValueError("max_angle, coarse_step, and fine_step must be positive.")

    gray = to_grayscale(image)

    # Downscale working mask for fast skew estimation while retaining line structure.
    work = resize_image(gray, max_width=700, max_height=700, upscale=False)

    height, width = work.shape[:2]
    min_dim = min(height, width)
    if min_dim < 5:
        return 0.0

    # Adaptive threshold inverted so dark ink becomes white foreground pixels
    # even under uneven shadows/lighting.
    block_size = min(31, max(3, (min_dim // 10) | 1))
    binary_inv = cv2.adaptiveThreshold(
        work,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        10,
    )

    # If the page is blank or nearly uniform, avoid spurious rotation.
    foreground_ratio = float(np.count_nonzero(binary_inv)) / float(binary_inv.size)
    if foreground_ratio < 0.002 or foreground_ratio > 0.95:
        return 0.0

    # Lightly join horizontally adjacent characters within a line to sharpen peaks.
    kernel_w = max(3, min(15, width // 40))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    binary_lines = cv2.dilate(binary_inv, kernel, iterations=1)

    coarse_angles = np.arange(-max_angle, max_angle + coarse_step * 0.5, coarse_step)
    best_angle = 0.0
    best_score = -1.0

    for angle in coarse_angles:
        score = _projection_score(binary_lines, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    fine_start = max(-max_angle, best_angle - coarse_step)
    fine_end = min(max_angle, best_angle + coarse_step)
    fine_angles = np.arange(fine_start, fine_end + fine_step * 0.5, fine_step)

    for angle in fine_angles:
        score = _projection_score(binary_lines, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(best_angle, 2)


def correct_skew(
    image: np.ndarray,
    angle: Optional[float] = None,
    max_angle: float = 15.0,
    min_angle: float = 0.5,
    coarse_step: float = 1.0,
    fine_step: float = 0.2,
) -> Tuple[np.ndarray, float]:
    """Rotate an image to correct page skew without clipping handwritten content.

    When ``angle`` is omitted, the correction angle is estimated automatically
    via :func:`estimate_skew_angle`. Rotations smaller than ``min_angle`` are
    skipped to avoid unnecessary interpolation blur on already straight pages.

    Args:
        image: Input grayscale or color image array.
        angle: Optional explicit counter-clockwise rotation angle in degrees.
        max_angle: Maximum absolute skew angle searched when ``angle`` is None.
        min_angle: Minimum absolute angle threshold required to apply rotation.
        coarse_step: Coarse search step in degrees.
        fine_step: Fine search step in degrees.

    Returns:
        Tuple of ``(deskewed_image, applied_angle_deg)``.
    """
    _validate_image(image)

    target_angle = (
        float(angle)
        if angle is not None
        else estimate_skew_angle(
            image,
            max_angle=max_angle,
            coarse_step=coarse_step,
            fine_step=fine_step,
        )
    )

    if abs(target_angle) < min_angle:
        return image.copy(), 0.0

    border_val = _default_border_value(image)
    rotated = _rotate_with_bounds(image, target_angle, border_value=border_val)
    return rotated, target_angle


def apply_adaptive_threshold(
    image: np.ndarray,
    method: str = "gaussian",
    block_size: int = 21,
    c: float = 10.0,
) -> np.ndarray:
    """Binarize a handwritten page using adaptive thresholding.

    Adaptive thresholding handles uneven notebook illumination and shadows
    substantially better than global thresholding (e.g. Otsu). Converts color
    inputs to grayscale internally without modifying the caller's array.

    Args:
        image: Input grayscale or color image array.
        method: ``"gaussian"`` (default) or ``"mean"``.
        block_size: Odd neighborhood size (>= 3) used to compute local thresholds.
        c: Constant subtracted from the local mean/weighted mean. Higher values
            suppress faint background noise; lower values keep lighter pencil ink.

    Returns:
        A new 2D binary uint8 NumPy array (pixel values 0 or 255).
    """
    _validate_image(image)

    method_key = method.lower()
    if method_key not in SUPPORTED_THRESHOLD_METHODS:
        supported = ", ".join(sorted(SUPPORTED_THRESHOLD_METHODS))
        raise ValueError(
            f"Unsupported threshold method '{method}'. Supported: {supported}"
        )

    if not isinstance(block_size, int) or block_size < 3 or block_size % 2 == 0:
        raise ValueError(
            f"block_size must be an odd integer >= 3, got {block_size!r}."
        )

    gray = to_grayscale(image)
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method_key == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )

    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_method,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def save_image(
    image: np.ndarray,
    output_path: str | Path,
    source_path: Optional[str | Path] = None,
) -> Path:
    """Save an image to disk, creating parent directories and guarding source files.

    Args:
        image: Image array to write.
        output_path: Destination file path.
        source_path: Optional original input path; raises ``ValueError`` if
            ``output_path`` resolves to the same file to prevent overwriting.

    Returns:
        Resolved ``Path`` of the saved image.
    """
    _validate_image(image)

    dest = Path(output_path).resolve()
    if source_path is not None and dest == Path(source_path).resolve():
        raise ValueError(f"Refusing to overwrite original image file: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest), image)
    if not ok:
        raise OSError(f"Failed to write image to: {dest}")
    return dest


def preprocess_with_steps(
    image_path: str | Path,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    """Run the configurable preprocessing pipeline and return intermediate outputs.

    Preserves the original loaded image untouched under the ``"original"`` key.

    Pipeline order (each step optional via ``config``):
        1. Load original image
        2. Aspect-ratio-preserving resize
        3. Grayscale conversion
        4. Edge-preserving denoising
        5. Rotation / skew correction (before binarization to keep ink crisp)
        6. Adaptive thresholding

    Args:
        image_path: Path to the input image file.
        config: Optional :class:`PreprocessConfig`. Uses defaults if omitted.

    Returns:
        Tuple of ``(final_image, steps_dict, applied_skew_angle_deg)``.
    """
    cfg = config if config is not None else PreprocessConfig()
    original = load_image(image_path)

    # Always store an untouched copy of the original image.
    steps: Dict[str, np.ndarray] = {"original": original.copy()}
    current = original.copy()
    applied_angle = 0.0

    if cfg.resize:
        current = resize_image(
            current,
            max_width=cfg.max_width,
            max_height=cfg.max_height,
            upscale=cfg.upscale,
        )
        steps["resized"] = current.copy()

    if cfg.grayscale:
        current = to_grayscale(current)
        steps["grayscale"] = current.copy()

    if cfg.denoise:
        current = denoise_image(
            current,
            method=cfg.denoise_method,
            d=cfg.denoise_d,
            sigma_color=cfg.denoise_sigma_color,
            sigma_space=cfg.denoise_sigma_space,
            ksize=cfg.denoise_ksize,
            h=cfg.denoise_h,
        )
        steps["denoised"] = current.copy()

    if cfg.deskew:
        current, applied_angle = correct_skew(
            current,
            max_angle=cfg.max_skew_angle,
            min_angle=cfg.min_skew_angle,
            coarse_step=cfg.coarse_angle_step,
            fine_step=cfg.fine_angle_step,
        )
        steps["deskewed"] = current.copy()

    if cfg.adaptive_threshold:
        current = apply_adaptive_threshold(
            current,
            method=cfg.threshold_method,
            block_size=cfg.threshold_block_size,
            c=cfg.threshold_c,
        )
        steps["thresholded"] = current.copy()

    return current, steps, applied_angle


def preprocess_image(
    image_path: str | Path,
    config: Optional[PreprocessConfig] = None,
) -> np.ndarray:
    """Load and preprocess a laboratory record image from disk.

    This is the primary entry point for Person 1's preprocessing stage.

    Args:
        image_path: Path to the input photograph/scan of a lab record.
        config: Optional :class:`PreprocessConfig` allowing individual operations
            to be enabled, disabled, or tuned. Defaults are handwriting-safe.

    Returns:
        Processed image as a new NumPy array without modifying the source file.
    """
    processed, _, _ = preprocess_with_steps(image_path, config=config)
    return processed
