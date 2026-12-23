"""Channel-specific correction for the held-out dataset and uploaded images."""
from pathlib import Path
import numpy as np
from . import final_pipeline as pipeline
from .distortion_detection import detect, METHODS

HYBRID = Path("results/hybrid_correction")
IDS = (4, 14, 15, 16, 17, 22, 30, 43)
assert set(IDS).isdisjoint(pipeline.CALIBRATION_IDS)


def sample(channel, index, category="Uncorrected"):
    return pipeline.load_image(pipeline.dataset_image_path(channel, index, category))


def calibration_match(image, channel):
    """Recognize renamed calibration images by exact pixel equality."""
    for index in pipeline.CALIBRATION_IDS:
        path = pipeline.dataset_image_path(channel, index, "Uncorrected")
        if path.exists() and np.array_equal(image, pipeline.load_image(path)):
            return path
    return None


def field(channel, method, shape):
    """Use matching saved fields for the fixed 33-image calibration set."""
    name = "standard" if method == "none" and channel == "Cy3" else method
    root = HYBRID if channel == "Cy3" else Path("results/final_evaluation")
    path = root / f"{channel}_{name}_field.tif"
    if path.exists():
        result = pipeline.load_image(path)
        if result.shape != shape:
            raise ValueError("Calibration field dimensions do not match")
        return result
    return pipeline.estimate_field(channel, method, Path("."), shape)


class CalibrationError(ValueError):
    """The calibrated dataset field could not be loaded or estimated."""


def flatten(image, channel, method):
    try:
        illumination = field(channel, method, image.shape)
    except (ValueError, OSError, RuntimeError) as exc:
        raise CalibrationError(f"{channel} / {method}. {exc}") from exc
    return image / np.maximum(illumination, pipeline.MIN_FIELD)


def correct(image, channel, manual=None, *, uploaded=False):
    """Compute the selected hybrid on pixels, never select by filename."""
    if image.shape != (512, 512) or not np.isfinite(image).all():
        raise ValueError("Expected a finite 512 × 512 grayscale image")
    info = detect(image)
    method = manual or info["method"]
    if method not in METHODS.values():
        raise ValueError("Unknown method")
    if manual:
        info.update(method=manual, reason=f"Manual override ({manual}). Detection rule "+info["reason"])
    base = pipeline.correct_background(image.astype(float), method)
    match = calibration_match(image, channel) if uploaded else None
    if match is not None:
        illumination = pipeline.estimate_field(channel, method, match, image.shape)
        info["reason"] += " · Matching calibration image excluded."
        return base / np.maximum(illumination, pipeline.MIN_FIELD), info
    return flatten(base, channel, method), info


def general(image, manual=None, gaussian=False):
    """Correct one grayscale frame without reading any calibration files."""
    from .gaussian_method import estimate_gaussian
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 64 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D image at least 64 pixels on each side.")
    info = detect(image)
    method = manual or info["method"]
    if method not in METHODS.values():
        raise ValueError("Unknown correction method.")
    info["method"] = method
    if manual:
        info["reason"] = f"Manual override ({manual}). Detection rule " + info["reason"]
    result = pipeline.correct_background(image, method)
    if gaussian and result.mean() > 0:
        estimate = estimate_gaussian(result, sigma=pipeline.SIGMA).astype(float)
        if estimate.mean() <= 0 or not np.isfinite(estimate).all():
            raise ValueError("Cannot estimate a stable field at this intensity scale.")
        result /= np.maximum(estimate / estimate.mean(), pipeline.MIN_FIELD)
    return result, info
