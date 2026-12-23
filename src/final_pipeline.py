
from pathlib import Path
import argparse

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt

from skimage.restoration import (
    rolling_ball,
    ellipsoid_kernel
)


# ==========================================
# Configuration
# ==========================================

DATASET = Path("dataset/Cell_culture")

CHANNELS = {
    "DAPI": "C1",
    "FITC": "C2",
    "Cy3": "C3"
}

SIGMA = 50
ROW_SIGMA = 8
RADIUS = 60

BACKGROUND_PERCENTILE = 5
KERNEL_INTENSITY = 600
DOWNSAMPLE = 2

MIN_FIELD = 0.1
EPSILON = 1e-8

CALIBRATION_IDS = [
    1, 2, 3, 5, 6,
    11, 12, 13, 21,
    *range(23, 30),
    *range(31, 43),
    *range(44, 49)
]


# ==========================================
# Image loading
# ==========================================

def dataset_image_path(channel, image_id, category):

    prefix = CHANNELS[channel]

    folder = DATASET / category / channel

    # Handle original FITC directory typo.
    if channel == "FITC" and not folder.exists():
        alternative = DATASET / category / "FTIC"

        if alternative.exists():
            folder = alternative

    filename = (
        f"{prefix}-Cells_1_2_MMStack."
        f"ome{image_id:04d}.tif"
    )

    return folder / filename


def load_image(path):

    image = tifffile.imread(path).astype(np.float64)

    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image")

    if not np.isfinite(image).all():
        raise ValueError("Invalid pixel values")

    return image


# ==========================================
# Global background correction
# ==========================================

def global_correction(image):
    return np.maximum(image - global_background(image), 0)


def global_background(image):

    background = np.percentile(
        image,
        BACKGROUND_PERCENTILE
    )

    return background


# ==========================================
# Row-based background correction
# ==========================================

def row_correction(image):
    return np.maximum(image - row_background(image), 0)


def row_background(image):

    profile = np.percentile(
        image,
        BACKGROUND_PERCENTILE,
        axis=1
    )

    kernel_height = 2 * int(3 * ROW_SIGMA) + 1

    profile = cv2.GaussianBlur(
        profile.reshape(-1, 1),
        (1, kernel_height),
        sigmaX=ROW_SIGMA,
        sigmaY=ROW_SIGMA,
        borderType=cv2.BORDER_REFLECT_101
    ).ravel()

    background = np.repeat(
        profile[:, None],
        image.shape[1],
        axis=1
    )

    return background


# ==========================================
# Rolling Ball correction
# ==========================================

def rolling_correction(image):
    return np.maximum(image - rolling_background(image), 0)


def rolling_background(image):

    height, width = image.shape

    small = cv2.resize(
        image,
        (
            max(1, width // DOWNSAMPLE),
            max(1, height // DOWNSAMPLE)
        ),
        interpolation=cv2.INTER_AREA
    )

    scaled_radius = RADIUS / DOWNSAMPLE

    kernel = ellipsoid_kernel(
        (
            int(2 * scaled_radius),
            int(2 * scaled_radius)
        ),
        KERNEL_INTENSITY
    )

    small_background = rolling_ball(
        small,
        kernel=kernel
    )

    background = cv2.resize(
        small_background,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    return background


# ==========================================
# Background method selection
# ==========================================

def correct_background(image, method):

    if method == "global":
        return global_correction(image)

    if method == "row":
        return row_correction(image)

    if method == "rolling":
        return rolling_correction(image)

    if method == "none":
        return image.copy()

    raise ValueError("Unknown correction method")


# ==========================================
# Multi-image Gaussian estimation
# ==========================================

def estimate_field(channel, method, input_path, shape):

    normalized_images = []

    for image_id in CALIBRATION_IDS:

        path = dataset_image_path(
            channel,
            image_id,
            "Uncorrected"
        )

        # Prevent the target image from being used
        # in its own illumination estimation.
        if path.resolve() == input_path.resolve():
            continue

        image = load_image(path)

        if image.shape != shape:
            raise ValueError("Calibration image shape mismatch")

        image = correct_background(image, method)

        mean = np.mean(image)

        if mean <= EPSILON:
            raise ValueError("Invalid calibration image")

        normalized_images.append(image / mean)

    if not normalized_images:
        raise ValueError("No calibration images available")

    print(
        f"Calibration images: {len(normalized_images)}"
    )

    average = np.mean(
        np.stack(normalized_images),
        axis=0
    )

    field = cv2.GaussianBlur(
        average,
        (0, 0),
        sigmaX=SIGMA,
        sigmaY=SIGMA
    )

    mean = np.mean(field)

    if mean <= EPSILON:
        raise ValueError("Invalid illumination field")

    return field / mean


# ==========================================
# Main program
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Microscopy Illumination Correction"
    )

    parser.add_argument(
        "--channel",
        choices=["DAPI", "FITC", "Cy3"],
        required=True
    )

    source = parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument("--image-id", type=int)
    source.add_argument("--input", type=Path)

    parser.add_argument(
        "--method",
        choices=["global", "row", "rolling", "none"],
        default="global"
    )

    parser.add_argument(
        "--gaussian",
        action="store_true"
    )

    args = parser.parse_args()

    output = (
        Path("results/final_pipeline")
        / args.channel
    )

    output.mkdir(parents=True, exist_ok=True)

    # Load input image.
    if args.input is not None:

        input_path = args.input

    else:

        input_path = dataset_image_path(
            args.channel,
            args.image_id,
            "Uncorrected"
        )

    original = load_image(input_path)

    print("Channel:", args.channel)
    print("Background method:", args.method)
    print("Gaussian correction:", args.gaussian)

    # Step 1: Background correction.
    corrected = correct_background(
        original,
        args.method
    )

    background_corrected = corrected.copy()

    # Step 2: Optional flat-field correction.
    if args.gaussian:

        print("Estimating illumination field...")

        field = estimate_field(
            args.channel,
            args.method,
            input_path,
            original.shape
        )

        corrected = corrected / np.maximum(
            field,
            MIN_FIELD
        )

    if not np.isfinite(corrected).all():
        raise ValueError("Invalid correction result")

    # Save corrected image.
    method_name = args.method

    if args.gaussian:
        method_name += "_gaussian"

    output_name = (
        f"{input_path.stem}_{method_name}"
    )

    output_path = output / f"{output_name}.tif"

    tifffile.imwrite(
        output_path,
        corrected.astype(np.float32)
    )

    # ======================================
    # Visual comparison
    # ======================================

    images = [original]
    titles = ["Original"]

    if args.gaussian:

        images.append(background_corrected)
        titles.append("Background Corrected")

    images.append(corrected)
    titles.append("Final Correction")

    # Add dataset reference when available.
    if args.image_id is not None:

        reference_path = dataset_image_path(
            args.channel,
            args.image_id,
            "Corrected"
        )

        if reference_path.exists():

            reference = load_image(reference_path)

            if reference.shape == original.shape:
                images.append(reference)
                titles.append("Dataset Corrected")

    vmax = max(
        max(np.percentile(im, 99.5) for im in images),
        EPSILON
    )

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(5 * len(images), 5),
        constrained_layout=True
    )

    for ax, image, title in zip(
        axes, images, titles
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=vmax
        )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{args.channel} - {method_name}"
    )

    fig.savefig(
        output / f"{output_name}_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nCorrection completed.")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
