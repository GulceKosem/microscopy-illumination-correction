
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

output_dir = Path("results/independent_validation")
output_dir.mkdir(parents=True, exist_ok=True)

channels = {
    "DAPI": "C1",
    "FITC": "C2",
    "Cy3": "C3"
}

SIGMA = 50
BACKGROUND_PERCENTILE = 5
MIN_FIELD = 0.1
EPSILON = 1e-8

development_ids = [
    "0004", "0022", "0030", "0043"
]

calibration_ids = [
    "0001", "0002", "0003",
    "0005", "0006",
    "0011", "0012", "0013",
    "0021",
    "0023", "0024", "0025", "0026",
    "0027", "0028", "0029",
    "0031", "0032", "0033", "0034",
    "0035", "0036", "0037", "0038",
    "0039", "0040", "0041", "0042",
    "0044", "0045", "0046", "0047",
    "0048"
]

all_ids = {f"{i:04d}" for i in range(49)}

validation_ids = sorted(
    all_ids
    - set(calibration_ids)
    - set(development_ids)
)

assert len(validation_ids) == 12
assert not set(validation_ids) & set(calibration_ids)
assert not set(validation_ids) & set(development_ids)

print("Calibration images:", len(calibration_ids))
print("Validation images:", len(validation_ids))
print("Validation IDs:", validation_ids)


# ==========================================
# 2. Load image
# ==========================================

def load_image(category, channel, prefix, image_id):

    filename = (
        f"{prefix}-Cells_1_2_MMStack."
        f"ome{image_id}.tif"
    )

    path = (
        dataset_path
        / category
        / channel
        / filename
    )

    image = tifffile.imread(path).astype(np.float64)

    if image.ndim != 2:
        raise ValueError(f"Expected 2D image: {path}")

    if not np.isfinite(image).all():
        raise ValueError(f"Invalid pixels: {path}")

    return image


# ==========================================
# 3. Background subtraction
# ==========================================

def subtract_background(image):

    background = np.percentile(
        image,
        BACKGROUND_PERCENTILE
    )

    return np.maximum(image - background, 0)


# ==========================================
# 4. Normalize illumination field
# ==========================================

def normalize_field(field):

    mean_value = field.mean()

    if mean_value <= EPSILON:
        raise ValueError("Invalid illumination field")

    return field / mean_value


# ==========================================
# 5. Multi-image Gaussian estimation
# ==========================================

def estimate_illumination(images):

    normalized_images = [
        normalize_field(image)
        for image in images
    ]

    average_image = np.mean(
        np.stack(normalized_images, axis=0),
        axis=0
    )

    field = cv2.GaussianBlur(
        average_image,
        (0, 0),
        sigmaX=SIGMA,
        sigmaY=SIGMA
    )

    return normalize_field(field)


# ==========================================
# 6. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    normalized = normalize_field(field)

    safe_field = np.maximum(
        normalized,
        MIN_FIELD
    )

    return image / safe_field


# ==========================================
# 7. Process each channel
# ==========================================

for channel, prefix in channels.items():

    print(f"\nProcessing channel: {channel}")

    channel_output = output_dir / channel
    channel_output.mkdir(exist_ok=True)

    # Estimate fields using calibration images only

    calibration_images = [
        load_image(
            "Uncorrected",
            channel,
            prefix,
            image_id
        )
        for image_id in calibration_ids
    ]

    shape = calibration_images[0].shape

    if any(img.shape != shape for img in calibration_images):
        raise ValueError("Calibration image sizes differ")

    standard_field = estimate_illumination(
        calibration_images
    )

    background_calibration = [
        subtract_background(image)
        for image in calibration_images
    ]

    combined_field = estimate_illumination(
        background_calibration
    )

    # Save the illumination maps

    tifffile.imwrite(
        channel_output / "standard_field.tif",
        standard_field.astype(np.float32)
    )

    tifffile.imwrite(
        channel_output / "combined_field.tif",
        combined_field.astype(np.float32)
    )

    # ======================================
    # 8. Validate in groups of four images
    # ======================================

    for start in range(0, len(validation_ids), 4):

        batch_ids = validation_ids[start:start + 4]

        fig, axes = plt.subplots(
            len(batch_ids),
            5,
            figsize=(20, 4 * len(batch_ids)),
            squeeze=False,
            constrained_layout=True
        )

        for row, image_id in enumerate(batch_ids):

            original = load_image(
                "Uncorrected",
                channel,
                prefix,
                image_id
            )

            reference = load_image(
                "Corrected",
                channel,
                prefix,
                image_id
            )

            if original.shape != shape or reference.shape != shape:
                raise ValueError(
                    f"Incompatible image: {channel} {image_id}"
                )

            # Method 1: Background only

            background_only = subtract_background(
                original
            )

            # Method 2: Multi-image Gaussian only

            gaussian_only = flat_field_correction(
                original,
                standard_field
            )

            # Method 3: Combined method

            combined = flat_field_correction(
                background_only,
                combined_field
            )

            images = [
                original,
                background_only,
                gaussian_only,
                combined,
                reference
            ]

            titles = [
                f"Uncorrected {image_id}",
                "Background Only",
                "Multi-Image Gaussian",
                "Combined Method",
                "Dataset Corrected"
            ]

            # Same intensity scale for all methods

            display_vmax = max(
                np.percentile(original, 99.5),
                np.percentile(reference, 99.5),
                EPSILON
            )

            for col, (image, title) in enumerate(
                zip(images, titles)
            ):

                axes[row, col].imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=display_vmax
                )

                axes[row, col].set_title(
                    title,
                    fontsize=11
                )

                axes[row, col].axis("off")

            # Save results as float32 TIFF images

            outputs = {
                "background_only": background_only,
                "gaussian_only": gaussian_only,
                "combined": combined
            }

            for method, result in outputs.items():

                tifffile.imwrite(
                    channel_output
                    / f"{image_id}_{method}.tif",
                    result.astype(np.float32)
                )

            print(f"Completed: {channel} {image_id}")

        batch_number = start // 4 + 1

        fig.suptitle(
            f"{channel} - Independent Validation "
            f"- Group {batch_number}",
            fontsize=20
        )

        output_path = (
            channel_output
            / f"{channel}_validation_{batch_number}.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_path)


print("\nAll independent validation experiments completed.")
