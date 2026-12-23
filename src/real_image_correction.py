
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

output_dir = Path("results/real_correction")
output_dir.mkdir(parents=True, exist_ok=True)

channels = {
    "DAPI": "C1",
    "FITC": "C2",
    "Cy3": "C3"
}

SIGMA = 50
MIN_FIELD = 0.1
BACKGROUND_PERCENTILE = 5
EPSILON = 1e-8

test_ids = ["0004", "0022", "0030", "0043"]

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

assert not set(test_ids) & set(calibration_ids)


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

    image = tifffile.imread(path).astype(
        np.float64
    )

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

    corrected = np.maximum(
        image - background,
        0
    )

    return corrected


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
# 7. Process each fluorescence channel
# ==========================================

for channel, prefix in channels.items():

    print(f"\nProcessing channel: {channel}")

    channel_output = output_dir / channel
    channel_output.mkdir(exist_ok=True)

    # Only uncorrected images are used
    # for illumination estimation.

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

    if any(
        image.shape != shape
        for image in calibration_images
    ):
        raise ValueError("Image sizes differ")

    background_removed_images = [
        subtract_background(image)
        for image in calibration_images
    ]

    # Method 1: Multi-image Gaussian
    standard_field = estimate_illumination(
        calibration_images
    )

    # Method 2: Background + Multi-image Gaussian
    background_field = estimate_illumination(
        background_removed_images
    )

    # ======================================
    # 8. Check field consistency
    # ======================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 8),
        constrained_layout=True
    )

    for row, (images, full_field) in enumerate([
        (calibration_images, standard_field),
        (background_removed_images, background_field)
    ]):

        field_a = estimate_illumination(
            images[::2]
        )

        field_b = estimate_illumination(
            images[1::2]
        )

        fields = [
            full_field,
            field_a,
            field_b
        ]

        titles = [
            "All calibration images",
            "Calibration group A",
            "Calibration group B"
        ]

        vmin = min(f.min() for f in fields)
        vmax = max(f.max() for f in fields)

        for col, (field, title) in enumerate(
            zip(fields, titles)
        ):

            axes[row, col].imshow(
                field,
                cmap="gray",
                vmin=vmin,
                vmax=max(vmax, vmin + EPSILON)
            )

            axes[row, col].set_title(title)
            axes[row, col].axis("off")

        axes[row, 0].set_title(
            ("Standard" if row == 0 else "Background removed")
            + "\nAll calibration images"
        )

    fig.suptitle(f"{channel} - Field Consistency")

    fig.savefig(
        channel_output / "field_consistency.png",
        dpi=200
    )

    plt.close(fig)

    # ======================================
    # 9. Evaluate real uncorrected images
    # ======================================

    fig, axes = plt.subplots(
        len(test_ids), 4,
        figsize=(16, 16),
        constrained_layout=True
    )

    for row, image_id in enumerate(test_ids):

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
                f"Incompatible image pair: {image_id}"
            )

        # Standard multi-image correction
        standard_corrected = flat_field_correction(
            original,
            standard_field
        )

        # Background subtraction + correction
        background_removed = subtract_background(
            original
        )

        background_corrected = flat_field_correction(
            background_removed,
            background_field
        )

        images = [
            original,
            standard_corrected,
            background_corrected,
            reference
        ]

        titles = [
            f"Uncorrected {image_id}",
            "Multi-Image Gaussian",
            "Background + Multi-Image",
            "Dataset Corrected"
        ]

        # Common visualization scale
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

            axes[row, col].set_title(title)
            axes[row, col].axis("off")

        # Save corrected images without
        # modifying the original TIFF files.

        tifffile.imwrite(
            channel_output / f"{image_id}_standard.tif",
            standard_corrected.astype(np.float32)
        )

        tifffile.imwrite(
            channel_output / f"{image_id}_background.tif",
            background_corrected.astype(np.float32)
        )

        print(f"Completed: {channel} {image_id}")

    fig.suptitle(
        f"{channel} - Real Illumination Correction "
        f"- Sigma {SIGMA}",
        fontsize=20
    )

    output_path = (
        channel_output
        / f"{channel}_real_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


print("\nAll real image experiments completed.")
