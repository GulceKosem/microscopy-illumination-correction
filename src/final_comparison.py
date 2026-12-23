
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

previous_results = Path("results/real_correction")

output_dir = Path("results/final_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

channels = {
    "DAPI": "C1",
    "FITC": "C2",
    "Cy3": "C3"
}

image_ids = ["0004", "0022", "0030", "0043"]

BACKGROUND_PERCENTILE = 5
EPSILON = 1e-8


# ==========================================
# 2. Load image
# ==========================================

def load_image(path):

    if not path.exists():
        raise FileNotFoundError(path)

    image = tifffile.imread(path).astype(
        np.float64
    )

    if image.ndim != 2:
        raise ValueError(f"Expected 2D image: {path}")

    if not np.isfinite(image).all():
        raise ValueError(f"Invalid image: {path}")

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

    return corrected, background


# ==========================================
# 4. Compare correction methods
# ==========================================

for channel, prefix in channels.items():

    print(f"\nProcessing channel: {channel}")

    channel_output = output_dir / channel
    channel_output.mkdir(exist_ok=True)

    fig, axes = plt.subplots(
        len(image_ids),
        5,
        figsize=(20, 16),
        constrained_layout=True
    )

    for row, image_id in enumerate(image_ids):

        filename = (
            f"{prefix}-Cells_1_2_MMStack."
            f"ome{image_id}.tif"
        )

        # Original uncorrected image
        original = load_image(
            dataset_path
            / "Uncorrected"
            / channel
            / filename
        )

        # Dataset reference image
        reference = load_image(
            dataset_path
            / "Corrected"
            / channel
            / filename
        )

        # Method 1: Background subtraction only
        background_only, background_value = (
            subtract_background(original)
        )

        # Method 2: Multi-image Gaussian only
        gaussian_only = load_image(
            previous_results
            / channel
            / f"{image_id}_standard.tif"
        )

        # Method 3: Combined correction
        combined = load_image(
            previous_results
            / channel
            / f"{image_id}_background.tif"
        )

        images = [
            original,
            background_only,
            gaussian_only,
            combined,
            reference
        ]

        if any(
            image.shape != original.shape
            for image in images
        ):
            raise ValueError(
                f"Incompatible image shapes: "
                f"{channel} {image_id}"
            )

        titles = [
            f"Uncorrected {image_id}",
            "Background Only",
            "Multi-Image Gaussian",
            "Combined Method",
            "Dataset Corrected"
        ]

        # Use the same intensity scale
        # for all methods in each row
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
                fontsize=12
            )

            axes[row, col].axis("off")

        # Save background-only result
        tifffile.imwrite(
            channel_output
            / f"{image_id}_background_only.tif",
            background_only.astype(np.float32)
        )

        print(
            f"\nImage: {image_id} | "
            f"Estimated background: "
            f"{background_value:.2f}"
        )

        for title, image in zip(titles, images):

            print(
                f"{title:25s} | "
                f"Mean: {image.mean():.2f} | "
                f"Median: {np.median(image):.2f}"
            )

    fig.suptitle(
        f"{channel} - Final Correction Method Comparison",
        fontsize=20
    )

    output_path = (
        channel_output
        / f"{channel}_final_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", output_path)


print("\nAll final comparisons completed.")
