
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

output_dir = Path("results/paired_preview")
output_dir.mkdir(parents=True, exist_ok=True)

channels = {
    "DAPI": "C1",
    "FITC": "C2",
    "Cy3": "C3"
}

image_ids = ["0004", "0022", "0030", "0043"]


# ==========================================
# 2. Compare corrected and uncorrected images
# ==========================================

for channel, prefix in channels.items():

    print(f"\nProcessing channel: {channel}")

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 8),
        constrained_layout=True
    )

    for col, image_id in enumerate(image_ids):

        filename = (
            f"{prefix}-Cells_1_2_MMStack."
            f"ome{image_id}.tif"
        )

        uncorrected_path = (
            dataset_path
            / "Uncorrected"
            / channel
            / filename
        )

        corrected_path = (
            dataset_path
            / "Corrected"
            / channel
            / filename
        )

        # Check file existence
        if not uncorrected_path.exists():
            raise FileNotFoundError(uncorrected_path)

        if not corrected_path.exists():
            raise FileNotFoundError(corrected_path)

        # Load images
        uncorrected = tifffile.imread(
            uncorrected_path
        ).astype(np.float64)

        corrected = tifffile.imread(
            corrected_path
        ).astype(np.float64)

        # Check image dimensions
        if (
            uncorrected.ndim != 2
            or corrected.ndim != 2
            or uncorrected.shape != corrected.shape
        ):
            raise ValueError(
                f"Incompatible image pair: {filename}"
            )

        print(
            f"{channel} | Image {image_id} | "
            f"Shape: {uncorrected.shape}"
        )

        # Common visualization scale
        vmax = max(
            np.percentile(uncorrected, 99.5),
            np.percentile(corrected, 99.5),
            1e-8
        )

        # Uncorrected image
        axes[0, col].imshow(
            uncorrected,
            cmap="gray",
            vmin=0,
            vmax=vmax
        )

        axes[0, col].set_title(
            f"Uncorrected {image_id}"
        )

        # Dataset corrected image
        axes[1, col].imshow(
            corrected,
            cmap="gray",
            vmin=0,
            vmax=vmax
        )

        axes[1, col].set_title(
            f"Dataset Corrected {image_id}"
        )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"{channel} - Paired Image Comparison",
        fontsize=18
    )

    # Save comparison
    output_path = output_dir / (
        f"{channel}_paired_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


print("\nAll paired comparisons completed.")
