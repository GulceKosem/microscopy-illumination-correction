
from pathlib import Path

import numpy as np
import cv2
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

output_dir = Path("results/spatial_background")
output_dir.mkdir(parents=True, exist_ok=True)

CHANNEL = "Cy3"
PREFIX = "C3"

BACKGROUND_PERCENTILE = 5
ROW_SIGMA = 8
EPSILON = 1e-8

image_ids = [
    "0004",
    "0022",
    "0014",
    "0015",
    "0016",
    "0017"
]


# ==========================================
# 2. Load microscopy images
# ==========================================

def load_image(category, image_id):

    filename = (
        f"{PREFIX}-Cells_1_2_MMStack."
        f"ome{image_id}.tif"
    )

    path = (
        dataset_path
        / category
        / CHANNEL
        / filename
    )

    image = tifffile.imread(path).astype(
        np.float64
    )

    if image.ndim != 2:
        raise ValueError(f"Expected 2D image: {path}")

    if not np.isfinite(image).all():
        raise ValueError(f"Invalid image: {path}")

    return image


# ==========================================
# 3. Global background subtraction
# ==========================================

def global_background_subtraction(image):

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
# 4. Row-based background estimation
# ==========================================

def estimate_row_background(image):

    # Estimate background for each row
    row_background = np.percentile(
        image,
        BACKGROUND_PERCENTILE,
        axis=1
    )

    # Convert profile to column vector
    profile = row_background.reshape(-1, 1)

    # Smooth the background profile
    kernel_height = 2 * int(
        3 * ROW_SIGMA
    ) + 1

    smoothed_profile = cv2.GaussianBlur(
        profile,
        (1, kernel_height),
        sigmaX=ROW_SIGMA,
        sigmaY=ROW_SIGMA,
        borderType=cv2.BORDER_REFLECT_101
    ).ravel()

    # Generate 2D background map
    background_map = np.repeat(
        smoothed_profile[:, np.newaxis],
        image.shape[1],
        axis=1
    )

    return (
        background_map,
        row_background,
        smoothed_profile
    )


# ==========================================
# 5. Row-based background correction
# ==========================================

def row_background_subtraction(image):

    background_map, raw_profile, smooth_profile = (
        estimate_row_background(image)
    )

    corrected = np.maximum(
        image - background_map,
        0
    )

    return (
        corrected,
        background_map,
        raw_profile,
        smooth_profile
    )


# ==========================================
# 6. Compare correction methods
# ==========================================

fig, axes = plt.subplots(
    len(image_ids),
    5,
    figsize=(20, 4 * len(image_ids)),
    constrained_layout=True
)

for row, image_id in enumerate(image_ids):

    print(f"\nProcessing Cy3: {image_id}")

    original = load_image(
        "Uncorrected",
        image_id
    )

    reference = load_image(
        "Corrected",
        image_id
    )

    if original.shape != reference.shape:
        raise ValueError(
            f"Incompatible pair: {image_id}"
        )

    # Global background correction
    global_corrected, global_value = (
        global_background_subtraction(original)
    )

    # Spatial background correction
    (
        row_corrected,
        background_map,
        raw_profile,
        smooth_profile
    ) = row_background_subtraction(original)

    images = [
        original,
        global_corrected,
        background_map,
        row_corrected,
        reference
    ]

    titles = [
        f"Uncorrected {image_id}",
        "Global Background",
        "Estimated Row Background",
        "Row-Based Correction",
        "Dataset Corrected"
    ]

    # Shared display scale for image comparisons
    display_vmax = max(
        np.percentile(original, 99.5),
        np.percentile(reference, 99.5),
        EPSILON
    )

    for col, (image, title) in enumerate(
        zip(images, titles)
    ):

        if col == 2:

            # Background map uses its own display scale
            vmin = background_map.min()
            vmax = max(
                background_map.max(),
                vmin + EPSILON
            )

        else:

            vmin = 0
            vmax = display_vmax

        axes[row, col].imshow(
            image,
            cmap="gray",
            vmin=vmin,
            vmax=vmax
        )

        axes[row, col].set_title(
            title,
            fontsize=12
        )

        axes[row, col].axis("off")

    # Save corrected image
    tifffile.imwrite(
        output_dir / f"{image_id}_row_corrected.tif",
        row_corrected.astype(np.float32)
    )

    # Save estimated background map
    tifffile.imwrite(
        output_dir / f"{image_id}_background_map.tif",
        background_map.astype(np.float32)
    )

    # ======================================
    # 7. Plot background profiles
    # ======================================

    profile_fig, ax = plt.subplots(
        figsize=(10, 5),
        constrained_layout=True
    )

    ax.plot(
        raw_profile,
        label="Raw Row Background",
        alpha=0.5
    )

    ax.plot(
        smooth_profile,
        label="Smoothed Row Background",
        linewidth=2
    )

    ax.axhline(
        global_value,
        linestyle="--",
        label="Global Background"
    )

    ax.set_title(
        f"Cy3 {image_id} - Background Profile"
    )

    ax.set_xlabel("Row Index")
    ax.set_ylabel("Pixel Intensity")
    ax.legend()
    ax.grid(alpha=0.2)

    profile_fig.savefig(
        output_dir / f"{image_id}_profile.png",
        dpi=200
    )

    plt.close(profile_fig)

    print(f"Global background: {global_value:.2f}")

    print(
        "Row background range:",
        f"{background_map.min():.2f}",
        "-",
        f"{background_map.max():.2f}"
    )

    print(
        "Zero pixel percentage:",
        f"{100 * np.mean(row_corrected == 0):.2f}%"
    )

    print(f"Completed: {image_id}")


# ==========================================
# 8. Save final comparison
# ==========================================

fig.suptitle(
    "Cy3 - Spatial Background Correction",
    fontsize=22
)

output_path = (
    output_dir
    / "spatial_background_comparison.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nSpatial background correction completed.")
print("Saved:", output_path)