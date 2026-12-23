
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt

from skimage.restoration import (
    rolling_ball,
    ellipsoid_kernel
)


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path("dataset/Cell_culture")

previous_results = Path(
    "results/spatial_background"
)

output_dir = Path("results/rolling_ball")
output_dir.mkdir(parents=True, exist_ok=True)

CHANNEL = "Cy3"
PREFIX = "C3"

RADII = [40, 60, 80]
KERNEL_INTENSITY = 600
DOWNSAMPLE = 2

BACKGROUND_PERCENTILE = 5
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
# 2. Load images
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


def load_dataset_image(category, image_id):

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

    return load_image(path)


# ==========================================
# 3. Global background correction
# ==========================================

def global_background_correction(image):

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
# 4. Rolling Ball correction
# ==========================================

def rolling_ball_correction(image, radius):

    height, width = image.shape

    # Downsample image for computational efficiency

    small_image = cv2.resize(
        image,
        (
            width // DOWNSAMPLE,
            height // DOWNSAMPLE
        ),
        interpolation=cv2.INTER_AREA
    )

    scaled_radius = radius / DOWNSAMPLE

    # Create ellipsoid kernel

    kernel = ellipsoid_kernel(
        (
            int(2 * scaled_radius),
            int(2 * scaled_radius)
        ),
        KERNEL_INTENSITY
    )

    # Estimate spatial background

    small_background = rolling_ball(
        small_image,
        kernel=kernel
    )

    # Restore original image dimensions

    background = cv2.resize(
        small_background,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    # Subtract estimated background

    corrected = np.maximum(
        image - background,
        0
    )

    return corrected, background


# ==========================================
# 5. Prepare comparison figures
# ==========================================

fig, axes = plt.subplots(
    len(image_ids),
    7,
    figsize=(24, 4 * len(image_ids)),
    constrained_layout=True
)

map_fig, map_axes = plt.subplots(
    len(image_ids),
    4,
    figsize=(16, 4 * len(image_ids)),
    constrained_layout=True
)


# ==========================================
# 6. Process images
# ==========================================

for row, image_id in enumerate(image_ids):

    print(f"\nProcessing Cy3: {image_id}")

    original = load_dataset_image(
        "Uncorrected",
        image_id
    )

    reference = load_dataset_image(
        "Corrected",
        image_id
    )

    # Global background subtraction

    global_corrected = global_background_correction(
        original
    )

    # Load previous row-based correction results

    row_corrected = load_image(
        previous_results
        / f"{image_id}_row_corrected.tif"
    )

    row_background = load_image(
        previous_results
        / f"{image_id}_background_map.tif"
    )

    if any(
        image.shape != original.shape
        for image in [
            reference,
            row_corrected,
            row_background
        ]
    ):
        raise ValueError(
            f"Incompatible image shapes: {image_id}"
        )

    rolling_results = []
    background_maps = []

    # Test different Rolling Ball radii

    for radius in RADII:

        print(
            f"Rolling Ball radius: {radius}",
            flush=True
        )

        corrected, background = (
            rolling_ball_correction(
                original,
                radius
            )
        )

        rolling_results.append(corrected)
        background_maps.append(background)

        # Save corrected TIFF

        tifffile.imwrite(
            output_dir
            / f"{image_id}_rolling_{radius}.tif",
            corrected.astype(np.float32)
        )

        # Save estimated background TIFF

        tifffile.imwrite(
            output_dir
            / f"{image_id}_background_{radius}.tif",
            background.astype(np.float32)
        )

        print(
            "Background range:",
            f"{background.min():.2f}",
            "-",
            f"{background.max():.2f}"
        )

        print(
            "Zero pixel percentage:",
            f"{100 * np.mean(corrected == 0):.2f}%"
        )

    # ======================================
    # 7. Compare corrected images
    # ======================================

    images = [
        original,
        global_corrected,
        row_corrected,
        *rolling_results,
        reference
    ]

    titles = [
        f"Uncorrected {image_id}",
        "Global Background",
        "Row-Based Correction",
        "Rolling Ball R=40",
        "Rolling Ball R=60",
        "Rolling Ball R=80",
        "Dataset Corrected"
    ]

    # Common intensity scale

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

    # ======================================
    # 8. Compare background maps
    # ======================================

    maps = [
        row_background,
        *background_maps
    ]

    map_titles = [
        f"Row-Based {image_id}",
        "Rolling Ball R=40",
        "Rolling Ball R=60",
        "Rolling Ball R=80"
    ]

    map_vmin = min(
        background.min()
        for background in maps
    )

    map_vmax = max(
        max(
            background.max()
            for background in maps
        ),
        map_vmin + EPSILON
    )

    for col, (background, title) in enumerate(
        zip(maps, map_titles)
    ):

        map_axes[row, col].imshow(
            background,
            cmap="gray",
            vmin=map_vmin,
            vmax=map_vmax
        )

        map_axes[row, col].set_title(
            title,
            fontsize=11
        )

        map_axes[row, col].axis("off")

    print(f"Completed: {image_id}")


# ==========================================
# 9. Save comparison figures
# ==========================================

fig.suptitle(
    "Cy3 - Rolling Ball Background Correction",
    fontsize=22
)

fig.savefig(
    output_dir / "rolling_ball_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

map_fig.suptitle(
    "Cy3 - Background Estimation Comparison",
    fontsize=22
)

map_fig.savefig(
    output_dir / "background_maps_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(map_fig)

print("\nRolling Ball experiments completed.")
print("Results saved to:", output_dir)
