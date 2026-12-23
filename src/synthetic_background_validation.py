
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

DATASET = Path(
    "dataset/Cell_culture/Corrected/Cy3"
)

OUTPUT = Path(
    "results/synthetic_background_validation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_IDS = ["0004", "0022", "0030", "0043"]

PERCENTILE = 5
ROW_SIGMA = 8
RADIUS = 60
KERNEL_INTENSITY = 600
DOWNSAMPLE = 2
EPSILON = 1e-8


# ==========================================
# 2. Load reference image
# ==========================================

def load_image(image_id):

    path = DATASET / (
        f"C3-Cells_1_2_MMStack.ome{image_id}.tif"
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
# 3. Generate synthetic additive backgrounds
# ==========================================

def generate_backgrounds(shape):

    height, width = shape

    y, x = np.mgrid[
        0:1:complex(height),
        0:1:complex(width)
    ]

    constant = np.full(shape, 150.0)

    horizontal = 150 + 600 * np.exp(
        -((y - 0.45) ** 2) / (2 * 0.08 ** 2)
    )

    local = 150 + 600 * np.exp(
        -(
            (x - 0.65) ** 2
            + (y - 0.35) ** 2
        ) / (2 * 0.15 ** 2)
    )

    return {
        "No Added Distortion": np.zeros(shape),
        "Constant": constant,
        "Horizontal Band": horizontal,
        "Local Background": local
    }


# ==========================================
# 4. Global background estimation
# ==========================================

def global_background(image):

    value = np.percentile(
        image, PERCENTILE
    )

    return np.full(image.shape, value)


# ==========================================
# 5. Row-based background estimation
# ==========================================

def row_background(image):

    profile = np.percentile(
        image,
        PERCENTILE,
        axis=1
    ).reshape(-1, 1)

    kernel_height = (
        2 * int(3 * ROW_SIGMA) + 1
    )

    smoothed = cv2.GaussianBlur(
        profile,
        (1, kernel_height),
        sigmaX=ROW_SIGMA,
        sigmaY=ROW_SIGMA,
        borderType=cv2.BORDER_REFLECT_101
    )

    return np.repeat(
        smoothed,
        image.shape[1],
        axis=1
    )


# ==========================================
# 6. Rolling Ball background estimation
# ==========================================

def rolling_background(image):

    height, width = image.shape

    small_image = cv2.resize(
        image,
        (
            width // DOWNSAMPLE,
            height // DOWNSAMPLE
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
        small_image,
        kernel=kernel
    )

    return cv2.resize(
        small_background,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )


# ==========================================
# 7. Background subtraction
# ==========================================

def correct_background(image, background):

    return np.maximum(
        image - background,
        0
    )


methods = {
    "Global": global_background,
    "Row-Based": row_background,
    "Rolling Ball": rolling_background
}


# ==========================================
# 8. Run experiments
# ==========================================

if __name__ == "__main__":
    for image_id in IMAGE_IDS:

        print(f"\nProcessing Cy3: {image_id}", flush=True)

        original = load_image(image_id)

        backgrounds = generate_backgrounds(
            original.shape
        )

        # Estimate existing background in reference.
        # This helps distinguish the added distortion
        # from background already present in the image.

        baseline_maps = {
            name: method(original)
            for name, method in methods.items()
        }

        fig, axes = plt.subplots(
            4, 5,
            figsize=(20, 16),
            constrained_layout=True
        )

        map_fig, map_axes = plt.subplots(
            3, 4,
            figsize=(16, 12),
            constrained_layout=True
        )

        distorted_images = {
            name: original + background
            for name, background in backgrounds.items()
        }

        display_vmax = max(
            np.percentile(image, 99.5)
            for image in distorted_images.values()
        )

        display_vmax = max(display_vmax, EPSILON)

        for row, (distortion_name, true_background) in enumerate(
            backgrounds.items()
        ):

            distorted = distorted_images[
                distortion_name
            ]

            corrected_images = []
            estimated_changes = []

            print(f"Distortion: {distortion_name}", flush=True)

            for method_name, method in methods.items():

                estimated_background = method(
                    distorted
                )

                corrected = correct_background(
                    distorted,
                    estimated_background
                )

                corrected_images.append(corrected)

                estimated_changes.append(
                    estimated_background
                    - baseline_maps[method_name]
                )

                safe_name = method_name.replace(
                    " ", "_"
                ).lower()

                distortion_id = distortion_name.replace(
                    " ", "_"
                ).lower()

                tifffile.imwrite(
                    OUTPUT / (
                        f"{image_id}_{distortion_id}"
                        f"_{safe_name}.tif"
                    ),
                    corrected.astype(np.float32)
                )

            # Compare corrected microscopy images

            images = [
                original,
                distorted,
                *corrected_images
            ]

            titles = [
                "Original Reference",
                distortion_name,
                "Global Correction",
                "Row-Based Correction",
                "Rolling Ball Correction"
            ]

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

            # Compare true added background against
            # estimated changes in background.

            if row > 0:

                maps = [
                    true_background,
                    *estimated_changes
                ]

                map_titles = [
                    f"{distortion_name}\nTrue Added Background",
                    "Global Estimate Change",
                    "Row-Based Estimate Change",
                    "Rolling Ball Estimate Change"
                ]

                vmin = min(
                    0,
                    min(m.min() for m in maps)
                )

                vmax = max(
                    max(m.max() for m in maps),
                    vmin + EPSILON
                )

                for col, (background, title) in enumerate(
                    zip(maps, map_titles)
                ):

                    map_axes[row - 1, col].imshow(
                        background,
                        cmap="gray",
                        vmin=vmin,
                        vmax=vmax
                    )

                    map_axes[row - 1, col].set_title(title)
                    map_axes[row - 1, col].axis("off")

        fig.suptitle(
            f"Cy3 {image_id} - Synthetic Background Correction",
            fontsize=20
        )

        fig.savefig(
            OUTPUT / f"{image_id}_correction_comparison.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        map_fig.suptitle(
            f"Cy3 {image_id} - Background Estimation",
            fontsize=20
        )

        map_fig.savefig(
            OUTPUT / f"{image_id}_background_comparison.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(map_fig)

        print(f"Completed: {image_id}")


    print("\nAll synthetic background experiments completed.")
