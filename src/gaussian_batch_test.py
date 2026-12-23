
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path(
    "dataset/Cell_culture/Corrected/Cy3"
)

output_dir = Path("results/gaussian_batch")
output_dir.mkdir(parents=True, exist_ok=True)

image_ids = ["0004", "0030", "0043"]

sigmas = [25, 50, 100, 150]

EPSILON = 1e-8


# ==========================================
# 2. Load and normalize image
# ==========================================

def load_image(image_path):

    image = tifffile.imread(image_path)
    image = image.astype(np.float32)

    if image.ndim != 2:
        raise ValueError(
            f"Expected 2D image: {image_path}"
        )

    image = image / max(image.max(), EPSILON)

    return image


# ==========================================
# 3. Generate synthetic illumination fields
# ==========================================

def generate_illumination_fields(height, width):

    y, x = np.mgrid[
        -1:1:complex(height),
        -1:1:complex(width)
    ]

    radius_squared = (x**2 + y**2) / 2

    vignetting_field = (
        1 - 0.55 * radius_squared
    )

    gradient_field = np.tile(
        np.linspace(1.0, 0.45, width),
        (height, 1)
    )

    return vignetting_field, gradient_field


# ==========================================
# 4. Gaussian illumination estimation
# ==========================================

def estimate_illumination(image, sigma):

    estimated_field = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    return estimated_field


# ==========================================
# 5. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    normalized_field = field / max(
        field.mean(), EPSILON
    )

    normalized_field = np.maximum(
        normalized_field, 0.1
    )

    corrected = image / normalized_field

    return corrected


# ==========================================
# 6. Test selected images
# ==========================================

for image_id in image_ids:

    image_path = dataset_path / (
        f"C3-Cells_1_2_MMStack.ome{image_id}.tif"
    )

    print(f"\nProcessing image: {image_id}")

    original = load_image(image_path)

    height, width = original.shape

    display_vmax = max(
        np.percentile(original, 99.5),
        EPSILON
    )

    # Generate illumination fields
    vignette_field, gradient_field = (
        generate_illumination_fields(height, width)
    )

    # Apply synthetic distortions
    vignetting = original * vignette_field
    gradient = original * gradient_field

    distortions = [
        ("Vignetting", vignetting),
        ("Linear Gradient", gradient)
    ]

    fig, axes = plt.subplots(
        2, 6,
        figsize=(22, 8),
        constrained_layout=True
    )

    for row, (name, distorted) in enumerate(
        distortions
    ):

        # Original image
        axes[row, 0].imshow(
            original,
            cmap="gray",
            vmin=0,
            vmax=display_vmax
        )

        axes[row, 0].set_title("Original")

        # Distorted image
        axes[row, 1].imshow(
            distorted,
            cmap="gray",
            vmin=0,
            vmax=display_vmax
        )

        axes[row, 1].set_title(name)

        # Test different Gaussian sigma values
        for col, sigma in enumerate(
            sigmas, start=2
        ):

            estimated_field = (
                estimate_illumination(
                    distorted, sigma
                )
            )

            corrected = flat_field_correction(
                distorted,
                estimated_field
            )

            axes[row, col].imshow(
                corrected,
                cmap="gray",
                vmin=0,
                vmax=display_vmax
            )

            axes[row, col].set_title(
                f"Corrected Sigma = {sigma}"
            )

            print(
                f"{name} | Sigma = {sigma} "
                f"| Mean = {corrected.mean():.4f}"
            )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"Gaussian Flat-Field Correction - Cy3 {image_id}",
        fontsize=18
    )

    output_path = output_dir / (
        f"gaussian_correction_{image_id}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


print("\nAll batch tests completed.")
