
import numpy as np
import cv2
import tifffile
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# 1. Load original microscopy image
# ==========================================

image_path = (
    "dataset/Cell_culture/Corrected/Cy3/"
    "C3-Cells_1_2_MMStack.ome0022.tif"
)

original = tifffile.imread(image_path).astype(np.float32)

# Normalize image intensity
original = original / max(original.max(), 1e-8)

height, width = original.shape

# Common visualization scale
display_vmin = 0
display_vmax = max(np.percentile(original, 99.5), 1e-8)

print("Image shape:", original.shape)
print("Minimum intensity:", original.min())
print("Maximum intensity:", original.max())
print("Display maximum:", display_vmax)


# ==========================================
# 2. Generate synthetic illumination fields
# ==========================================

y, x = np.mgrid[
    -1:1:complex(height),
    -1:1:complex(width)
]

radius_squared = (x**2 + y**2) / 2

# Vignetting illumination field
vignetting_field = 1 - 0.55 * radius_squared

# Linear gradient illumination field
gradient_field = np.tile(
    np.linspace(1.0, 0.45, width),
    (height, 1)
)


# ==========================================
# 3. Apply synthetic illumination distortions
# ==========================================

vignetting = original * vignetting_field
gradient = original * gradient_field

sigmas = [25, 50, 100, 150]


# ==========================================
# 4. Gaussian-based flat-field correction
# ==========================================

def correct_illumination(image, sigma):

    # Estimate illumination field
    estimated_field = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    # Normalize illumination field
    normalized_field = estimated_field / max(
        estimated_field.mean(), 1e-8
    )

    # Prevent division by very small values
    normalized_field = np.maximum(
        normalized_field, 0.1
    )

    # Flat-field correction
    corrected = image / normalized_field

    return corrected


# ==========================================
# 5. Visual comparison
# ==========================================

fig, axes = plt.subplots(
    2, 6,
    figsize=(22, 8),
    constrained_layout=True
)

distortions = [
    ("Vignetting", vignetting),
    ("Linear Gradient", gradient)
]

for row, (name, distorted) in enumerate(distortions):

    # Original image
    axes[row, 0].imshow(
        original,
        cmap="gray",
        vmin=display_vmin,
        vmax=display_vmax
    )

    axes[row, 0].set_title("Original")

    # Distorted image
    axes[row, 1].imshow(
        distorted,
        cmap="gray",
        vmin=display_vmin,
        vmax=display_vmax
    )

    axes[row, 1].set_title(name)

    # Corrected images for different sigma values
    for col, sigma in enumerate(sigmas, start=2):

        corrected = correct_illumination(
            distorted,
            sigma
        )

        axes[row, col].imshow(
            corrected,
            cmap="gray",
            vmin=display_vmin,
            vmax=display_vmax
        )

        axes[row, col].set_title(
            f"Corrected Sigma = {sigma}"
        )

        print(
            f"{name} | Sigma = {sigma} | "
            f"Min = {corrected.min():.4f} | "
            f"Max = {corrected.max():.4f} | "
            f"Mean = {corrected.mean():.4f}"
        )


# Remove axis labels
for ax in axes.flat:
    ax.axis("off")

fig.suptitle(
    "Gaussian-Based Flat-Field Correction",
    fontsize=18
)


# ==========================================
# 6. Save results
# ==========================================

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = (
    output_dir / "gaussian_correction_comparison.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nResult saved to:", output_path)

plt.show()
