
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

image_path = Path(
    "dataset/Cell_culture/Corrected/Cy3/"
    "C3-Cells_1_2_MMStack.ome0022.tif"
)

output_dir = Path("results/polynomial")
output_dir.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-8


# ==========================================
# 2. Load original image
# ==========================================

original = tifffile.imread(image_path)
original = original.astype(np.float64)

if original.ndim != 2:
    raise ValueError("Expected a 2D image")

original = original / max(
    original.max(), EPSILON
)

height, width = original.shape

display_vmax = max(
    np.percentile(original, 99.5),
    EPSILON
)


# ==========================================
# 3. Generate synthetic illumination fields
# ==========================================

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

vignetting = original * vignetting_field
gradient = original * gradient_field


# ==========================================
# 4. Polynomial surface fitting
# ==========================================

def estimate_polynomial(image, degree):

    h, w = image.shape

    y, x = np.mgrid[
        -1:1:complex(h),
        -1:1:complex(w)
    ]

    x_flat = x.ravel()
    y_flat = y.ravel()

    # First-degree polynomial
    if degree == 1:

        A = np.column_stack([
            np.ones(h * w),
            x_flat,
            y_flat
        ])

    # Second-degree polynomial
    elif degree == 2:

        A = np.column_stack([
            np.ones(h * w),
            x_flat,
            y_flat,
            x_flat**2,
            x_flat * y_flat,
            y_flat**2
        ])

    else:
        raise ValueError(
            "Degree must be 1 or 2"
        )

    # Estimate polynomial coefficients
    coefficients, _, _, _ = np.linalg.lstsq(
        A,
        image.ravel(),
        rcond=None
    )

    # Reconstruct illumination surface
    estimated_field = (
        A @ coefficients
    ).reshape(h, w)

    return estimated_field


# ==========================================
# 5. Normalize illumination field
# ==========================================

def normalize_field(field):

    normalized = field / max(
        field.mean(), EPSILON
    )

    return np.maximum(normalized, 0.1)


# ==========================================
# 6. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    normalized_field = normalize_field(field)

    corrected = image / normalized_field

    return corrected


# ==========================================
# 7. Test both distortions
# ==========================================

distortions = [
    ("Vignetting", vignetting, vignetting_field),
    ("Linear Gradient", gradient, gradient_field)
]

fig, axes = plt.subplots(
    2, 7,
    figsize=(24, 8),
    constrained_layout=True
)

for row, (name, distorted, true_field) in enumerate(
    distortions
):

    field_degree_1 = estimate_polynomial(
        distorted, degree=1
    )

    field_degree_2 = estimate_polynomial(
        distorted, degree=2
    )

    corrected_degree_1 = flat_field_correction(
        distorted, field_degree_1
    )

    corrected_degree_2 = flat_field_correction(
        distorted, field_degree_2
    )

    # Common scale for illumination maps
    true_normalized = normalize_field(true_field)
    field_1_normalized = normalize_field(field_degree_1)
    field_2_normalized = normalize_field(field_degree_2)

    field_vmin = min(
        true_normalized.min(),
        field_1_normalized.min(),
        field_2_normalized.min()
    )

    field_vmax = max(
        true_normalized.max(),
        field_1_normalized.max(),
        field_2_normalized.max()
    )

    # Original
    axes[row, 0].imshow(
        original, cmap="gray",
        vmin=0, vmax=display_vmax
    )
    axes[row, 0].set_title("Original")

    # Distorted
    axes[row, 1].imshow(
        distorted, cmap="gray",
        vmin=0, vmax=display_vmax
    )
    axes[row, 1].set_title(name)

    # True illumination field
    axes[row, 2].imshow(
        true_normalized, cmap="gray",
        vmin=field_vmin, vmax=field_vmax
    )
    axes[row, 2].set_title("True Field")

    # First-degree estimated field
    axes[row, 3].imshow(
        field_1_normalized, cmap="gray",
        vmin=field_vmin, vmax=field_vmax
    )
    axes[row, 3].set_title("Degree 1 Field")

    # Second-degree estimated field
    axes[row, 4].imshow(
        field_2_normalized, cmap="gray",
        vmin=field_vmin, vmax=field_vmax
    )
    axes[row, 4].set_title("Degree 2 Field")

    # First-degree correction
    axes[row, 5].imshow(
        corrected_degree_1, cmap="gray",
        vmin=0, vmax=display_vmax
    )
    axes[row, 5].set_title("Corrected Degree 1")

    # Second-degree correction
    axes[row, 6].imshow(
        corrected_degree_2, cmap="gray",
        vmin=0, vmax=display_vmax
    )
    axes[row, 6].set_title("Corrected Degree 2")


for ax in axes.flat:
    ax.axis("off")

fig.suptitle(
    "Polynomial-Based Flat-Field Correction",
    fontsize=18
)


# ==========================================
# 8. Save results
# ==========================================

output_path = (
    output_dir / "polynomial_comparison.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("Result saved to:", output_path)

plt.show()
