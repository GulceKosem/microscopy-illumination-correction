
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

minimum_values = [0.1, 0.3, 0.5]


# ==========================================
# 2. Load original image
# ==========================================

original = tifffile.imread(image_path)
original = original.astype(np.float64)

if original.ndim != 2:
    raise ValueError("Expected a 2D image")

original /= max(original.max(), EPSILON)

height, width = original.shape

display_vmax = max(
    np.percentile(original, 99.5),
    EPSILON
)


# ==========================================
# 3. Synthetic illumination fields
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

    x = x.ravel()
    y = y.ravel()

    if degree == 1:

        A = np.column_stack([
            np.ones(h * w),
            x,
            y
        ])

    elif degree == 2:

        A = np.column_stack([
            np.ones(h * w),
            x,
            y,
            x**2,
            x*y,
            y**2
        ])

    else:
        raise ValueError("Invalid degree")

    coefficients, _, _, _ = np.linalg.lstsq(
        A,
        image.ravel(),
        rcond=None
    )

    field = (A @ coefficients).reshape(h, w)

    return field


# ==========================================
# 5. Normalize estimated field
# ==========================================

def normalize_field(field):

    mean_value = field.mean()

    if mean_value <= EPSILON:
        raise ValueError("Invalid illumination field")

    return field / mean_value


# ==========================================
# 6. Flat-field correction
# ==========================================

def flat_field_correction(
    image,
    field,
    min_value
):

    normalized_field = normalize_field(field)

    safe_field = np.maximum(
        normalized_field,
        min_value
    )

    corrected = image / safe_field

    return corrected


# ==========================================
# 7. Experiments
# ==========================================

distortions = [
    (
        "Vignetting",
        vignetting,
        vignetting_field
    ),
    (
        "Linear Gradient",
        gradient,
        gradient_field
    )
]

fig, axes = plt.subplots(
    2, 8,
    figsize=(28, 8),
    constrained_layout=True
)

for row, (name, distorted, true_field) in enumerate(
    distortions
):

    # Ideal correction using the known field
    ideal = distorted / true_field

    # Reference with mean-normalized true field
    ideal_normalized = (
        distorted / normalize_field(true_field)
    )

    # Estimate polynomial surfaces
    field_1 = estimate_polynomial(
        distorted, degree=1
    )

    field_2 = estimate_polynomial(
        distorted, degree=2
    )

    corrected_degree_1 = flat_field_correction(
        distorted,
        field_1,
        min_value=0.1
    )

    images = [
        original,
        distorted,
        ideal,
        ideal_normalized,
        corrected_degree_1
    ]

    titles = [
        "Original",
        name,
        "Ideal Correction",
        "Normalized Ideal",
        "Degree 1"
    ]

    print(f"\nDistortion: {name}")

    print(
        "Ideal reconstruction error:",
        np.max(np.abs(ideal - original))
    )

    normalized_field_2 = normalize_field(field_2)

    print(
        "Degree 2 field minimum:",
        normalized_field_2.min()
    )

    # Test different minimum field values
    for min_value in minimum_values:

        corrected = flat_field_correction(
            distorted,
            field_2,
            min_value
        )

        images.append(corrected)

        titles.append(
            f"Degree 2 | Min={min_value}"
        )

        affected = np.mean(
            normalized_field_2 < min_value
        ) * 100

        print(
            f"Min={min_value} | "
            f"Limited pixels={affected:.2f}%"
        )

    # Display comparison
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


fig.suptitle(
    "Polynomial Flat-Field Correction Optimization",
    fontsize=18
)


# ==========================================
# 8. Save results
# ==========================================

output_path = (
    output_dir / "polynomial_optimization.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nResult saved to:", output_path)

plt.show()
