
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
BLOCK_SIZE = 64
PERCENTILE = 95
MIN_FIELD = 0.5


# ==========================================
# 2. Load image
# ==========================================

original = tifffile.imread(image_path).astype(
    np.float64
)

if original.ndim != 2:
    raise ValueError("Expected a 2D image")

original /= max(original.max(), EPSILON)

height, width = original.shape

display_vmax = max(
    np.percentile(original, 99.5),
    EPSILON
)

y, x = np.mgrid[
    -1:1:complex(height),
    -1:1:complex(width)
]


# ==========================================
# 3. Synthetic distortion
# ==========================================

vignetting_field = (
    1 - 0.55 * (x**2 + y**2) / 2
)

gradient_field = np.tile(
    np.linspace(1.0, 0.45, width),
    (height, 1)
)


# ==========================================
# 4. Polynomial design matrix
# ==========================================

def design_matrix(x, y):

    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    return np.column_stack([
        np.ones(x.size),
        x,
        y,
        x**2,
        x*y,
        y**2
    ])


A_full = design_matrix(x, y)


# ==========================================
# 5. Standard polynomial estimation
# ==========================================

def standard_polynomial(image):

    coefficients, _, _, _ = np.linalg.lstsq(
        A_full,
        image.ravel(),
        rcond=None
    )

    return (
        A_full @ coefficients
    ).reshape(height, width)


# ==========================================
# 6. Extract block intensity values
# ==========================================

def extract_block_statistics(image):

    x_points = []
    y_points = []
    values = []

    for row in range(0, height, BLOCK_SIZE):

        for col in range(0, width, BLOCK_SIZE):

            row_end = min(
                row + BLOCK_SIZE, height
            )

            col_end = min(
                col + BLOCK_SIZE, width
            )

            block = image[
                row:row_end,
                col:col_end
            ]

            intensity = np.percentile(
                block,
                PERCENTILE
            )

            if intensity <= EPSILON:
                continue

            x_center = x[
                row:row_end,
                col:col_end
            ].mean()

            y_center = y[
                row:row_end,
                col:col_end
            ].mean()

            x_points.append(x_center)
            y_points.append(y_center)
            values.append(intensity)

    return (
        np.array(x_points),
        np.array(y_points),
        np.array(values)
    )


# ==========================================
# 7. Robust polynomial estimation
# ==========================================

def robust_polynomial(image):

    bx, by, values = extract_block_statistics(
        image
    )

    A = design_matrix(bx, by)

    if len(values) < 6 or np.linalg.matrix_rank(A) < 6:
        raise ValueError("Insufficient block samples")

    # Log-domain fitting keeps the field positive
    target = np.log(
        np.maximum(values, EPSILON)
    )

    coefficients, _, _, _ = np.linalg.lstsq(
        A,
        target,
        rcond=None
    )

    # Iteratively reweighted least squares
    for _ in range(20):

        residuals = target - A @ coefficients

        mad = np.median(
            np.abs(
                residuals - np.median(residuals)
            )
        )

        scale = max(1.4826 * mad, EPSILON)

        threshold = 1.345 * scale

        weights = np.minimum(
            1.0,
            threshold / np.maximum(
                np.abs(residuals),
                EPSILON
            )
        )

        sqrt_weights = np.sqrt(weights)

        coefficients, _, _, _ = np.linalg.lstsq(
            A * sqrt_weights[:, None],
            target * sqrt_weights,
            rcond=None
        )

    log_field = (
        A_full @ coefficients
    ).reshape(height, width)

    field = np.exp(
        np.clip(log_field, -30, 30)
    )

    return field


# ==========================================
# 8. Flat-field correction
# ==========================================

def normalize_field(field):

    return field / max(
        field.mean(), EPSILON
    )


def flat_field_correction(image, field):

    normalized = normalize_field(field)

    safe_field = np.maximum(
        normalized, MIN_FIELD
    )

    return image / safe_field


# ==========================================
# 9. Comparison experiments
# ==========================================

distortions = [
    ("Vignetting", vignetting_field),
    ("Linear Gradient", gradient_field)
]

fig, axes = plt.subplots(
    2, 8,
    figsize=(28, 8),
    constrained_layout=True
)

for row, (name, true_field) in enumerate(
    distortions
):

    distorted = original * true_field

    # Reference with the same field normalization
    ideal = distorted / normalize_field(
        true_field
    )

    standard_field = standard_polynomial(
        distorted
    )

    robust_field = robust_polynomial(
        distorted
    )

    standard_corrected = flat_field_correction(
        distorted,
        standard_field
    )

    robust_corrected = flat_field_correction(
        distorted,
        robust_field
    )

    images = [
        original,
        distorted,
        ideal,
        normalize_field(true_field),
        normalize_field(standard_field),
        normalize_field(robust_field),
        standard_corrected,
        robust_corrected
    ]

    titles = [
        "Original",
        name,
        "Normalized Ideal",
        "True Field",
        "Standard Field",
        "Robust Field",
        "Standard Correction",
        "Robust Correction"
    ]

    field_min = min(
        img.min() for img in images[3:6]
    )

    field_max = max(
        img.max() for img in images[3:6]
    )

    for col, (image, title) in enumerate(
        zip(images, titles)
    ):

        if col in [3, 4, 5]:

            vmin = field_min
            vmax = field_max

        else:

            vmin = 0
            vmax = display_vmax

        axes[row, col].imshow(
            image,
            cmap="gray",
            vmin=vmin,
            vmax=vmax
        )

        axes[row, col].set_title(title)
        axes[row, col].axis("off")

    print(f"\nDistortion: {name}")

    print(
        "Standard field minimum:",
        normalize_field(standard_field).min()
    )

    print(
        "Robust field minimum:",
        normalize_field(robust_field).min()
    )


fig.suptitle(
    "Standard vs Robust Polynomial Correction",
    fontsize=18
)

output_path = (
    output_dir / "robust_polynomial_comparison.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nSaved:", output_path)

plt.show()
