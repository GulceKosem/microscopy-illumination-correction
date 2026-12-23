
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt

from skimage.restoration import rolling_ball, ellipsoid_kernel


# ==========================================
# 1. Configuration
# ==========================================

DATASET = Path("dataset/Cell_culture")

OUTPUT = Path("results/hybrid_correction")
OUTPUT.mkdir(parents=True, exist_ok=True)

CHANNEL = "Cy3"
PREFIX = "C3"

SIGMA = 50
MIN_FIELD = 0.1
EPSILON = 1e-8

BACKGROUND_PERCENTILE = 5
ROW_SIGMA = 8

RADIUS = 60
KERNEL_INTENSITY = 600
DOWNSAMPLE = 2

# Same calibration group as previous experiments

calibration_ids = [
    1, 2, 3, 5, 6,
    11, 12, 13, 21,
    *range(23, 30),
    *range(31, 43),
    *range(44, 49)
]

# Excluded from calibration

test_ids = [
    4, 14, 15, 16,
    17, 22, 30, 43
]

assert not set(calibration_ids) & set(test_ids)


# ==========================================
# 2. Load images
# ==========================================

def load_image(category, image_id):

    filename = (
        f"{PREFIX}-Cells_1_2_MMStack."
        f"ome{image_id:04d}.tif"
    )

    path = DATASET / category / CHANNEL / filename

    image = tifffile.imread(path).astype(np.float64)

    if image.ndim != 2:
        raise ValueError(f"Expected 2D image: {path}")

    if not np.isfinite(image).all():
        raise ValueError(f"Invalid image: {path}")

    return image


# ==========================================
# 3. Global background correction
# ==========================================

def global_correction(image):

    background = np.percentile(
        image,
        BACKGROUND_PERCENTILE
    )

    return np.maximum(image - background, 0)


# ==========================================
# 4. Row-based background correction
# ==========================================

def row_correction(image):

    profile = np.percentile(
        image,
        BACKGROUND_PERCENTILE,
        axis=1
    )

    kernel_height = 2 * int(3 * ROW_SIGMA) + 1

    smooth = cv2.GaussianBlur(
        profile.reshape(-1, 1),
        (1, kernel_height),
        sigmaX=ROW_SIGMA,
        sigmaY=ROW_SIGMA,
        borderType=cv2.BORDER_REFLECT_101
    ).ravel()

    background = np.repeat(
        smooth[:, None],
        image.shape[1],
        axis=1
    )

    return np.maximum(image - background, 0)


# ==========================================
# 5. Rolling Ball correction
# ==========================================

def rolling_correction(image):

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

    background = cv2.resize(
        small_background,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    return np.maximum(image - background, 0)


# ==========================================
# 6. Multi-image Gaussian estimation
# ==========================================

def normalize_field(field):

    mean = np.mean(field)

    if mean <= EPSILON:
        raise ValueError("Invalid illumination field")

    return field / mean


def estimate_illumination(images):

    normalized_images = []

    for image in images:

        mean = np.mean(image)

        if mean <= EPSILON:
            raise ValueError(
                "Calibration image has no usable signal"
            )

        normalized_images.append(image / mean)

    average_image = np.mean(
        np.stack(normalized_images, axis=0),
        axis=0
    )

    field = cv2.GaussianBlur(
        average_image,
        (0, 0),
        sigmaX=SIGMA,
        sigmaY=SIGMA
    )

    return normalize_field(field)


# ==========================================
# 7. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    safe_field = np.maximum(
        normalize_field(field),
        MIN_FIELD
    )

    return image / safe_field


# ==========================================
# 8. Generate calibration fields
# ==========================================

print("\nPreparing calibration images...")

calibration_groups = {
    "standard": [],
    "global": [],
    "row": [],
    "rolling": []
}

for image_id in calibration_ids:

    print(
        f"Calibration image: {image_id:04d}",
        flush=True
    )

    image = load_image("Uncorrected", image_id)

    calibration_groups["standard"].append(image)

    calibration_groups["global"].append(
        global_correction(image)
    )

    calibration_groups["row"].append(
        row_correction(image)
    )

    calibration_groups["rolling"].append(
        rolling_correction(image)
    )


fields = {}

for method, images in calibration_groups.items():

    print(f"Estimating field: {method}")

    fields[method] = estimate_illumination(images)

    tifffile.imwrite(
        OUTPUT / f"{CHANNEL}_{method}_field.tif",
        fields[method].astype(np.float32)
    )


# ==========================================
# 9. Compare illumination fields
# ==========================================

fig, axes = plt.subplots(
    1, 4,
    figsize=(16, 4),
    constrained_layout=True
)

field_vmin = min(f.min() for f in fields.values())

field_vmax = max(
    max(f.max() for f in fields.values()),
    field_vmin + EPSILON
)

for ax, (method, field) in zip(
    axes, fields.items()
):

    im = ax.imshow(
        field,
        cmap="viridis",
        vmin=field_vmin,
        vmax=field_vmax
    )

    ax.set_title(f"{method.title()} Field")
    ax.axis("off")

fig.colorbar(
    im,
    ax=axes,
    label="Relative illumination"
)

fig.suptitle(
    f"{CHANNEL} - Illumination Field Comparison"
)

fig.savefig(
    OUTPUT / "illumination_fields.png",
    dpi=200
)

plt.close(fig)


# ==========================================
# 10. Evaluate correction methods
# ==========================================

for image_id in test_ids:

    print(f"\nProcessing {CHANNEL}: {image_id:04d}")

    original = load_image(
        "Uncorrected",
        image_id
    )

    reference = load_image(
        "Corrected",
        image_id
    )

    if original.shape != reference.shape:
        raise ValueError("Image pair shape mismatch")

    if any(
        field.shape != original.shape
        for field in fields.values()
    ):
        raise ValueError("Illumination field shape mismatch")

    # Gaussian only

    gaussian_only = flat_field_correction(
        original,
        fields["standard"]
    )

    # Background-only methods

    global_only = global_correction(original)
    row_only = row_correction(original)
    rolling_only = rolling_correction(original)

    # Hybrid methods

    global_hybrid = flat_field_correction(
        global_only,
        fields["global"]
    )

    row_hybrid = flat_field_correction(
        row_only,
        fields["row"]
    )

    rolling_hybrid = flat_field_correction(
        rolling_only,
        fields["rolling"]
    )

    results = {
        "gaussian": gaussian_only,
        "global": global_only,
        "row": row_only,
        "rolling": rolling_only,
        "global_hybrid": global_hybrid,
        "row_hybrid": row_hybrid,
        "rolling_hybrid": rolling_hybrid
    }

    # ======================================
    # 11. Save corrected TIFF files
    # ======================================

    for method, result in results.items():

        if not np.isfinite(result).all():
            raise ValueError(f"Invalid result: {method}")

        tifffile.imwrite(
            OUTPUT /
            f"{image_id:04d}_{method}.tif",
            result.astype(np.float32)
        )

    # ======================================
    # 12. Visual comparison
    # ======================================

    images = [
        original,
        gaussian_only,
        reference,

        global_only,
        row_only,
        rolling_only,

        global_hybrid,
        row_hybrid,
        rolling_hybrid
    ]

    titles = [
        "Uncorrected",
        "Gaussian Only",
        "Dataset Corrected",

        "Global Only",
        "Row-Based Only",
        "Rolling Ball Only",

        "Global + Gaussian",
        "Row-Based + Gaussian",
        "Rolling Ball + Gaussian"
    ]

    # Shared intensity scale

    display_vmax = max(
        np.percentile(original, 99.5),
        np.percentile(reference, 99.5),
        EPSILON
    )

    fig, axes = plt.subplots(
        3, 3,
        figsize=(13, 13),
        constrained_layout=True
    )

    for ax, image, title in zip(
        axes.flat,
        images,
        titles
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=display_vmax
        )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{CHANNEL} {image_id:04d} "
        f"- Hybrid Correction",
        fontsize=20
    )

    fig.savefig(
        OUTPUT /
        f"{image_id:04d}_hybrid_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print(f"Completed: {image_id:04d}")


print("\nAll hybrid experiments completed.")
print("Results saved to:", OUTPUT)
