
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

output_dir = Path(
    "results/multi_image_optimization"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

EPSILON = 1e-8
MIN_FIELD = 0.1

sigmas = [25, 50, 100, 150]

test_ids = [
    "0004", "0022", "0030", "0043"
]

calibration_ids = [
    "0001", "0002", "0003",
    "0005", "0006",
    "0011", "0012", "0013",
    "0021",
    "0023", "0024", "0025", "0026",
    "0027", "0028", "0029",
    "0031", "0032", "0033", "0034",
    "0035", "0036", "0037", "0038",
    "0039", "0040", "0041", "0042",
    "0044", "0045", "0046", "0047",
    "0048"
]

assert not set(test_ids) & set(calibration_ids)


# ==========================================
# 2. Load microscopy image
# ==========================================

def load_image(image_id):

    image_path = dataset_path / (
        f"C3-Cells_1_2_MMStack.ome{image_id}.tif"
    )

    image = tifffile.imread(image_path)
    image = image.astype(np.float64)

    if image.ndim != 2:
        raise ValueError(
            f"Expected 2D image: {image_id}"
        )

    if image.max() <= EPSILON:
        raise ValueError(
            f"Empty image: {image_id}"
        )

    return image / image.max()


# ==========================================
# 3. Generate illumination fields
# ==========================================

def generate_fields(height, width):

    y, x = np.mgrid[
        -1:1:complex(height),
        -1:1:complex(width)
    ]

    vignetting_field = (
        1 - 0.55 * (x**2 + y**2) / 2
    )

    gradient_field = np.tile(
        np.linspace(1.0, 0.45, width),
        (height, 1)
    )

    return {
        "Vignetting": vignetting_field,
        "Linear Gradient": gradient_field
    }


# ==========================================
# 4. Normalize illumination field
# ==========================================

def normalize_field(field):

    return field / max(
        field.mean(),
        EPSILON
    )


# ==========================================
# 5. Multi-image averaging
# ==========================================

def average_images(images):

    normalized_images = [
        image / max(image.mean(), EPSILON)
        for image in images
    ]

    return np.mean(
        np.stack(normalized_images, axis=0),
        axis=0
    )


# ==========================================
# 6. Gaussian illumination estimation
# ==========================================

def estimate_illumination(image, sigma):

    field = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    return normalize_field(field)


# ==========================================
# 7. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    field = normalize_field(field)

    safe_field = np.maximum(
        field,
        MIN_FIELD
    )

    return image / safe_field


# ==========================================
# 8. Load calibration images
# ==========================================

calibration_images = [
    load_image(image_id)
    for image_id in calibration_ids
]

height, width = calibration_images[0].shape

if any(
    image.shape != (height, width)
    for image in calibration_images
):
    raise ValueError("Image sizes differ")

true_fields = generate_fields(
    height,
    width
)

print(
    "Calibration images:",
    len(calibration_images)
)

print("Evaluation images:", len(test_ids))
print("Sigma values:", sigmas)


# ==========================================
# 9. Estimate common fields
# ==========================================

estimated_fields = {}

for name, true_field in true_fields.items():

    distorted_calibration = [
        image * true_field
        for image in calibration_images
    ]

    average_image = average_images(
        distorted_calibration
    )

    estimated_fields[name] = {}

    for sigma in sigmas:

        field = estimate_illumination(
            average_image,
            sigma
        )

        estimated_fields[name][sigma] = field

        print(
            f"{name} | Sigma={sigma} | "
            f"Min={field.min():.4f} | "
            f"Max={field.max():.4f}"
        )


# ==========================================
# 10. Compare illumination maps
# ==========================================

fig, axes = plt.subplots(
    2, 5,
    figsize=(20, 8),
    constrained_layout=True
)

for row, (name, true_field) in enumerate(
    true_fields.items()
):

    maps = [
        normalize_field(true_field)
    ]

    titles = ["True Field"]

    for sigma in sigmas:

        maps.append(
            estimated_fields[name][sigma]
        )

        titles.append(f"Sigma = {sigma}")

    field_vmin = min(
        image.min() for image in maps
    )

    field_vmax = max(
        image.max() for image in maps
    )

    for col, (image, title) in enumerate(
        zip(maps, titles)
    ):

        axes[row, col].imshow(
            image,
            cmap="gray",
            vmin=field_vmin,
            vmax=field_vmax
        )

        axes[row, col].set_title(title)
        axes[row, col].axis("off")

    axes[row, 0].set_title(
        f"{name}\nTrue Field"
    )


fig.suptitle(
    "Multi-Image Illumination Field Optimization",
    fontsize=18
)

fig.savefig(
    output_dir / "field_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 11. Evaluate correction results
# ==========================================

for image_id in test_ids:

    original = load_image(image_id)

    if original.shape != (height, width):
        raise ValueError(
            f"Unexpected image size: {image_id}"
        )

    display_vmax = max(
        np.percentile(original, 99.5),
        EPSILON
    )

    fig, axes = plt.subplots(
        2, 7,
        figsize=(24, 8),
        constrained_layout=True
    )

    for row, (name, true_field) in enumerate(
        true_fields.items()
    ):

        distorted = original * true_field

        ideal = distorted / normalize_field(
            true_field
        )

        images = [
            original,
            distorted,
            ideal
        ]

        titles = [
            "Original",
            name,
            "Normalized Ideal"
        ]

        for sigma in sigmas:

            field = estimated_fields[name][sigma]

            corrected = flat_field_correction(
                distorted,
                field
            )

            images.append(corrected)

            titles.append(
                f"Corrected Sigma={sigma}"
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

    fig.suptitle(
        f"Multi-Image Sigma Optimization - Cy3 {image_id}",
        fontsize=18
    )

    output_path = output_dir / (
        f"sigma_optimization_{image_id}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


print("\nAll optimization experiments completed.")
