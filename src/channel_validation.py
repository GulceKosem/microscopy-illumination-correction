
from pathlib import Path

import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

dataset_path = Path(
    "dataset/Cell_culture/Corrected"
)

output_dir = Path("results/channel_validation")
output_dir.mkdir(parents=True, exist_ok=True)

channels = {
    "DAPI": "C1",
    "FITC": "C2"
}

SIGMA = 50
MIN_FIELD = 0.1
EPSILON = 1e-8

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
# 2. Load microscopy images
# ==========================================

def load_image(channel, prefix, image_id):

    image_path = dataset_path / channel / (
        f"{prefix}-Cells_1_2_MMStack.ome{image_id}.tif"
    )

    image = tifffile.imread(image_path)
    image = image.astype(np.float64)

    if image.ndim != 2:
        raise ValueError(
            f"Expected 2D image: {image_path}"
        )

    if image.max() <= EPSILON:
        raise ValueError(
            f"Empty image: {image_path}"
        )

    return image / image.max()


# ==========================================
# 3. Generate synthetic illumination fields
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
# 5. Gaussian illumination estimation
# ==========================================

def gaussian_estimation(image):

    field = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=SIGMA,
        sigmaY=SIGMA
    )

    return normalize_field(field)


# ==========================================
# 6. Multi-image estimation
# ==========================================

def multi_image_estimation(images):

    normalized_images = [
        image / max(image.mean(), EPSILON)
        for image in images
    ]

    average_image = np.mean(
        np.stack(normalized_images, axis=0),
        axis=0
    )

    return gaussian_estimation(
        average_image
    )


# ==========================================
# 7. Flat-field correction
# ==========================================

def flat_field_correction(image, field):

    normalized_field = normalize_field(
        field
    )

    safe_field = np.maximum(
        normalized_field,
        MIN_FIELD
    )

    return image / safe_field


# ==========================================
# 8. Validate each fluorescence channel
# ==========================================

for channel, prefix in channels.items():

    print(f"\nProcessing channel: {channel}")

    channel_output = output_dir / channel
    channel_output.mkdir(exist_ok=True)

    calibration_images = [
        load_image(channel, prefix, image_id)
        for image_id in calibration_ids
    ]

    height, width = calibration_images[0].shape

    if any(
        image.shape != (height, width)
        for image in calibration_images
    ):
        raise ValueError(
            "Calibration image sizes differ"
        )

    # Synthetic ground-truth fields
    true_fields = generate_fields(
        height,
        width
    )

    estimated_fields = {}

    # Estimate separate common fields
    # for each synthetic distortion

    for name, true_field in true_fields.items():

        distorted_calibration = [
            image * true_field
            for image in calibration_images
        ]

        estimated_fields[name] = (
            multi_image_estimation(
                distorted_calibration
            )
        )

    # Test images excluded from calibration

    for image_id in test_ids:

        original = load_image(
            channel,
            prefix,
            image_id
        )

        if original.shape != (height, width):
            raise ValueError(
                f"Unexpected image size: {image_id}"
            )

        display_vmax = max(
            np.percentile(original, 99.5),
            EPSILON
        )

        fig, axes = plt.subplots(
            2, 8,
            figsize=(28, 8),
            constrained_layout=True
        )

        for row, (name, true_field) in enumerate(
            true_fields.items()
        ):

            # Apply known synthetic distortion
            distorted = original * true_field

            # Ideal reference correction
            ideal = distorted / normalize_field(
                true_field
            )

            # Single-image Gaussian method
            single_field = gaussian_estimation(
                distorted
            )

            single_corrected = flat_field_correction(
                distorted,
                single_field
            )

            # Multi-image Gaussian method
            multi_field = estimated_fields[name]

            multi_corrected = flat_field_correction(
                distorted,
                multi_field
            )

            images = [
                original,
                distorted,
                ideal,
                single_corrected,
                multi_corrected,
                normalize_field(true_field),
                single_field,
                multi_field
            ]

            titles = [
                "Original",
                name,
                "Normalized Ideal",
                "Single-Image Correction",
                "Multi-Image Correction",
                "True Field",
                "Single-Image Field",
                "Multi-Image Field"
            ]

            field_min = min(
                image.min()
                for image in images[5:]
            )

            field_max = max(
                image.max()
                for image in images[5:]
            )

            for col, (image, title) in enumerate(
                zip(images, titles)
            ):

                if col >= 5:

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

                axes[row, col].set_title(
                    title,
                    fontsize=11
                )

                axes[row, col].axis("off")

        fig.suptitle(
            f"{channel} - Image {image_id} "
            f"- Sigma {SIGMA}",
            fontsize=18
        )

        output_path = channel_output / (
            f"{channel}_{image_id}_comparison.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_path)


print("\nAll channel validation experiments completed.")
