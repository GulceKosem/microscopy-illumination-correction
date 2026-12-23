import matplotlib

matplotlib.use("TkAgg")

import numpy as np
import tifffile
import matplotlib.pyplot as plt
from pathlib import Path


def load_image(image_path):
    """Read a microscopy image."""

    image = tifffile.imread(image_path)

    if image.ndim != 2:
        raise ValueError("Expected a 2D image.")

    return image


def normalize_image(image):
    """Normalize pixel intensities to the [0, 1] range."""

    image = image.astype(np.float32)

    max_value = image.max()

    if max_value == 0:
        return image

    return image / max_value


def print_image_info(image, title):
    """Print image properties."""

    print(f"\n----- {title} -----")
    print("Shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum:", image.min())
    print("Maximum:", image.max())
    print("Mean:", image.mean())
    print("Total pixels:", image.size)


def main():

    image_path = Path(
        "dataset/Cell_culture/Corrected/Cy3/"
        "C3-Cells_1_2_MMStack.ome0022.tif"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Load the reference image
    image = load_image(image_path)

    # Normalize the image
    normalized = normalize_image(image)

    # Print image information
    print_image_info(image, "Original Image")
    print_image_info(normalized, "Normalized Image")

    # Determine visualization limits
    display_max = np.percentile(normalized, 99)

    # Visualize the images
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=display_max * image.max()
    )
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(
        normalized,
        cmap="gray",
        vmin=0,
        vmax=display_max
    )
    axes[1].set_title("Normalized Image")
    axes[1].axis("off")

    plt.tight_layout()

    plt.savefig(
        results_dir / "preprocessing_comparison.png",
        dpi=150
    )

    plt.show()


if __name__ == "__main__":
    main()