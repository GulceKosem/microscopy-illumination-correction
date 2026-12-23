import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from preprocessing import load_image, normalize_image


def create_vignetting(image, strength=0.7):
    """Create radial illumination distortion."""

    h, w = image.shape

    y, x = np.mgrid[
        -1:1:complex(0, h),
        -1:1:complex(0, w)
    ]

    r_squared = (x**2 + y**2) / 2

    illumination = 1 - strength * r_squared

    distorted = image * illumination

    return distorted, illumination


def create_linear_gradient(image, strength=0.7):
    """Create horizontal illumination distortion."""

    h, w = image.shape

    gradient = np.linspace(
        1, 1 - strength, w
    )

    illumination = np.tile(gradient, (h, 1))

    distorted = image * illumination

    return distorted, illumination


def main():

    image_path = Path(
        "dataset/Cell_culture/Corrected/Cy3/"
        "C3-Cells_1_2_MMStack.ome0022.tif"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Load and normalize the reference image
    image = load_image(image_path)
    reference = normalize_image(image)

    # Generate synthetic distortions
    vignette, vignette_field = create_vignetting(
        reference, strength=0.7
    )

    gradient, gradient_field = create_linear_gradient(
        reference, strength=0.7
    )

    # Print image information
    print("Reference shape:", reference.shape)

    print(
        "Vignetting field range:",
        vignette_field.min(),
        vignette_field.max()
    )

    print(
        "Gradient field range:",
        gradient_field.min(),
        gradient_field.max()
    )

    # Use the same display scale for all images
    display_max = np.percentile(reference, 99)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    images = [
        reference,
        vignette_field,
        vignette,
        reference,
        gradient_field,
        gradient
    ]

    titles = [
        "Reference Image",
        "Vignetting Field",
        "Vignetting Distortion",
        "Reference Image",
        "Linear Gradient Field",
        "Linear Gradient Distortion"
    ]

    for i, ax in enumerate(axes.flat):

        is_field = i in [1, 4]

        ax.imshow(
            images[i],
            cmap="gray",
            vmin=0,
            vmax=1 if is_field else display_max
        )

        ax.set_title(titles[i])
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        results_dir / "synthetic_distortions.png",
        dpi=150
    )

    plt.show()


if __name__ == "__main__":
    main()