import numpy as np
import cv2
from pathlib import Path


import matplotlib.pyplot as plt


def estimate_gaussian(image, sigma=50):
    """Estimate illumination using Gaussian smoothing."""

    illumination = cv2.GaussianBlur(
        image.astype(np.float32),
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    return illumination


def normalize_field(field):
    """Normalize the illumination field for visualization."""

    return field / max(float(field.max()), 1e-6)


def main():
    from preprocessing import load_image, normalize_image
    from distortion import create_vignetting, create_linear_gradient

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

    # Gaussian sigma values
    sigma_values = [25, 50, 100, 150]

    # Visualization settings
    display_max = np.percentile(reference, 99)

    fig, axes = plt.subplots(
        2, 6, figsize=(24, 9)
    )

    # Distorted images
    axes[0, 0].imshow(
        vignette, cmap="gray",
        vmin=0, vmax=display_max
    )
    axes[0, 0].set_title("Vignetting Distortion")

    axes[1, 0].imshow(
        gradient, cmap="gray",
        vmin=0, vmax=display_max
    )
    axes[1, 0].set_title("Linear Gradient Distortion")

    # True illumination fields
    axes[0, 1].imshow(
        vignette_field, cmap="gray",
        vmin=0, vmax=1
    )
    axes[0, 1].set_title("True Vignetting Field")

    axes[1, 1].imshow(
        gradient_field, cmap="gray",
        vmin=0, vmax=1
    )
    axes[1, 1].set_title("True Gradient Field")

    # Estimate illumination for each sigma
    for index, sigma in enumerate(sigma_values):

        gaussian_vignette = estimate_gaussian(
            vignette, sigma=sigma
        )

        gaussian_gradient = estimate_gaussian(
            gradient, sigma=sigma
        )

        column = index + 2

        axes[0, column].imshow(
            normalize_field(gaussian_vignette),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1, column].imshow(
            normalize_field(gaussian_gradient),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, column].set_title(
            f"Gaussian Sigma = {sigma}"
        )

        axes[1, column].set_title(
            f"Gaussian Sigma = {sigma}"
        )

        print(f"Gaussian estimation completed: sigma={sigma}")

    # Hide axes
    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        "Gaussian Illumination Estimation Comparison",
        fontsize=18
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save results
    output_path = results_dir / "gaussian_sigma_comparison.png"

    plt.savefig(output_path, dpi=150)

    print("\nResults saved to:", output_path)

    plt.show()


if __name__ == "__main__":
    main()