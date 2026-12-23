
from pathlib import Path
import numpy as np
import tifffile
import matplotlib.pyplot as plt


# Dataset directory
dataset_path = Path(
    "dataset/Cell_culture/Corrected/Cy3"
)

image_paths = sorted(dataset_path.glob("*.tif"))

print("Total images:", len(image_paths))

if not image_paths:
    raise FileNotFoundError("No TIFF images found")


# Create preview grid
fig, axes = plt.subplots(
    7, 7,
    figsize=(18, 18)
)

for ax in axes.flat:
    ax.axis("off")


# Display each microscopy image
for ax, image_path in zip(axes.flat, image_paths):

    image = tifffile.imread(image_path)

    vmin = np.percentile(image, 1)
    vmax = np.percentile(image, 99.5)

    ax.imshow(
        image,
        cmap="gray",
        vmin=vmin,
        vmax=vmax
    )

    image_id = image_path.stem[-4:]

    ax.set_title(image_id, fontsize=12)


fig.suptitle(
    "Cy3 - Corrected Microscopy Images",
    fontsize=20
)

plt.tight_layout()


# Save preview
Path("results").mkdir(exist_ok=True)

output_path = "results/cy3_dataset_preview.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("Result saved to:", output_path)

plt.show()
