"""Weak local maxima are candidates, not confirmed biological annotations."""
import numpy as np
from scipy import ndimage as ndi
from matplotlib import pyplot as plt


def candidates(raw):
    """Sample separated peaks in the lower quartile above a robust noise floor."""
    smooth = ndi.gaussian_filter(raw, 2)
    high = smooth - ndi.gaussian_filter(raw, 9)
    noise = np.median(abs(high-np.median(high)))/.6745
    peaks = (high == ndi.maximum_filter(high, 19)) & (high > 3*noise)
    coords = np.argwhere(peaks[18:-18, 18:-18])+18
    ordered = sorted(coords, key=lambda xy: high[tuple(xy)])
    return ordered[:min(20, (len(ordered)+3)//4)]


def measurements(images, key=None):
    """Yield matched weak candidate measurements without writing figures."""
    y, x = np.mgrid[-18:19, -18:19]
    radius = np.hypot(x, y)
    core, ring = radius <= 3, (radius >= 7) & (radius <= 11)
    raw = images["raw"]
    coords = candidates(raw)
    for j, (row, col) in enumerate(coords):
        crops = {k: v[row-18:row+19, col-18:col+19] for k,v in images.items()}
        contrasts = {k: v[core].mean()-np.median(v[ring]) for k,v in crops.items()}
        for k, value in contrasts.items():
            ratio = value/contrasts["raw"] if contrasts["raw"] > 0 else np.nan
            yield dict(image=key, row=row, col=col, method=k, contrast=value,
                       retained_pct=100*ratio, loss_over_half=ratio < .5,
                       zero_pct=100*np.mean(crops[k][core] == 0))


def inspect(key, images, out):
    """Compare fixed disks and surrounding annuli on the same intensity scale."""
    names = ["raw", "global_hybrid", "row_hybrid", "rolling", "rolling_hybrid"]
    raw = images["raw"]
    yield from measurements(images, key)
    for j, (row, col) in enumerate(candidates(raw)[:3]):
        crops = {k: v[row-18:row+19, col-18:col+19] for k,v in images.items()}
        panel(out/f"{key}_roi_{row}_{col}.png", crops, names,
                  max(v.max() for v in crops.values()), mark=True)
    panel(out/f"{key}_bands.png", images, names,
          np.percentile(np.stack([images[k] for k in names]), 75))


def panel(path, images, names, limit, mark=False):
    fig, axes = plt.subplots(1, len(names), figsize=(3*len(names), 3.5))
    for ax, name in zip(axes, names):
        ax.imshow(images[name], cmap="gray", vmin=0, vmax=max(limit, 1))
        if mark:
            ax.add_patch(plt.Circle((18,18), 3, fill=False, color="cyan", lw=.6))
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(f"Shared intensity scale 0 – {limit:.1f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
