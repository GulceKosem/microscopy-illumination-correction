"""Matched background measurements for raw and corrected images."""
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

OUT = Path("results/final_evaluation")


def background_mask(raw):
    """Approximate dim background in each horizontal strip of 64 columns."""
    blocks = []
    for tile in np.array_split(raw, 8, axis=1):
        limit = ndi.gaussian_filter1d(np.percentile(tile, 50, axis=1), 3)
        blocks.append(tile <= limit[:, None])
    return np.hstack(blocks)


def metrics(image, mask, baseline):
    """Compare identical pixels with the original standard deviation."""
    pixels = image[mask]
    std = pixels.std()
    return dict(mean=pixels.mean(), std=std,
                range95_5=np.ptp(np.percentile(pixels, [5, 95])),
                reduction_pct=100*(1-std/baseline) if baseline else np.nan,
                zero_pct=100*np.mean(pixels == 0))


def save_table(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    """Rebuild evaluation tables and figures without modifying legacy results."""
    import pandas as pd
    import tifffile
    from matplotlib import pyplot as plt
    from PIL import Image
    from . import adaptive_correction as ac, cell_preservation as cells
    from .distortion_detection import detect, synthetic_cases

    OUT.mkdir(parents=True, exist_ok=True)
    decisions, scores, rois = [], [], []
    expected = {4:"global", 22:"global", 30:"global", 43:"global",
                14:"row", 15:"rolling", 16:"rolling", 17:"rolling"}
    synthetic = {"Constant":"global", "No Added Distortion":"global",
                 "Horizontal Band":"row", "Irregular Band":"rolling",
                 "Local Background":"rolling"}
    for channel in ("Cy3", "DAPI", "FITC"):
        for i in ac.IDS:
            key = f"{channel}_{i:04d}"
            print(key, flush=True)
            raw = ac.sample(channel, i)
            images = {"raw": raw}
            corrected, info = ac.correct(raw, channel)
            split = "calibration" if i in (4, 14, 15, 22) else "validation"
            cy = channel == "Cy3"
            decisions.append(dict(image=key, case="real", split=split if cy else "unlabelled",
                                  expected=expected[i] if cy else "", **info))
            for method in ("none", "global", "row", "rolling"):
                name = "gaussian" if method == "none" else method+"_hybrid"
                old = ac.HYBRID / f"{i:04d}_{name}.tif"
                single = ac.HYBRID / f"{i:04d}_{method}.tif"
                if cy and old.exists() and (method=="none" or single.exists()):
                    if method != "none":
                        images[method] = ac.pipeline.load_image(single)
                    images[name] = ac.pipeline.load_image(old)
                else:
                    base = ac.pipeline.correct_background(raw, method)
                    if method != "none":
                        images[method] = base
                    images[name] = ac.flatten(base, channel, method)
            chosen = info["method"]+"_hybrid"
            np.testing.assert_allclose(corrected, images[chosen], rtol=2e-6, atol=1e-5)
            try:
                images["dataset"] = ac.sample(channel, i, "Corrected")
            except FileNotFoundError:
                pass
            mask = background_mask(raw)
            Image.fromarray(mask).save(OUT/f"{key}_mask.png")
            tifffile.imwrite(OUT/f"{key}_adaptive.tif", corrected.astype("f"))
            cells.panel(OUT/f"{key}.png", images, ["raw", chosen], np.percentile(raw, 99.8))
            baseline = raw[mask].std()
            for name, image in images.items():
                scores.append(dict(image=key, channel=channel, method=name,
                                   **metrics(image, mask, baseline)))
            if cy and 14 <= i <= 17:
                rois.extend(cells.inspect(key, images, OUT))
            if cy and expected[i]=="global" and "dataset" in images:
                for case, image in synthetic_cases(images["dataset"]):
                    decisions.append(dict(image=key, case=case, split=split,
                                          expected=synthetic[case], **detect(image)))
    save_table("decisions", decisions)
    save_table("background", scores)
    save_table("cells", rois)
    df = pd.DataFrame(scores)
    summary = df.groupby(["channel","method"]).mean(numeric_only=True)
    summary.to_csv(OUT/"summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric in zip(axes.flat, ["mean","std","range95_5","reduction_pct"]):
        summary[metric].unstack(0).plot.bar(ax=ax, title=metric, rot=30)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"background.png")
    plt.close(fig)
    from .report import build
    build()


if __name__ == "__main__":
    run()
