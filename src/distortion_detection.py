"""Measure positive horizontal ridges relative to local shoulders."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def profiles(image):
    return gaussian_filter1d(np.array([
        np.percentile(tile, 5, axis=1) for tile in np.array_split(image, 8, axis=1)
    ]), 8, axis=1)


def features(image):
    """Peak prominence above both shoulders and spatial variability."""
    p = profiles(image)
    d = len(p[0]) // 5
    residual = p[:, d:-d] - np.maximum(p[:, :-2*d], p[:, 2*d:])
    peaks = residual.argmax(axis=1) + d
    a = residual.max(axis=1).clip(min=0)
    scale = max(np.percentile(image, 99)-np.percentile(image, 5), 1e-8)
    return a.mean()/scale, a.std()/max(a.mean(), 1e-8) + peaks.std()/d, peaks, a


def synthetic_cases(image):
    """Replay original additive tests plus a wavy, variable-amplitude ridge."""
    from .synthetic_background_validation import generate_backgrounds
    backgrounds = generate_backgrounds(image.shape)
    y, x = np.mgrid[0:1:complex(image.shape[0]), 0:1:complex(image.shape[1])]
    center = .45 + .09*np.sin(2*np.pi*x)
    backgrounds["Irregular Band"] = 150 + (350+500*x)*np.exp(-.5*((y-center)/.06)**2)
    for name, background in backgrounds.items():
        yield name, image + background


# Midpoints of calibration extrema (see README).
BAND = (.0561 + .3031)/2
IRREGULAR = (.229 + .324)/2
METHODS = {"No Band": "global", "Regular Horizontal Band": "row",
           "Irregular Band": "rolling"}


def detect(image):
    """Return the decision trace, including ambiguity in calibration gaps."""
    b, r, positions, amplitudes = features(image)
    label = list(METHODS)[0 if b < BAND else 1 if r < IRREGULAR else 2]
    reason = f"B={b:.4f} {'<' if b < BAND else '≥'} {BAND:.4f}"
    if b >= BAND:
        reason += f", I={r:.4f} {'<' if r < IRREGULAR else '≥'} {IRREGULAR:.4f}"
    return dict(label=label, method=METHODS[label], reason=reason, B=b, I=r,
                uncertain=(.0561 < b < .3031 or b >= BAND and .229 < r < .324
                           or np.ptp(image) == 0),
                rows=positions.tolist(), amplitudes=amplitudes.tolist())
