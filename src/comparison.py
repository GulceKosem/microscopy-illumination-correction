"""Read-only comparison views for processed microscopy frames."""
from base64 import b64encode
from io import BytesIO

import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from PIL import Image

from . import final_pipeline as pipeline

SLIDER = st.components.v2.component(
    "microscopy_wipe",
    html="""
    <div class="frame">
      <img class="after" alt="Corrected">
      <img class="before" alt="Original">
      <span class="left">Original</span><span class="right">Corrected</span>
      <div class="divider"><b>↔</b></div>
      <input type="range" min="0" max="100" step="0.1" value="50"
             aria-label="Original image percentage">
    </div>""",
    css="""
    .frame {position:relative; margin:auto; overflow:hidden; border-radius:10px;
            background:#10171a; --split:50%}
    img {display:block; width:100%; height:100%; position:absolute; inset:0}
    .before {clip-path:inset(0 calc(100% - var(--split)) 0 0)}
    span {position:absolute; top:12px; padding:5px 10px; border-radius:6px;
          background:#08171ace; color:white; font:500 14px system-ui}
    .left {left:12px} .right {right:12px}
    .divider {position:absolute; left:var(--split); height:100%; width:2px;
              background:white; transform:translateX(-50%); box-shadow:0 0 4px #000}
    b {position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
       border:2px solid white; border-radius:50%; color:white; background:#08786e;
       width:36px; text-align:center; font:24px/36px system-ui}
    input {position:absolute; inset:0; width:100%; height:100%; margin:0;
           opacity:0; cursor:ew-resize; touch-action:pan-y}
    .frame:focus-within {outline:2px solid #08786e; outline-offset:-2px}
    """,
    js="""
    export default function({parentElement, data}) {
      const frame = parentElement.querySelector('.frame');
      frame.style.aspectRatio = String(data.ratio);
      frame.style.width = 'min(100%, ' + (data.ratio * 560) + 'px)';
      for (const side of ['before','after'])
        frame.querySelector('.'+side).src = 'data:image/png;base64,' + data[side];
      const range = frame.querySelector('input');
      range.oninput = () => frame.style.setProperty('--split', range.value + '%');
      range.oninput();
    }""",
)


def display_pixels(image, limit, brightness, contrast):
    """Apply one common linear window around mid-gray, only to display pixels."""
    gray = (image / limit) * contrast + .5 * (1 - contrast) + brightness / 100
    return np.rint(255 * np.clip(gray, 0, 1)).astype(np.uint8)


def encoded(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")


def difference(original, corrected):
    """Subtract before any display transform, with signed floating-point output."""
    return np.subtract(original, corrected, dtype=np.float64)


def map_figure(values, signed, x, y):
    """Display physical intensity units and preserve original image coordinates."""
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    bound = float(np.max(np.abs(values))) or 1.
    opts = dict(cmap="RdBu_r", vmin=-bound, vmax=bound) if signed else dict(cmap="viridis")
    if not signed and np.ptp(values) == 0:
        opts.update(vmin=min(0, float(values.min())), vmax=max(1, float(values.max())))
    artist = ax.imshow(values, interpolation="nearest", aspect="equal",
                       extent=(x[0]-.5, x[1]+.5, y[1]+.5, y[0]-.5), **opts)
    ax.set(xlabel="Column (px)", ylabel="Row (px)")
    fig.colorbar(artist, ax=ax, label="Original − corrected" if signed else "Background intensity")
    return fig


@st.cache_data(max_entries=2, ttl=600, hash_funcs={np.ndarray: lambda a: (a.shape, a.tobytes())})
def background(raw, method):
    """Reuse the exact pre-clipping estimator on the full frame, before any ROI."""
    estimator = {"global": pipeline.global_background, "row": pipeline.row_background,
                 "rolling": pipeline.rolling_background}[method]
    return np.broadcast_to(estimator(raw), raw.shape)


def compare(images, method, limit):
    """Use a single pixel rectangle for all views. Measurements stay full-frame."""
    raw = images["Original"]
    height, width = raw.shape
    view = st.segmented_control("Comparison", ["Before / After", "Side by side",
                                "Difference map", "Background map"],
                                default="Before / After", required=True, label_visibility="collapsed")
    brightness = st.sidebar.slider("Brightness (%)", -100, 100, 0)
    contrast = st.sidebar.slider("Contrast", .1, 5., 1., .1)
    x, y = (0, width-1), (0, height-1)
    if st.sidebar.checkbox("Zoom to shared ROI"):
        x = st.sidebar.slider("Columns (X)", 0, width-1, x)
        y = st.sidebar.slider("Rows (Y)", 0, height-1, y)
        st.caption(f"Shared ROI · X {x[0]}–{x[1]} · Y {y[0]}–{y[1]} · inclusive pixel coordinates")
    roi = np.s_[y[0]:y[1]+1, x[0]:x[1]+1]
    if view == "Difference map":
        delta = difference(raw[roi], images["Corrected"][roi])
        st.caption("Original − corrected · Red indicates lower intensity after correction, blue higher intensity, white no change.")
        st.pyplot(map_figure(delta, True, x, y), width=760)
    elif view == "Background map":
        values = background(raw, method)[roi]
        st.caption(f"Estimated {method} background before subtraction, clipping and any Gaussian correction.")
        st.pyplot(map_figure(values, False, x, y), width=760)
    else:
        def render(name):
            return display_pixels(images[name][roi], limit, brightness, contrast)
        if view == "Before / After":
            left = render("Original")
            SLIDER(data=dict(before=encoded(left), after=encoded(render("Corrected")),
                             ratio=left.shape[1]/left.shape[0]), key="wipe")
            st.caption("Drag the divider or use the arrow keys. Both sides share the same display settings.")
        else:
            for col, name in zip(st.columns(len(images)), images):
                col.image(render(name), caption=name, width="stretch")
            if "Dataset Corrected" in images:
                st.caption("Dataset Corrected is provided for comparison only.")
    st.caption("Zoom, brightness and contrast affect the comparison only. Profiles, measurements and downloads use the full frame.")
