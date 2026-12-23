"""Run with python -m streamlit run app.py."""
import numpy as np
import pandas as pd
import streamlit as st

from src import adaptive_correction as ac
from src.cell_preservation import measurements
from src.distortion_detection import profiles
from src.final_evaluation import background_mask, metrics
from src.image_io import exports, load_frame, tiff_metadata
from src.comparison import compare

GENERAL = "General Image Correction"
DATASET = "Calibrated Dataset Correction"
NAMES = {"global": "Global Background Subtraction", "row": "Row-Based Correction",
         "rolling": "Rolling Ball Correction"}


@st.cache_data(hash_funcs={np.ndarray: lambda a: (a.shape, a.tobytes())}, max_entries=2, ttl=600, show_spinner="Analyzing intensities…")
def process(raw, channel, manual, gaussian, reference):
    """Run the pixel pipeline once across display-only changes."""
    result, info = (ac.correct(raw, channel, manual) if channel else
                    ac.general(raw, manual, gaussian))
    images = {"Original": raw, "Corrected": result}
    if reference is not None:
        if reference.shape != raw.shape:
            raise ValueError("Reference image geometry does not match the sample.")
        images["Dataset Corrected"] = reference
    mask = background_mask(raw)
    baseline = raw[mask].std()
    stats = pd.DataFrame({k: metrics(v, mask, baseline) for k, v in images.items()}).T
    curves = pd.DataFrame({k: profiles(v).mean(axis=0) for k,v in images.items()})
    rois = [r for r in measurements({"raw":raw, "result":result})
            if r["method"] == "result" and np.isfinite(r["retained_pct"])]
    stats.loc["Corrected","candidate_count"] = len(rois)
    if rois:
        stats.loc["Corrected","median_contrast_pct"] = np.median([r["retained_pct"] for r in rois])
        stats.loc["Corrected","candidate_zero_pct"] = np.mean([r["zero_pct"] for r in rois])
    return images, info, mask, stats, curves


def uploaded_plane(upload):
    """Present TIFF pages in physical order, independently of dataset channels."""
    meta = tiff_metadata(upload)
    index = None
    if meta:
        if meta["count"] > 1:
            number = st.sidebar.number_input("TIFF page (1-based)", 1, meta["count"], 1,
                                             key=f"page_{upload.file_id}")
            index = number - 1
            meta = tiff_metadata(upload, index)
            st.sidebar.caption(f"Page {number} of {meta['count']} · file order, not a Z/T label")
        st.caption(f"{meta['photo']} · {meta['axes']} {meta['shape']} · {meta['bits']} bits per sample")
        if meta["pyramid"]:
            st.caption("Reading the main plane only. Pyramid sublevels are skipped.")
        if meta["photo"] == "MINISWHITE":
            st.caption("White-zero intensities inverted using the declared bit depth.")
        if meta["photo"] == "PALETTE":
            st.caption("Palette indices mapped to 16-bit RGB before grayscale conversion.")
        if meta["extras"] == ["UNASSALPHA"]:
            st.caption("Unassociated alpha ignored. Stored intensity samples are retained.")
        if meta["extras"] == ["ASSOCALPHA"]:
            st.caption("Premultiplied alpha removed. Fully transparent pixels are set to zero.")
    return load_frame(upload, page_index=index), index


def main():
    st.set_page_config(page_title="Illumination Lab", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 3.6rem; max-width: 1440px}
    [data-testid="stMetric"] {background:#eff6f5;padding:10px 16px;border-radius:10px}
    [data-testid="stMetricValue"] {font-size:1.5rem}
    </style>""", unsafe_allow_html=True)
    st.sidebar.title("Illumination Lab")
    st.sidebar.caption("FLUORESCENCE MICROSCOPY")
    mode = st.sidebar.radio("Workspace", [GENERAL, DATASET])
    st.sidebar.divider()
    channel = reference = upload = None
    gaussian = False
    if mode == DATASET:
        channel = st.sidebar.selectbox("Channel", ["Cy3","DAPI","FITC"])
        index = st.sidebar.selectbox("Sample", ac.IDS, format_func=lambda n:f"{n:04d}")
        stem = f"{channel}_{index:04d}"
        st.sidebar.caption("Multi-image Gaussian field · 33 calibration frames")
    else:
        upload = st.sidebar.file_uploader("Upload a 2D image", type=["tif","tiff","png","jpg","jpeg"])
        stem = "general"
    selection = st.sidebar.radio("Method selection", ["Automatic", "Manual"], horizontal=True)
    manual = None
    if selection == "Manual":
        manual = st.sidebar.selectbox("Background method", list(NAMES), format_func=NAMES.get)
    if not channel:
        gaussian = st.sidebar.checkbox("Single-image Gaussian estimation")
        if gaussian:
            st.sidebar.warning("Broad biological structures may be mistaken for illumination and suppressed.")
    st.title(mode)
    if channel:
        try:
            raw = ac.sample(channel, index)
            if ac.pipeline.dataset_image_path(channel, index, "Corrected").exists():
                reference = ac.sample(channel, index, "Corrected")
        except (OSError, ValueError) as exc:
            st.error(f"Dataset image read error. {exc}")
            return
        source = f"{channel} · {index:04d}"
    elif upload is not None:
        try:
            (raw, fmt, dtype, rgb), page = uploaded_plane(upload)
        except (OSError, ValueError) as exc:
            st.error(f"Image read error. {exc}")
            return
        source = f"{fmt} · {dtype}"
        if page is not None:
            source += f" · page {page+1}"
            stem += f"_page{page+1}"
        if fmt == "JPEG":
            st.warning("Lossy JPEG compression can alter intensity measurements. Prefer original TIFF data.")
        if rgb:
            st.caption("RGB converted to grayscale using 0.2126 R + 0.7152 G + 0.0722 B.")
    else:
        st.write("Upload a single fluorescence image in the sidebar to get started.")
        with st.container(border=True):
            st.subheader("Bright structures on a dark background")
            st.write("Use a grayscale or RGB image. No channel or calibration files are required.")
            st.markdown("**TIFF** for quantitative work · **PNG** for lossless input · **JPEG** for exploration")
            st.caption("64–8192 pixels per side · up to 4,194,304 pixels · select one page from multi-page TIFFs")
        return

    images, info, mask, stats, curves = process(raw, channel, manual, gaussian, reference)
    result = images["Corrected"]
    method = NAMES[info["method"]]
    if channel:
        method = {"global":"Global","row":"Row-Based","rolling":"Rolling Ball"}[info["method"]] + " + Gaussian"
    elif gaussian:
        method += " + Single-Image Gaussian"
    st.caption(f"{source}  ·  {raw.shape[1]} × {raw.shape[0]} px  ·  {selection}")
    st.subheader(f"{info['label']} → {method}")
    st.write(info["reason"])
    if info["uncertain"] or channel != "Cy3":
        st.caption("⚠ Review this choice manually. Thresholds come from a small Cy3 sample and may not transfer to other images.")
    reduction = stats.at["Corrected","reduction_pct"]
    for col, name, value in zip(st.columns(5),
            ["Background variation score", "Band irregularity score", "Background SD · before",
             "Background SD · after", "Variation reduction"],
            [f"{info['B']:.4f}", f"{info['I']:.4f}", f"{stats.at['Original','std']:.4g}",
             f"{stats.at['Corrected','std']:.4g}", f"{reduction:.2f}%" if np.isfinite(reduction) else "Undefined"]):
        col.metric(name, value)
    pct = st.sidebar.slider("Shared white point (%)", 90., 100., 99.8, .1)
    limit = np.percentile(raw, pct)
    if limit <= 0:
        limit = max(raw.max(), 1.)
    compare(images, info["method"], limit)
    st.caption(f"PNG preview · 0 to {limit:.5g} mapped to 0–255 using the shared white point only.")
    tiff, png = exports(result, limit)
    table = stats.assign(source=source, selection=selection, method=method,
                         distortion=info["label"], B=info["B"], I=info["I"],
                         reason=info["reason"], review=info["uncertain"] or channel != "Cy3")
    for col, (label, data, ext, mime) in zip(st.columns(3), [
            ("Download TIFF · float64", tiff, "tif", "image/tiff"),
            ("Download PNG · preview", png, "png", "image/png"),
            ("Download metrics · CSV", table.to_csv(index_label="image"), "csv", "text/csv")]):
        col.download_button(label, data, f"{stem}_{info['method']}.{ext}", mime, width="stretch")
    st.subheader("Background intensity profile")
    st.line_chart(curves, x_label="Row", y_label="Mean smoothed 5th percentile",
                  color=["#64748b","#008477","#c97719"][:len(images)])
    st.subheader("Quantitative evaluation")
    st.caption("The same approximate background mask is used throughout. Lower variation can also indicate signal loss.")
    st.dataframe(stats.iloc[:,:5].set_axis(["Mean","SD","P95 − P5","SD reduction (%)","Zero (%)"],axis=1))
    row = stats.loc["Corrected"]
    if row.candidate_count:
        st.write(f"Weak signal · {int(row.candidate_count)} candidates · median local contrast retained "
                 f"{row.median_contrast_pct:.1f}% · zero-valued core pixels {row.candidate_zero_pct:.2f}%")
        st.caption("Candidate peaks are unverified. Local amplification can raise the contrast ratio above 100%.")
    else:
        st.caption("No usable weak-signal candidates. Signal preservation is unknown.")
    with st.expander("Background mask and detection rule"):
        st.image(mask.astype(np.uint8)*255, width=300)
        st.write("B measures relative ridge strength. Below 0.1796, use Global. Otherwise use Row-Based when I < 0.2765 and Rolling Ball for higher irregularity. Ignore I when no band is detected.")
        st.dataframe({"Peak row":info["rows"], "Amplitude":info["amplitudes"]})


if __name__ == "__main__":
    try:
        main()
    except ac.CalibrationError as exc:
        st.error(f"Dataset calibration error. {exc}")
    except (OSError, ValueError) as exc:
        st.error(f"Image processing error. {exc}")
