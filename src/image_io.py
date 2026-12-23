"""Decode one microscopy frame and keep preview conversion separate."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image
import tifffile


def check_size(shape):
    if min(shape) < 64 or max(shape) > 8192 or np.prod(shape) > 4194304:
        raise ValueError("Use 64–8192 pixels per side and at most 4,194,304 pixels.")


def is_tiff(file):
    file.seek(0)
    signature = file.read(2)
    file.seek(0)
    return signature in (b"II", b"MM")


def tiff_metadata(file, index=0):
    """Inspect one physical TIFF page without decoding the whole stack."""
    if not is_tiff(file):
        return None
    try:
        with tifffile.TiffFile(file) as tif:
            page = tif.pages[index]
            return dict(count=len(tif.pages), axes=page.axes, shape=page.shape,
                        photo=page.photometric.name, bits=page.bitspersample,
                        extras=[e.name for e in page.extrasamples],
                        pyramid=bool(page.subifds))
    except Exception as exc:
        raise ValueError("Cannot read TIFF page metadata. Check the file and page number.") from exc


def tiff_pixels(page):
    """Decode only a YX plane, interpreting sample axes from TIFF tags."""
    photo = page.photometric
    layout = f"{photo.name}, axes {page.axes}, shape {page.shape}"
    if page.axes not in ("YX", "YXS", "SYX"):
        raise ValueError(f"Unsupported TIFF plane ({layout}). Export one 2D plane.")
    check_size((page.imagelength, page.imagewidth))
    if page.dtype is None or page.dtype.kind not in "uif" or page.dtype.itemsize > 8:
        raise ValueError(f"Unsupported TIFF sample type ({layout}).")
    if photo not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported TIFF photometric interpretation ({layout}). Export grayscale or RGB.")
    channels = 3 if photo == 2 else 1
    alpha = page.extrasamples
    if page.samplesperpixel != channels + len(alpha) or (alpha and alpha not in ((1,), (2,))):
        raise ValueError(f"Ambiguous extra samples ({layout}). Export a single channel or tag the alpha sample.")
    if photo == 0 and page.dtype.kind != "u":
        raise ValueError("White-zero TIFF needs unsigned samples with a known maximum. Export as black-zero.")
    array = page.asarray()
    if page.axes == "SYX":
        array = np.moveaxis(array, 0, -1)
    if alpha:
        values, opacity = array[..., :-1], array[..., -1:]
        if alpha == (1,):
            # Premultiplied samples cannot recover information at zero opacity.
            if array.dtype.kind not in "uf":
                raise ValueError("Associated alpha requires unsigned or floating-point samples.")
            maximum = 1 if array.dtype.kind == "f" else (1 << page.bitspersample) - 1
            values = np.divide(values.astype(float)*maximum, opacity,
                               out=np.zeros_like(values, dtype=float), where=opacity > 0)
        array = values
    if channels == 1 and array.ndim == 3:
        array = array[..., 0]
    if photo == 0:
        array = ((1 << page.bitspersample) - 1) - array
        if alpha == (1,):
            array[opacity[..., 0] == 0] = 0
    if photo == 3:
        if page.colormap is None or alpha:
            raise ValueError("A palette TIFF requires an RGB color map and no alpha.")
        array = page.colormap.T[array]
    return array


def decode(file, page_index=None):
    """Read exactly one page. Require explicit selection for multi-page files."""
    if is_tiff(file):
        with tifffile.TiffFile(file) as tif:
            if len(tif.pages) > 1 and page_index is None:
                raise ValueError("Select a TIFF page to process one plane at a time.")
            index = 0 if page_index is None else page_index
            if not 0 <= index < len(tif.pages):
                raise ValueError("TIFF page number is out of range.")
            page = tif.pages[index]
            return tiff_pixels(page), "TIFF", str(page.dtype)
    with Image.open(file, formats=["PNG", "JPEG"]) as header:
        check_size(header.size)
        if getattr(header, "n_frames", 1) != 1 or header.mode not in ("L","I;16","RGB"):
            raise ValueError("Use a single grayscale or RGB PNG/JPEG without alpha.")
        fmt = header.format
        header.verify()
    file.seek(0)
    array = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim == 3 and array.shape[-1] != 3:
        raise ValueError("Invalid image or unsupported transparency.")
    return (array[..., ::-1] if array.ndim == 3 else array), fmt, str(array.dtype)


def load_frame(file, page_index=None):
    """Compute luminance in original intensity units using Rec. 709 weights."""
    try:
        array, fmt, depth = decode(file, page_index)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Cannot decode this file. Check the format, compression and file integrity.") from exc
    rgb = array.ndim == 3
    pixels = array.astype(np.float64)
    if rgb:
        pixels = pixels @ np.array([.2126, .7152, .0722])
    if not np.isfinite(pixels).all() or np.max(abs(pixels)) > 1e30:
        raise ValueError("Invalid or out-of-range pixel values.")
    return pixels, fmt, depth, rgb


def preview(image, limit):
    """Linear display only. Clip negatives to black and the upper tail to white."""
    return np.rint(np.clip(image / limit, 0, 1)*255).astype(np.uint8)


def exports(result, limit):
    """Return lossless float64 intensity TIFF and display-scaled PNG."""
    tiff, png = BytesIO(), BytesIO()
    tifffile.imwrite(tiff, result.astype(np.float64))
    Image.fromarray(preview(result, limit)).save(png, format="PNG")
    return tiff.getvalue(), png.getvalue()
