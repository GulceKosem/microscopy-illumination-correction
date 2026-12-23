"""Exercise the file reader with actual on-disk TIFF encodings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from streamlit.testing.v1 import AppTest

from src.image_io import load_frame, tiff_metadata
from src.adaptive_correction import general


class TiffTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "external.tiff"
        self.x = np.arange(80*96, dtype=np.uint16).reshape(80,96)*8

    def read(self, values, **kwargs):
        tifffile.imwrite(self.path, values, **kwargs)
        with self.path.open("rb") as file:
            return load_frame(file)

    def test_grayscale(self):
        for dtype in ("uint8", "uint16"):
            x = self.x.astype(dtype)
            for photo in ("miniswhite","minisblack"):
                for codec in (None, "lzw", "deflate"):
                    with self.subTest(dtype=dtype, photo=photo, codec=codec):
                        pixels, _, depth, rgb = self.read(x, photometric=photo, compression=codec)
                        self.assertEqual(depth, dtype)
                        self.assertFalse(rgb)
                        expected = np.iinfo(dtype).max-x if photo=="miniswhite" else x
                        np.testing.assert_array_equal(pixels, expected)
                        self.assertTrue(np.isfinite(general(pixels)[0]).all())

    def test_rgb_and_alpha(self):
        for dtype in ("uint8", "uint16"):
            x = self.x.astype(dtype)
            for planar in ("contig","separate"):
                for alpha in (False,True):
                    channels = [x,x//2,x//4]
                    if alpha:
                        channels.append(np.zeros_like(x))
                    rgb = np.stack(channels,axis=-1 if planar=="contig" else 0)
                    pixels = self.read(rgb, photometric="rgb", planarconfig=planar)[0]
                    np.testing.assert_allclose(pixels, x*.2126+(x//2)*.7152+(x//4)*.0722)

    def test_gray_alpha_and_associated(self):
        x = self.x
        gray = np.stack([x, x//2],axis=-1)
        pixels = self.read(gray,photometric="minisblack",extrasamples="unassalpha")[0]
        np.testing.assert_array_equal(x,pixels)
        rgba = np.full((80,96,4),85,dtype=np.uint8)
        rgba[0,0] = 0
        pixels = self.read(rgba,photometric="rgb",extrasamples="assocalpha")[0]
        self.assertEqual(pixels[0,0],0)
        np.testing.assert_allclose(pixels[1:],255)
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            self.read(gray,photometric="minisblack",extrasamples="unspecified")

    def test_palette(self):
        cmap = np.zeros((3,256),dtype=np.uint16)
        cmap[1] = np.arange(256)*257
        x = self.x.astype("uint8")
        pixels = self.read(x,photometric="palette",colormap=cmap)[0]
        np.testing.assert_allclose(pixels,cmap[1,x]*.7152)

    @patch("src.adaptive_correction.field",side_effect=AssertionError)
    def test_stack_ui(self, _):
        stack = np.stack([self.x,self.x//2])
        tifffile.imwrite(self.path,stack,photometric="minisblack",metadata={"axes":"ZYX"})
        with self.path.open("rb") as file:
            self.assertEqual(tiff_metadata(file)["count"],2)
            np.testing.assert_array_equal(load_frame(file,1)[0],stack[1])
            with self.assertRaisesRegex(ValueError,"out of range"):
                load_frame(file,2)
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
        app.file_uploader[0].upload("external.tiff", self.path.read_bytes(),"image/tiff").run()
        self.assertFalse(app.exception or app.error)
        app.number_input[0].set_value(2).run()
        self.assertTrue(any("page 2" in x.value for x in app.caption))
        self.assertFalse(app.exception or app.error)
        app.file_uploader[0].clear().run()
        app.file_uploader[0].upload("broken.tif", b"IIbroken","image/tiff").run()
        self.assertIn("Image read error",app.error[0].value)

    @patch("src.adaptive_correction.field", side_effect=ValueError("Field geometry mismatch"))
    def test_dataset_calibration_error(self, _):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),
                                default_timeout=60).run()
        app.radio[0].set_value("Calibrated Dataset Correction").run()
        self.assertFalse(app.exception)
        self.assertIn("Dataset calibration error", app.error[0].value)
        self.assertIn("Field geometry mismatch", app.error[0].value)
