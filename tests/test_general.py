import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image
from src.image_io import load_frame, exports, preview
from src.adaptive_correction import general, correct, sample
from src.distortion_detection import synthetic_cases


class GeneralTests(unittest.TestCase):
    def test_formats(self):
        for fmt, dtype in [("PNG","uint16"), ("PNG","uint8"), ("JPEG","uint8"),
                           ("TIFF","uint16"), ("TIFF","uint8")]:
            raw = np.arange(120*180).reshape(120,180).astype(dtype)
            buffer = BytesIO()
            Image.fromarray(raw).save(buffer, format=fmt)
            pixels, kind, depth, rgb = load_frame(buffer)
            self.assertEqual((kind,depth,rgb), (fmt,dtype,False))
            if fmt != "JPEG":
                np.testing.assert_array_equal(raw, pixels)
            corrected, _ = general(pixels)
            data, png = exports(corrected, 100)
            np.testing.assert_array_equal(tifffile.imread(BytesIO(data)),corrected)
            np.testing.assert_array_equal(Image.open(BytesIO(png)),preview(corrected,100))

    def test_color(self):
        for fmt in ["TIFF","PNG"]:
            buf = BytesIO()
            Image.new("RGB",(90,100),(100,0,0)).save(buf, format=fmt)
            np.testing.assert_allclose(load_frame(buf)[0],21.26)

    @patch("src.adaptive_correction.field", side_effect=AssertionError)
    def test_channel_free(self, _):
        cases = dict(synthetic_cases(np.zeros((256,320))))
        for case, method in [("Constant","global"),("Horizontal Band","row"),("Irregular Band","rolling")]:
            self.assertEqual(general(cases[case])[1]["method"],method)
        out, info = general(cases["Horizontal Band"],"global",True)
        self.assertEqual(info["method"],"global")
        self.assertTrue(np.isfinite(out).all())

    def test_dataset(self):
        for channel in ("Cy3","DAPI","FITC"):
            image, _ = correct(sample(channel,4),channel)
            self.assertTrue(np.isfinite(image).all())
        with self.assertRaises(ValueError):
            correct(np.zeros((512,511)), "Cy3")
