import unittest

import numpy as np

from src.comparison import background, difference, display_pixels, map_figure
from src.final_pipeline import correct_background
from src.image_io import preview


class ComparisonTests(unittest.TestCase):
    def test_signed_map(self):
        a = np.array([[1, 30, 12]], dtype=np.uint16)
        b = np.array([[11, 3, 12]], dtype=np.uint16)
        delta = difference(a, b)
        np.testing.assert_array_equal(delta, [[-10, 27, 0]])
        fig = map_figure(delta, True, (8, 10), (5, 5))
        self.assertEqual(fig.axes[0].images[0].get_clim(), (-27, 27))
        self.assertEqual(len(fig.axes), 2)

    def test_common_window(self):
        a = np.arange(256, dtype=float).reshape(16,16)
        saved = a.copy()
        np.testing.assert_array_equal(display_pixels(a, 250, 0, 1),preview(a,250))
        roi = np.s_[5:10,1:7]
        np.testing.assert_array_equal(display_pixels(a[roi],250,20,2),
                                      display_pixels(a,250,20,2)[roi])
        np.testing.assert_array_equal(a,saved)

    def test_background_is_pre_clipping(self):
        image = np.random.default_rng(10).uniform(0, 1000, size=(80,96))
        for name in ("global","row","rolling"):
            estimate = background(image,name)
            np.testing.assert_array_equal(correct_background(image,name),
                                          np.maximum(image-estimate,0))
