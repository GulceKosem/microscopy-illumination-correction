import unittest
from pathlib import Path
from io import BytesIO
import numpy as np
import tifffile
from streamlit.testing.v1 import AppTest

from src.image_io import load_frame
from src.adaptive_correction import correct
from src.distortion_detection import detect, synthetic_cases
from src.final_evaluation import metrics


class System(unittest.TestCase):
    def test_ridges(self):
        gradient = np.broadcast_to(np.arange(512)[:, None]*.02, (512,512))
        cases = dict(synthetic_cases(gradient))
        for case, method in [("Constant","global"), ("No Added Distortion","global"),
                             ("Horizontal Band","row"), ("Irregular Band","rolling")]:
            self.assertEqual(detect(cases[case])["method"], method)
        self.assertTrue(detect(np.zeros_like(gradient))["uncertain"])

    def test_tiff(self):
        for shape in [(512,512), (10,10), (2,512,512)]:
            data = BytesIO()
            tifffile.imwrite(data, np.zeros(shape, dtype="u2"))
            data.seek(0)
            if len(shape)==2 and shape[0]==512:
                self.assertEqual(load_frame(data)[0].shape, shape)
            else:
                with self.assertRaises(ValueError):
                    load_frame(data)
        with self.assertRaises(ValueError):
            load_frame(BytesIO(b"invalid"))
        with self.assertRaises(ValueError):
            correct(np.full((512,512), np.nan), "Cy3")

    def test_metrics(self):
        mask = np.array([True,True,False])
        self.assertEqual(metrics(np.array([1,3,99]),mask,2)["reduction_pct"],50)

    def test_interface(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),
                                default_timeout=90).run()
        app.radio[0].set_value("Calibrated Dataset Correction").run()
        app.selectbox[1].select(15).run()
        self.assertIn("Rolling Ball", app.subheader[0].value)
        app.radio[1].set_value("Manual").run()
        app.selectbox[2].select("row").run()
        self.assertIn("Row-Based", app.subheader[0].value)
        self.assertFalse(app.exception or app.error)
