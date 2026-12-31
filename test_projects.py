from pathlib import Path
import unittest
import pandas as pd
import numpy as np
from housing.train import features as homes, AREA
from blood.train import features as donors
from digits.train import pixels
from sales.train import features as purchases
from music.recommend import rank

class ModelTests(unittest.TestCase):
    def test_pixels(self):
        self.assertEqual(pixels(np.full((2, 28, 28), 255)).shape, (2, 784))
        self.assertEqual(pixels(np.full((1, 28, 28), 255)).max(), 1)

    def test_bad_image(self):
        for array in [np.zeros((1, 3, 3)), np.full((1, 28, 28), -1)]:
            with self.assertRaises(ValueError):
                pixels(array)

    def test_neighborhood(self):
        rows = pd.read_csv("housing/example.csv")
        rows[AREA] = [70000, 3, 2, 0.8]
        self.assertTrue(set(AREA).issubset(homes(rows, True)))
        rows.loc[0, "crime_rate"] = -1
        with self.assertRaises(ValueError):
            homes(rows, True)

    def test_studio(self):
        rows = pd.read_csv("housing/example.csv")
        rows["bedrooms"] = 0
        self.assertTrue(np.isfinite(homes(rows)).all().all())

    def test_donor(self):
        rows = pd.read_csv("blood/example.csv")
        self.assertAlmostEqual(donors(rows).rate.iloc[0], 5/15)
        rows.loc[0, "recency"] = 99
        with self.assertRaises(ValueError):
            donors(rows)

    def test_unseen_customer(self):
        rows = pd.read_csv("sales/example.csv")
        history = {"mean": 45}
        for col in ["User_ID", "Product_ID"]:
            history[col] = pd.DataFrame({"mean": [80], "size": [2]}, index=[rows[col][0]])
        x = purchases(rows, history)
        self.assertEqual(x.User_ID_mean.tolist(), [80, 45])
        self.assertEqual(x.Product_ID_count.tolist(), [2, 0])
        self.assertFalse(x.isna().any().any())

    def setUp(self):
        self.items = pd.read_csv("music/catalog.csv")
        self.history = pd.read_csv("music/history.csv")

    def test_seen(self):
        rec = rank(self.items, self.history, "u1")
        self.assertFalse(set(rec.index) & set(self.history.query("user=='u1'").track))

    def test_cold_start(self):
        rec = rank(self.items, self.history, "new", ["folk"])
        self.assertEqual(rec.genre.iloc[0], "folk")

    def test_bad_history(self):
        self.history.loc[0, "plays"] = -1
        with self.assertRaises(ValueError):
            rank(self.items, self.history, "u1")


@unittest.skipUnless(Path("models/digits.joblib").exists(), "Run python -m digits.train first")
class DigitIntegrationTest(unittest.TestCase):
    def test_centered_seven(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import joblib
        from digits.train import predict
        text = StringIO()
        with redirect_stdout(text):
            predict(joblib.load("models/digits.joblib"), "digits/seven.png")
        self.assertIn("Digit 7", text.getvalue())
