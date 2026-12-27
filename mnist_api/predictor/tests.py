import base64
import io
import json

import numpy as np
from django.test import SimpleTestCase
from PIL import Image, ImageDraw

from . import ml_model

WEIGHT_NAMES = ("W1", "b1", "W2", "b2")


def canvas_data_url(strokes=()):
    """Builds a 280x280 canvas PNG data URL like the React canvas sends."""
    img = Image.new("RGBA", (280, 280), (0, 0, 0, 255))
    pen = ImageDraw.Draw(img)
    for stroke in strokes:
        pen.line(stroke, fill="white", width=15)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


SEVEN = canvas_data_url([[(70, 60), (210, 60)], [(210, 60), (120, 230)]])


class ApiTestCase(SimpleTestCase):
    def setUp(self):
        saved = {name: getattr(ml_model, name).copy() for name in WEIGHT_NAMES}
        self.addCleanup(lambda: [setattr(ml_model, n, w) for n, w in saved.items()])

    def post(self, endpoint, body):
        return self.client.post(
            f"/api/{endpoint}/", data=json.dumps(body), content_type="application/json"
        )

    def probabilities(self, data_url):
        _, X = ml_model.preprocess_canvas_image(data_url)
        return ml_model.softmax(
            ml_model.relu(X @ ml_model.W1 + ml_model.b1) @ ml_model.W2 + ml_model.b2
        )[0]


class CorrectDigitTests(ApiTestCase):
    def test_training_moves_model_towards_label(self):
        before = self.probabilities(SEVEN)[3]

        res = self.post("correct_digit", {"image": SEVEN, "label": 3})

        self.assertEqual(res.status_code, 200)
        after = self.probabilities(SEVEN)
        self.assertGreater(after[3], before)
        self.assertEqual(res.json()["new_prediction"], int(np.argmax(after)))

    def test_rejects_invalid_labels_without_training(self):
        before = ml_model.W2.copy()

        for label in (None, -1, 10, "7", 7.5, True):
            with self.subTest(label=label):
                res = self.post("correct_digit", {"image": SEVEN, "label": label})
                self.assertEqual(res.status_code, 400)

        np.testing.assert_array_equal(ml_model.W2, before)


class ExplainDigitTests(ApiTestCase):
    def explain(self, **extra):
        res = self.post("explain_digit", {"image": SEVEN, **extra})
        self.assertEqual(res.status_code, 200)
        return res.json()["explanation"]

    def test_deactivating_neurons_changes_output_probabilities(self):
        baseline = self.explain()
        top = baseline["top_neurons"]

        ablated = self.explain(deactivate_neurons=top)

        activations = ablated["hidden_activations"][0]
        self.assertEqual([activations[n] for n in top], [0.0] * len(top))
        self.assertTrue(set(top).isdisjoint(ablated["top_neurons"]))
        predicted = baseline["predicted_class"]
        self.assertLess(
            ablated["output_probs"][0][predicted], baseline["output_probs"][0][predicted]
        )
        self.assertAlmostEqual(sum(ablated["output_probs"][0]), 1.0)
