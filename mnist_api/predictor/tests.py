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
BLANK = canvas_data_url()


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


class RequestValidationTests(ApiTestCase):
    ENDPOINTS = ("predict_digit", "correct_digit", "explain_digit")

    def test_predicts_drawn_digit(self):
        res = self.post("predict_digit", {"image": SEVEN})

        self.assertEqual(res.status_code, 200)
        predictions = res.json()["predictions"]
        self.assertEqual(len(predictions), 3)
        self.assertEqual(predictions[0]["digit"], 7)

    def test_rejects_unusable_images(self):
        for image in (BLANK, "not-a-data-url", "data:image/png;base64,AAAA", 42):
            for endpoint in self.ENDPOINTS:
                with self.subTest(endpoint=endpoint, image=str(image)[:30]):
                    res = self.post(endpoint, {"image": image, "label": 7})
                    self.assertEqual(res.status_code, 400)
                    self.assertIn("error", res.json())

    def test_rejects_malformed_json(self):
        for endpoint in self.ENDPOINTS:
            for body in ("not json", "[1, 2]"):
                with self.subTest(endpoint=endpoint, body=body):
                    res = self.client.post(
                        f"/api/{endpoint}/", data=body, content_type="application/json"
                    )
                    self.assertEqual(res.status_code, 400)

    def test_rejects_non_integer_deactivated_neurons(self):
        for neurons in (["a"], [1.5], "3", [True]):
            with self.subTest(neurons=neurons):
                res = self.post("explain_digit", {"image": SEVEN, "deactivate_neurons": neurons})
                self.assertEqual(res.status_code, 400)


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

    def test_reset_discards_corrections(self):
        original = self.probabilities(SEVEN)
        self.post("correct_digit", {"image": SEVEN, "label": 3})
        self.assertFalse(np.allclose(self.probabilities(SEVEN), original))

        res = self.post("reset_model", {})

        self.assertEqual(res.status_code, 200)
        np.testing.assert_allclose(self.probabilities(SEVEN), original)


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

    def test_explanations_describe_network_without_deactivated_neurons(self):
        baseline = self.explain()
        top = baseline["top_neurons_ig_idx"]

        ablated = self.explain(deactivate_neurons=top)

        self.assertEqual([ablated["neuron_ig"][n] for n in top], [0.0] * len(top))
        self.assertTrue(set(top).isdisjoint(ablated["top_neurons_ig_idx"]))
        for key in ("pixel_heatmap", "pixel_ig"):
            with self.subTest(key=key):
                self.assertFalse(np.allclose(ablated[key], baseline[key]))


class IntegratedGradientsTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        _, self.X = ml_model.preprocess_canvas_image(SEVEN)

    def logit_gain(self, deactivate):
        mask = np.ones(ml_model.W1.shape[1])
        mask[list(deactivate)] = 0.0

        def logits(X):
            hidden = ml_model.relu(X @ ml_model.W1 + ml_model.b1) * mask
            return (hidden @ ml_model.W2 + ml_model.b2)[0]

        target = int(np.argmax(logits(self.X)))
        return logits(self.X)[target] - logits(np.zeros_like(self.X))[target]

    def test_attributions_sum_to_logit_difference(self):
        top = ml_model.integrated_gradients(self.X)["top_neurons_idx"].tolist()

        for deactivate in ((), top):
            with self.subTest(deactivate=deactivate):
                result = ml_model.integrated_gradients(self.X, deactivate=deactivate)
                expected = self.logit_gain(deactivate)

                self.assertAlmostEqual(result["pixel_ig"].sum(), expected, delta=0.05)
                self.assertAlmostEqual(result["neuron_ig"].sum(), expected, places=6)

    def test_top_neuron_maps_are_normalised(self):
        for neuron_map in ml_model.integrated_gradients(self.X)["top_neurons_ig_maps"]:
            self.assertAlmostEqual(neuron_map.min(), 0.0)
            self.assertAlmostEqual(neuron_map.max(), 1.0, places=5)
