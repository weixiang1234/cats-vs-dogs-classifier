import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from app import create_app
from classifier.data import difference_hash, distinct_indices
from classifier.model import DEFAULT_WEIGHTS, build_model, load_model, preprocess
from classifier.predict import MAX_BYTES, decode, predict
from classifier.train import configure_stage, run_epoch

EXAMPLES = Path(__file__).resolve().parents[1] / "static" / "examples"


class ClassifierTests(unittest.TestCase):
    def test_similarity_filter(self):
        example = difference_hash(Image.new("RGB", (32, 32), "white"))
        self.assertEqual(example, 0)
        candidates = [(example, 0), (0xFF, 1), (0x1FF, 1)]
        self.assertEqual(distinct_indices(candidates, [(example, 1)]), [2])

    def test_rgb_resize_and_normalization(self):
        pixels = preprocess(Image.new("L", (90, 60), 255))
        self.assertEqual(pixels.shape, (3, 224, 224))
        expected = torch.tensor([0.515 / 0.229, 0.544 / 0.224, 0.594 / 0.225])
        torch.testing.assert_close(pixels[:, 0, 0], expected)

    def test_orientation_before_resizing(self):
        image = Image.new("RGB", (40, 20))
        image.paste("white", (0, 0, 20, 20))
        exif = Image.Exif()
        exif[274] = 6
        buffer = BytesIO()
        image.save(buffer, "JPEG", exif=exif)
        pixels = decode(buffer.getvalue())
        self.assertGreater(pixels[0, 0, -1], 0)
        self.assertLess(pixels[0, -1, 0], 0)

    def test_still_formats(self):
        for fmt in ("PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                image = BytesIO()
                Image.new("RGBA", (20, 45), "red").save(image, fmt)
                self.assertEqual(decode(image.getvalue()).shape, (3, 224, 224))

    def test_model_and_training_stages(self):
        model = build_model()
        self.assertEqual((model.fc.in_features, model.fc.out_features), (512, 1))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11_177_025)
        for fine_tune, count, rates in [
            (False, 513, [1e-3]),
            (True, 8_394_241, [1e-4, 1e-5]),
        ]:
            optimizer = configure_stage(model, fine_tune)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(trainable, count)
            self.assertEqual([g["lr"] for g in optimizer.param_groups], rates)
            batch = torch.utils.data.TensorDataset(
                torch.randn(2, 3, 64, 64), torch.tensor([0, 1])
            )
            loader = torch.utils.data.DataLoader(batch, batch_size=2)
            run_epoch(model, loader, "cpu", optimizer)
            self.assertFalse(model.layer3[0].bn1.training)
            self.assertEqual(model.layer4[0].bn1.training, fine_tune)
            self.assertTrue(model.fc.training)
            run_epoch(model, loader, "cpu")
            self.assertFalse(any(layer.training for layer in model.modules()))

    def test_checkpoint_requires_correct_label_order(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.safetensors"
            with self.assertRaises(FileNotFoundError):
                load_model(path)
            path.write_bytes(b"invalid checkpoint")
            with self.assertRaises(ValueError):
                load_model(path)
            save_file({}, path, metadata={"labels": "dog,cat"})
            with self.assertRaisesRegex(ValueError, "cat,dog"):
                load_model(path)

    @torch.no_grad()
    def test_decision_boundary(self):
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1))
        model[-1].weight.zero_()
        for logit, label in [(-1, "cat"), (0, "dog"), (1, "dog")]:
            model[-1].bias.fill_(logit)
            result = predict(model, (EXAMPLES / "tabby.jpg").read_bytes())
            self.assertEqual(result["label"], label)
            self.assertAlmostEqual(sum(result["scores"].values()), 1)


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(nn.Identity()).test_client()

    def post(self, data, mime="image/jpeg"):
        return self.client.post("/predict", data=data, content_type=mime)

    def test_reject_invalid_photos(self):
        self.assertEqual(self.post(b"").status_code, 400)
        self.assertEqual(self.post(b"invalid").status_code, 400)
        self.assertEqual(self.post(b"x" * (MAX_BYTES + 1)).status_code, 413)
        self.assertEqual(self.post(b"text", "text/plain").status_code, 415)
        with patch("classifier.predict.MAX_PIXELS", 100):
            self.assertEqual(
                self.post((EXAMPLES / "grey.jpg").read_bytes()).status_code, 400
            )

    def test_reject_disguised_formats_and_animation(self):
        for fmt in ["GIF", "TIFF", "PNG"]:
            with self.subTest(fmt=fmt):
                buffer = BytesIO()
                Image.new("RGB", (12, 12)).save(
                    buffer,
                    fmt,
                    save_all=True,
                    append_images=[Image.new("RGB", (12, 12), "red")],
                )
                self.assertEqual(self.post(buffer.getvalue()).status_code, 400)

    def test_loopback_host_and_page(self):
        self.assertEqual(
            self.client.get("/", base_url="http://example.com").status_code, 400
        )
        self.assertIn(b"Choose photo", self.client.get("/").data)

    @unittest.skipUnless(
        DEFAULT_WEIGHTS.exists(), "Train the model to verify the four photos"
    )
    def test_real_predictions(self):
        client = create_app(load_model()).test_client()
        for stem, expected in [
            ("tabby", "cat"),
            ("grey", "cat"),
            ("collie", "dog"),
            ("retriever", "dog"),
        ]:
            with self.subTest(photo=stem):
                photo = (EXAMPLES / f"{stem}.jpg").read_bytes()
                response = client.post(
                    "/predict", data=photo, content_type="image/jpeg"
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertEqual(response.json["label"], expected)
                self.assertGreater(response.json["scores"][expected], 0.5)
