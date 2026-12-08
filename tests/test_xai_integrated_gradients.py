import importlib.util
import unittest

import numpy as np

from experiments.xai.integrated_gradients import integrated_gradients, project_attribution


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class IntegratedGradientsTests(unittest.TestCase):
    def test_linear_target_has_signed_attributions_and_exact_completeness(self):
        import torch

        class LinearDetector:
            def preprocess_tensor(self, image):
                return torch.from_numpy(image).permute(2, 0, 1)[None].float()

            def forward_logits(self, tensor):
                weights = tensor.new_tensor([2, -3, 1])[None, :, None, None]
                return (tensor * weights).sum(dim=(1, 2, 3))

        image = np.tile(np.array([30, 20, 10], dtype=np.uint8), (2, 3, 1))
        native, row = integrated_gradients(
            LinearDetector(), image, baseline="black", steps=5, batch_size=2
        )
        expected = torch.tensor([60, -60, 10])[:, None, None].expand(3, 2, 3)
        torch.testing.assert_close(native, expected.float())
        self.assertAlmostEqual(row["completeness_residual"], 0, places=4)

    def test_univfd_projection_keeps_crop_at_source_coordinates(self):
        import torch
        from torchvision.transforms.functional import center_crop

        for height, width in ((256, 256), (231, 235), (221, 227)):
            with self.subTest(height=height, width=width):
                frame = torch.arange(1, 1 + height * width).reshape(1, height, width).float()
                crop = center_crop(frame, [224, 224])
                projected, (x0, y0, x1, y1) = project_attribution(
                    "univfd", crop, (height, width, 3)
                )
                expected = torch.zeros_like(frame[0])
                expected[y0:y1, x0:x1] = frame[0, y0:y1, x0:x1]
                np.testing.assert_array_equal(projected, expected.numpy())
