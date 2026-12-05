"""HSIANG 擾動函式的單元測試：不需要模型權重。"""

import unittest

import numpy as np

from experiments.occlusion.perturb import apply_perturbation, occlude, smooth


def _image(seed: int = 0, shape=(32, 40)) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


def _mask(shape=(32, 40)) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[5:15, 8:20] = True
    return m


class OcclusionTests(unittest.TestCase):
    def test_outside_mask_unchanged(self):
        rgb, m = _image(), _mask()
        out = occlude(rgb, m, fill=127)
        np.testing.assert_array_equal(out[~m], rgb[~m])
        self.assertTrue(np.all(out[m] == 127))

    def test_empty_mask_returns_identical_copy(self):
        rgb = _image()
        out = occlude(rgb, np.zeros(rgb.shape[:2], dtype=bool), fill=127)
        np.testing.assert_array_equal(out, rgb)
        self.assertIsNot(out, rgb)

    def test_does_not_modify_input(self):
        rgb, m = _image(), _mask()
        before = rgb.copy()
        occlude(rgb, m, fill=0)
        np.testing.assert_array_equal(rgb, before)


class SmoothTests(unittest.TestCase):
    def test_outside_mask_unchanged(self):
        rgb, m = _image(), _mask()
        out = smooth(rgb, m, sigma=2.0)
        np.testing.assert_array_equal(out[~m], rgb[~m])

    def test_inside_mask_is_changed_for_noisy_input(self):
        rgb, m = _image(), _mask()
        out = smooth(rgb, m, sigma=2.0)
        self.assertFalse(np.array_equal(out[m], rgb[m]))

    def test_deterministic(self):
        rgb, m = _image(), _mask()
        np.testing.assert_array_equal(smooth(rgb, m, 1.5), smooth(rgb, m, 1.5))

    def test_shape_and_dtype_preserved(self):
        rgb, m = _image(), _mask()
        out = smooth(rgb, m, 1.0)
        self.assertEqual(out.shape, rgb.shape)
        self.assertEqual(out.dtype, np.uint8)


class DispatchTests(unittest.TestCase):
    def test_dispatch_matches_direct_call(self):
        rgb, m = _image(), _mask()
        np.testing.assert_array_equal(
            apply_perturbation(rgb, m, "occlude", fill=127), occlude(rgb, m, 127)
        )
        np.testing.assert_array_equal(
            apply_perturbation(rgb, m, "smooth", sigma=2.0), smooth(rgb, m, 2.0)
        )

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            apply_perturbation(_image(), _mask(), "blur_hard", sigma=1.0)

    def test_wrong_parameter_rejected(self):
        with self.assertRaises(ValueError):
            apply_perturbation(_image(), _mask(), "occlude", sigma=1.0)
        with self.assertRaises(ValueError):
            apply_perturbation(_image(), _mask(), "smooth")

    def test_bad_inputs_rejected(self):
        rgb = _image()
        with self.assertRaises(ValueError):
            occlude(rgb, np.zeros((3, 3), dtype=bool), fill=0)
        with self.assertRaises(ValueError):
            occlude(rgb, _mask().astype(np.uint8), fill=0)
        with self.assertRaises(ValueError):
            occlude(rgb, _mask(), fill=300)
        with self.assertRaises(ValueError):
            smooth(rgb, _mask(), sigma=0)


if __name__ == "__main__":
    unittest.main()
