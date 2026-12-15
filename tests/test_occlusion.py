"""擾動函式（experiments/occlusion/perturb.py）的單元測試：不需要模型權重。"""

import unittest

import numpy as np

from experiments.occlusion.perturb import (
    apply_perturbation,
    feather_alpha,
    match_background_alpha,
    occlude,
    smooth_edit,
)


def _image(seed: int = 0, shape=(40, 48)) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


def _mask(shape=(40, 48)) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[4:34, 6:40] = True
    return m


class OcclusionTests(unittest.TestCase):
    def test_outside_mask_unchanged_and_inside_filled(self):
        rgb, m = _image(), _mask()
        out = occlude(rgb, m, fill=127)
        np.testing.assert_array_equal(out[~m], rgb[~m])
        self.assertTrue(np.all(out[m] == 127))

    def test_empty_mask_returns_identical_copy(self):
        rgb = _image()
        out = occlude(rgb, np.zeros(rgb.shape[:2], dtype=bool), fill=127)
        np.testing.assert_array_equal(out, rgb)
        self.assertIsNot(out, rgb)

    def test_bad_inputs_rejected(self):
        rgb = _image()
        with self.assertRaises(ValueError):
            occlude(rgb, np.zeros((3, 3), dtype=bool), fill=0)
        with self.assertRaises(ValueError):
            occlude(rgb, _mask().astype(np.uint8), fill=0)
        with self.assertRaises(ValueError):
            occlude(rgb, _mask(), fill=300)


class FeatherTests(unittest.TestCase):
    def test_zero_outside_and_ramps_to_one_inside(self):
        m = _mask()
        a = feather_alpha(m)
        self.assertTrue(np.all(a[~m] == 0))
        self.assertTrue(np.all(a[m] >= 0) and np.all(a[m] <= 1))
        self.assertEqual(float(a[20, 22]), 1.0)  # 深處為 1
        self.assertEqual(float(a[4, 22]), 0.0)  # 邊界那一列（距外側 1 像素）為 0，與 DA 公式相同
        self.assertTrue(0 < float(a[5, 22]) < 1)  # 往內第二列開始上升


class SmoothTests(unittest.TestCase):
    def test_outside_alpha_zero_leaves_pixels_identical(self):
        rgb, m = _image(), _mask()
        out = smooth_edit(rgb, feather_alpha(m), "frequency", amount=1.0)
        np.testing.assert_array_equal(out[~m], rgb[~m])

    def test_inside_changes_for_noisy_input_both_methods(self):
        rgb, m = _image(), _mask()
        a = feather_alpha(m)
        for method in ("frequency", "bilateral"):
            out = smooth_edit(rgb, a, method, amount=1.0)
            self.assertFalse(np.array_equal(out[m], rgb[m]), method)

    def test_zero_amount_is_identity(self):
        rgb, m = _image(), _mask()
        out = smooth_edit(rgb, feather_alpha(m), "bilateral", amount=0.0)
        np.testing.assert_array_equal(out, rgb)

    def test_deterministic_and_shape_dtype(self):
        rgb, m = _image(), _mask()
        a = feather_alpha(m)
        out1 = smooth_edit(rgb, a, "frequency", amount=1.0)
        out2 = smooth_edit(rgb, a, "frequency", amount=1.0)
        np.testing.assert_array_equal(out1, out2)
        self.assertEqual(out1.shape, rgb.shape)
        self.assertEqual(out1.dtype, np.uint8)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            smooth_edit(_image(), feather_alpha(_mask()), "gaussian", amount=1.0)


class MatchTests(unittest.TestCase):
    def test_background_weights_match_skin_distribution(self):
        m = _mask()
        alpha = feather_alpha(m)
        eligible = np.zeros_like(m)
        eligible[:, :] = True
        eligible &= ~m
        matched = match_background_alpha(alpha, eligible)
        self.assertIsNotNone(matched)
        np.testing.assert_array_equal(np.sort(matched[matched > 0]), np.sort(alpha[alpha > 0]))
        self.assertTrue(np.all(matched[~eligible] == 0))

    def test_returns_none_when_background_too_small(self):
        m = _mask()
        alpha = feather_alpha(m)
        eligible = np.zeros_like(m)
        eligible[0, 0] = True
        self.assertIsNone(match_background_alpha(alpha, eligible))


class DispatchTests(unittest.TestCase):
    def test_occlude_dispatch(self):
        rgb, m = _image(), _mask()
        np.testing.assert_array_equal(apply_perturbation(rgb, m, "occlude", fill=127),
                                      occlude(rgb, m, 127))

    def test_smooth_must_use_smooth_edit(self):
        with self.assertRaises(ValueError):
            apply_perturbation(_image(), _mask(), "frequency", amount=1.0)


if __name__ == "__main__":
    unittest.main()
