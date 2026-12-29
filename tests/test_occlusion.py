"""改圖方法（experiments/occlusion/perturb.py）的單元測試：不需要模型權重。"""

import unittest

import numpy as np

from experiments.occlusion.perturb import (
    FILLS,
    blur_image,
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
    def test_only_masked_pixels_change_and_input_untouched(self):
        rgb, m = _image(), _mask()
        before = rgb.copy()
        for fill in FILLS:
            with self.subTest(fill=fill):
                out = occlude(rgb, m, fill)
                np.testing.assert_array_equal(out[~m], rgb[~m])
                self.assertTrue((out[m] != rgb[m]).any())
                self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, before)

    def test_gray_value(self):
        self.assertTrue(np.all(occlude(_image(), _mask(), "127")[_mask()] == 127))

    def test_ring_and_inpaint_use_surrounding_colour(self):
        m, colour = _mask(), (10, 120, 200)
        rgb = np.full((*m.shape, 3), colour, dtype=np.uint8)
        rgb[m] = 255
        self.assertTrue((occlude(rgb, m, "ring")[m] == colour).all())
        # inpaint 有捨入誤差；RGB 順序弄反時會差 190。
        self.assertLessEqual(np.abs(occlude(rgb, m, "inpaint")[m].astype(int) - colour).max(), 5)

    def test_precomputed_blur_gives_same_result(self):
        rgb, m = _image(), _mask()
        np.testing.assert_array_equal(occlude(rgb, m, "blur12"), occlude(rgb, m, "blur12", blur_image(rgb)))

    def test_bad_inputs_rejected(self):
        rgb = _image()
        for mask, fill in ((np.zeros((3, 3), dtype=bool), "127"), (_mask().astype(np.uint8), "127"),
                           (_mask(), "unknown"), (np.zeros(rgb.shape[:2], dtype=bool), "127"),
                           (np.ones(rgb.shape[:2], dtype=bool), "ring")):
            with self.assertRaises(ValueError):
                occlude(rgb, mask, fill)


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
        out = smooth_edit(rgb, feather_alpha(m), "frequency")
        np.testing.assert_array_equal(out[~m], rgb[~m])

    def test_inside_changes_for_noisy_input_both_methods(self):
        rgb, m = _image(), _mask()
        a = feather_alpha(m)
        for method in ("frequency", "bilateral"):
            out = smooth_edit(rgb, a, method)
            self.assertFalse(np.array_equal(out[m], rgb[m]), method)

    def test_stronger_setting_changes_more(self):
        rgb, a = _image(), feather_alpha(_mask())
        change = [np.abs(smooth_edit(rgb, a, "frequency", s).astype(int) - rgb).mean()
                  for s in ("light", "medium", "strong")]
        self.assertTrue(0 < change[0] < change[1] < change[2])

    def test_deterministic_and_shape_dtype(self):
        rgb, m = _image(), _mask()
        a = feather_alpha(m)
        out1 = smooth_edit(rgb, a, "frequency")
        out2 = smooth_edit(rgb, a, "frequency")
        np.testing.assert_array_equal(out1, out2)
        self.assertEqual(out1.shape, rgb.shape)
        self.assertEqual(out1.dtype, np.uint8)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            smooth_edit(_image(), feather_alpha(_mask()), "gaussian")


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


if __name__ == "__main__":
    unittest.main()
