"""區域與隨機對照位置（experiments/occlusion/regions.py）的單元測試：使用合成的 68 點，不需要人臉偵測。"""

import unittest

import numpy as np

from experiments.features.skin import SkinROI
from experiments.occlusion import regions as rg
from experiments.occlusion.roi import build_masks, load_config

H = W = 300
CFG = load_config()


def _landmarks():
    """正面臉的簡化 68 點。"""
    t = np.linspace(np.pi, 0, 17)
    jaw = np.c_[150 + 80 * np.cos(t), 140 + 100 * np.sin(t)]
    brows = np.r_[np.c_[np.linspace(85, 135, 5), [122, 116, 114, 116, 120]],
                  np.c_[np.linspace(165, 215, 5), [120, 116, 114, 116, 122]]]
    nose = np.r_[np.c_[np.full(4, 150), np.linspace(140, 175, 4)], np.c_[np.linspace(138, 162, 5), [180, 183, 185, 183, 180]]]

    def ring(cx, cy, rx, ry, n):
        a = np.linspace(np.pi, 3 * np.pi, n, endpoint=False)
        return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)]
    return np.r_[jaw, brows, nose, ring(115, 140, 14, 6, 6), ring(185, 140, 14, 6, 6),
                 ring(150, 208, 24, 9, 12), ring(150, 208, 16, 4, 8)]


def _regions():
    landmarks = _landmarks()
    roi = SkinROI("s", landmarks, build_masks(landmarks, CFG, H, W), None)
    rgb = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    visible = np.zeros((H, W), dtype=bool)
    visible[60:240, 70:230] = True
    return rg.build_regions(rgb, roi, visible, CFG), rg.face_area(roi)


class RegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions, cls.face = _regions()

    def test_all_nine_regions(self):
        self.assertEqual(set(self.regions), {"eyes", "mouth", "nose", "forehead", "cheeks", "left_half", "right_half",
                                             "skin", "background"})

    def test_geometry(self):
        r = self.regions
        np.testing.assert_array_equal(r["left_half"] | r["right_half"], self.face)
        self.assertFalse((r["left_half"] & r["right_half"]).any())
        self.assertLess(np.nonzero(r["left_half"])[1].max(), np.nonzero(r["right_half"])[1].min())
        self.assertTrue(r["nose"][165, 150])
        self.assertFalse((r["forehead"] & self.face).any())   # 臉部範圍只到眉毛
        self.assertFalse((r["skin"] & r["background"]).any())

    def test_forehead_omitted_when_not_visible(self):
        landmarks = _landmarks()
        roi = SkinROI("s", landmarks, build_masks(landmarks, CFG, H, W), None)
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        regions = rg.build_regions(rgb, roi, np.zeros((H, W), dtype=bool), CFG)
        self.assertNotIn("forehead", regions)
        self.assertIsNone(rg.smoothing_weights(regions, 300))


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions, cls.face = _regions()
        cls.kinds = {"eyes": ["real", "ctl", "in", "out"], "nose": ["real", "ctl", "in", "out"],
                     "forehead": ["real", "in", "out"], "left_half": ["real", "ctl"], "skin": ["real"]}

    def test_position_shape_and_overlap(self):
        for i in range(5):
            placed = rg.place_masks(self.regions, self.face, f"s{i}", CFG, self.kinds)
            self.assertEqual({k for k in placed if k[1] == "real"}, {(r, "real") for r in self.kinds})
            for (region, kind), mask in placed.items():
                real = self.regions[region]
                self.assertEqual(mask.sum(), real.sum())
                if kind == "real":
                    np.testing.assert_array_equal(mask, real)
                    continue
                if kind == "in":
                    self.assertGreaterEqual(self.face[mask].mean(), rg.INSIDE_MIN)
                if kind == "out":
                    self.assertLessEqual(self.face[mask].mean(), rg.OUTSIDE_MAX)
                if (region, kind) != ("eyes", "out"):   # 眼、嘴的臉外位置不檢查重疊
                    self.assertFalse((mask & real).any(), (region, kind))
                ys, xs = np.nonzero(mask)
                ry, rx = np.nonzero(real)
                np.testing.assert_array_equal(ys - ys.min(), ry - ry.min())
                np.testing.assert_array_equal(xs - xs.min(), rx - rx.min())

    def test_reproducible_and_depends_on_sample(self):
        a, b, c = (rg.place_masks(self.regions, self.face, s, CFG, self.kinds) for s in ("s1", "s1", "s2"))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertTrue((a["nose", "in"] != c["nose", "in"]).any())
        seeds = {rg.control_seed("s1", r, k) for r in ("eyes", "nose") for k in ("ctl", "in", "out")}
        self.assertEqual(len(seeds), 6)

    def test_none_when_no_room(self):
        rng = np.random.default_rng(0)
        self.assertIsNone(rg.shift_mask(self.face, self.face, "in", rng, max_tries=50))
        everywhere = np.ones_like(self.face)
        self.assertIsNone(rg.shift_mask(self.regions["eyes"], everywhere, "out", rng, max_tries=50))


if __name__ == "__main__":
    unittest.main()
