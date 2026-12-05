"""第 3 步（experiments/occlusion/run.py）的單元測試：不需要模型權重或人臉偵測。"""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.occlusion import run as occ


def _masks(shape=(32, 40)):
    m = {}
    base = np.zeros(shape, dtype=bool)
    m["eyes"] = base.copy(); m["eyes"][6:9, 6:14] = True
    m["mouth"] = base.copy(); m["mouth"][20:24, 12:24] = True
    m["cheeks"] = base.copy(); m["cheeks"][14:18, 2:8] = True
    m["forehead"] = base.copy(); m["forehead"][0:3, 10:30] = True
    return m


class FakeModel:
    name = "fake"
    threshold = 0.5

    def score_fake(self, image):
        return float(image.mean() / 255.0)


def _rgb(seed=0, shape=(32, 40)):
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


class PlanTests(unittest.TestCase):
    def test_provisional_smooth_planned_by_default(self):
        planned, skipped = occ.build_plan(occ.load_perturb_config())
        self.assertEqual(skipped, [])
        ids = {p.perturbation_id for p in planned}
        self.assertIn("cheeks|real|smooth|2.0", ids)
        self.assertIn("cheeks|real|smooth|4.0", ids)
        # 8 個區域 × (1 種遮擋 + 2 種平滑) × (真實 + 對照)
        self.assertEqual(len(planned), len(occ.REGION_ORDER) * 3 * 2)

    def test_real_and_control_rows_are_planned(self):
        planned, _ = occ.build_plan(occ.load_perturb_config())
        ids = [p.perturbation_id for p in planned]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("forehead|real|occlude|127", ids)
        self.assertIn("forehead|ctl|occlude|127", ids)

    def test_sigma_list_is_respected(self):
        cfg = occ.load_perturb_config()
        cfg["methods"]["smooth"]["sigmas"] = [1.5]
        planned, _ = occ.build_plan(cfg)
        smooth_ids = {p.perturbation_id for p in planned if p.method == "smooth"}
        self.assertEqual(smooth_ids, {f"{r}|{k}|smooth|1.5" for r in occ.REGION_ORDER for k in ("real", "ctl")})


class RowTests(unittest.TestCase):
    def setUp(self):
        self.planned, _ = occ.build_plan(occ.load_perturb_config())
        self.thresholds = {"official": 0.5}

    def test_schema_matches_contract(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, masks=_masks(),
            controls={}, roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake,
            thresholds=self.thresholds,
        )
        self.assertEqual(list(rows[0].keys()), occ.FIELDS)
        self.assertEqual(
            occ.FIELDS,
            ["sample_id", "model", "perturbation_id", "region", "method", "strength", "seed",
             "roi_failed", "score_original", "score_modified", "delta_score",
             "threshold_id", "threshold", "label_flipped"],
        )

    def test_roi_failed_keeps_rows_with_empty_scores(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, masks={},
            controls={}, roi_failed=1, rgb=None, score=FakeModel().score_fake,
            thresholds=self.thresholds,
        )
        self.assertEqual(len(rows), len(self.planned))
        for r in rows:
            self.assertEqual(r["roi_failed"], 1)
            self.assertEqual(r["score_original"], "")
            self.assertEqual(r["score_modified"], "")
            self.assertEqual(r["delta_score"], "")
            self.assertEqual(r["label_flipped"], "")

    def test_missing_region_keeps_row_with_empty_scores(self):
        masks = _masks()
        del masks["forehead"]
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, masks=masks,
            controls={}, roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake,
            thresholds=self.thresholds,
        )
        forehead_rows = [r for r in rows if r["region"] == "forehead" and r["seed"] == ""]
        self.assertTrue(forehead_rows)
        for r in forehead_rows:
            self.assertEqual(r["score_modified"], "")
            self.assertEqual(r["label_flipped"], "")
        ok = [r for r in rows if r["region"] == "eyes" and r["seed"] == ""]
        self.assertTrue(all(r["score_modified"] != "" for r in ok))

    def test_delta_and_flip_consistent(self):
        rgb = _rgb(3)
        masks = _masks()
        model = FakeModel()
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, masks=masks,
            controls={}, roi_failed=0, rgb=rgb, score=model.score_fake,
            thresholds=self.thresholds,
        )
        s0 = model.score_fake(rgb)
        for r in rows:
            if r["score_modified"] == "":
                continue
            self.assertAlmostEqual(float(r["delta_score"]), float(r["score_modified"]) - s0, places=12)
            expected = int((s0 >= 0.5) != (float(r["score_modified"]) >= 0.5))
            self.assertEqual(int(r["label_flipped"]), expected)

    def test_control_rows_have_seed_and_real_rows_do_not(self):
        masks = _masks()
        controls = {"eyes": np.roll(masks["eyes"], (0, 20), axis=(0, 1))}
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, masks=masks,
            controls=controls, roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake,
            thresholds=self.thresholds,
        )
        for r in rows:
            if r["perturbation_id"].split("|")[1] == "ctl":
                self.assertEqual(r["seed"], occ.control_seed("s1", r["region"]))
            else:
                self.assertEqual(r["seed"], "")


class MaskTests(unittest.TestCase):
    def test_forehead_insufficient_drops_forehead_and_keeps_cheek_skin(self):
        # 驗證 region_masks 在額頭為 None 時：沒有 forehead 鍵，skin 只用臉頰，background 不被扣。
        class Roi:
            pass
        roi = Roi()
        base = np.zeros((32, 40), dtype=bool)
        roi.masks = {
            "eyes": base.copy(), "mouth": base.copy(), "cheeks": base.copy(),
            "background": ~base,
        }
        roi.masks["cheeks"][14:18, 2:8] = True
        roi.landmarks = np.zeros((68, 2))
        roi.landmarks[36:42] = [10, 8]
        roi.landmarks[42:48] = [30, 8]
        original = occ.forehead_region
        occ.forehead_region = lambda *a, **k: None
        try:
            masks = occ.region_masks(_rgb(), roi, np.ones((32, 40), dtype=bool))
        finally:
            occ.forehead_region = original
        self.assertNotIn("forehead", masks)
        np.testing.assert_array_equal(masks["skin"], roi.masks["cheeks"])
        np.testing.assert_array_equal(masks["background"], roi.masks["background"])

    def test_halves_split_face_at_eye_midline(self):
        class Roi:
            pass
        roi = Roi()
        base = np.zeros((32, 40), dtype=bool)
        roi.masks = {"eyes": base.copy(), "mouth": base.copy(), "cheeks": base.copy(),
                     "background": ~np.ones((32, 40), dtype=bool)}  # 全部都是臉
        roi.landmarks = np.zeros((68, 2))
        roi.landmarks[36:42] = [10, 8]
        roi.landmarks[42:48] = [30, 8]  # 中點 x=20
        original = occ.forehead_region
        occ.forehead_region = lambda *a, **k: None
        try:
            masks = occ.region_masks(_rgb(), roi, np.ones((32, 40), dtype=bool))
        finally:
            occ.forehead_region = original
        self.assertTrue(masks["left_half"][:, :20].all())
        self.assertFalse(masks["left_half"][:, 20:].any())
        self.assertTrue(masks["right_half"][:, 20:].all())
        self.assertFalse(masks["right_half"][:, :20].any())


class RunSmokeTests(unittest.TestCase):
    def test_csv_written_with_contract_columns(self):
        # 直接用 sample_rows 模擬兩張圖，確認寫檔格式
        planned, _ = occ.build_plan(occ.load_perturb_config())
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=planned, masks=_masks(),
            controls={}, roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake,
            thresholds={"official": 0.5},
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "perturbations.csv"
            with path.open("w", newline="", encoding="utf-8") as s:
                w = csv.DictWriter(s, fieldnames=occ.FIELDS)
                w.writeheader(); w.writerows(rows)
            with path.open(encoding="utf-8") as s:
                reader = csv.reader(s)
                self.assertEqual(next(reader), occ.FIELDS)


if __name__ == "__main__":
    unittest.main()
