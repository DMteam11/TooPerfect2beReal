"""experiments/occlusion/run.py 的單元測試：不需要模型權重或人臉偵測。"""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.occlusion import run as occ
from experiments.occlusion.perturb import feather_alpha


def _rgb(seed=0, shape=(40, 48)):
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


def _mask(shape=(40, 48)):
    m = np.zeros(shape, dtype=bool)
    m[4:34, 6:40] = True
    return m


class FakeModel:
    name = "fake"
    threshold = 0.5

    def score_fake(self, image):
        return float(image.mean() / 255.0)


def _sources(planned):
    """為每個計畫項目提供一個輸入（測試用，不依賴人臉）。"""
    m = _mask()
    out = {}
    for p in planned:
        if p.method == occ.OCCLUDE:
            out[p.perturbation_id] = m
        else:
            out[p.perturbation_id] = feather_alpha(m)
    return out


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.cfg = occ.load_perturb_config()
        self.planned = occ.build_plan(self.cfg)

    def test_occlusion_all_regions_real_and_control(self):
        occ_ids = [p.perturbation_id for p in self.planned if p.method == "occlude"]
        self.assertEqual(len(occ_ids), len(occ.OCCLUSION_REGIONS) * 2)
        self.assertIn("forehead|real|occlude|127", occ_ids)
        self.assertIn("forehead|ctl|occlude|127", occ_ids)

    def test_smoothing_only_skin_treatment_and_background_control(self):
        smooth = [p for p in self.planned if p.method != "occlude"]
        self.assertEqual({(p.region, p.kind) for p in smooth}, {("skin", "real"), ("background", "ctl")})
        self.assertEqual({p.method for p in smooth}, {"frequency", "bilateral"})
        self.assertTrue(all(p.strength == "strong" for p in smooth))

    def test_ids_unique(self):
        ids = [p.perturbation_id for p in self.planned]
        self.assertEqual(len(ids), len(set(ids)))


class StrengthPlanTests(unittest.TestCase):
    def test_only_smoothing_light_and_medium(self):
        planned = occ.build_plan(occ.load_perturb_config(occ.STRENGTH_CONFIG))
        self.assertEqual(len(planned), 8)
        self.assertEqual({p.strength for p in planned}, {"light", "medium"})
        self.assertEqual({p.params["amount"] for p in planned if p.strength == "light"}, {0.35})
        self.assertEqual({p.params["amount"] for p in planned if p.strength == "medium"}, {0.65})
        self.assertNotIn("occlude", {p.method for p in planned})


class RowTests(unittest.TestCase):
    def setUp(self):
        self.planned = occ.build_plan(occ.load_perturb_config())
        self.thresholds = {"official": 0.5, "pilot_youden": 0.2}

    def test_schema_matches_contract(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources=_sources(self.planned),
            roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake, thresholds=self.thresholds,
        )
        self.assertEqual(list(rows[0].keys()), occ.FIELDS)

    def test_roi_failed_keeps_rows_with_empty_scores(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources={},
            roi_failed=1, rgb=None, score=FakeModel().score_fake, thresholds=self.thresholds,
        )
        self.assertEqual(len(rows), len(self.planned) * len(self.thresholds))
        for r in rows:
            self.assertEqual((r["roi_failed"], r["score_original"], r["score_modified"],
                              r["delta_score"], r["label_flipped"]), (1, "", "", "", ""))

    def test_missing_source_keeps_row_with_empty_scores(self):
        sources = _sources(self.planned)
        del sources["forehead|real|occlude|127"]
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources=sources,
            roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake, thresholds=self.thresholds,
        )
        target = [r for r in rows if r["perturbation_id"] == "forehead|real|occlude|127"]
        self.assertTrue(target)
        self.assertTrue(all(r["score_modified"] == "" and r["label_flipped"] == "" for r in target))

    def test_delta_and_flip_consistent_for_both_thresholds(self):
        rgb = _rgb(3)
        model = FakeModel()
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources=_sources(self.planned),
            roi_failed=0, rgb=rgb, score=model.score_fake, thresholds=self.thresholds,
        )
        s0 = model.score_fake(rgb)
        for r in rows:
            if r["score_modified"] == "":
                continue
            self.assertAlmostEqual(float(r["delta_score"]), float(r["score_modified"]) - s0, places=12)
            thr = float(r["threshold"])
            expected = int((s0 >= thr) != (float(r["score_modified"]) >= thr))
            self.assertEqual(int(r["label_flipped"]), expected)

    def test_control_seed_only_for_occlusion_controls(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources=_sources(self.planned),
            roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake, thresholds={"official": 0.5},
        )
        for r in rows:
            if r["method"] == "occlude" and r["perturbation_id"].split("|")[1] == "ctl":
                self.assertEqual(r["seed"], occ.control_seed("s1", r["region"]))
            else:
                self.assertEqual(r["seed"], "")

    def test_csv_header_written(self):
        rows = occ.sample_rows(
            sample_id="s1", model_name="fake", planned=self.planned, sources=_sources(self.planned),
            roi_failed=0, rgb=_rgb(), score=FakeModel().score_fake, thresholds={"official": 0.5},
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "perturbations.csv"
            with path.open("w", newline="", encoding="utf-8") as s:
                w = csv.DictWriter(s, fieldnames=occ.FIELDS)
                w.writeheader()
                w.writerows(rows)
            with path.open(encoding="utf-8") as s:
                self.assertEqual(next(csv.reader(s)), occ.FIELDS)


if __name__ == "__main__":
    unittest.main()
