"""experiments/occlusion/run.py 的單元測試：不需要模型權重或人臉偵測。"""

import unittest

import numpy as np

from experiments.occlusion import run as occ
from experiments.occlusion.perturb import FILLS, feather_alpha
from experiments.occlusion.regions import control_seed

CFG = occ.load_perturb_config()
PLAN = occ.occlusion_plan(CFG) + occ.smoothing_plan(CFG, ["strong"])
THRESHOLDS = {"official": 0.5, "pilot_youden": 0.2}


def _rgb(seed=0, shape=(40, 48)):
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


def _score(image):
    return float(image.mean() / 255.0)


def _sources():
    """為每個計畫項目提供一個輸入（測試用，不依賴人臉）。"""
    mask = np.zeros((40, 48), dtype=bool)
    mask[4:34, 6:40] = True
    return {p: mask if p.method == "occlude" else feather_alpha(mask) for p in PLAN}


def _rows(sources=None, rgb=None, failed=False):
    rgb = None if failed else (_rgb() if rgb is None else rgb)
    return occ.sample_rows("s1", "fake", PLAN, _sources() if sources is None else sources, rgb, _score, THRESHOLDS)


class PlanTests(unittest.TestCase):
    def test_occlusion_design(self):
        plan = occ.occlusion_plan(CFG)
        self.assertEqual(len(plan), 96)   # 4 區×4 位置、3 區×2、2 區×1，各乘 4 種填法
        self.assertEqual({p.strength for p in plan}, set(FILLS))
        kinds = {}
        for p in plan:
            kinds.setdefault(p.region, set()).add(p.kind)
        self.assertEqual({r for r, k in kinds.items() if "in" in k}, {"eyes", "mouth", "nose", "forehead"})
        self.assertEqual({r for r, k in kinds.items() if k == {"real"}}, {"skin", "background"})
        self.assertEqual(len(kinds), 9)

    def test_smoothing_design(self):
        self.assertEqual(len(occ.smoothing_plan(CFG, CFG["smooth"]["sweep_strengths"])), 8)
        strong = occ.smoothing_plan(CFG, [CFG["smooth"]["strength"]])
        self.assertEqual({(p.region, p.kind, p.method, p.strength) for p in strong},
                         {(r, k, m, "strong") for r, k in (("skin", "real"), ("background", "ctl"))
                          for m in ("frequency", "bilateral")})

    def test_ids_unique_and_formatted(self):
        ids = [p.perturbation_id for p in PLAN]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("eyes|in|occlude|inpaint", ids)
        self.assertIn("skin|real|frequency|strong", ids)


class RowTests(unittest.TestCase):
    def test_schema_matches_contract(self):
        rows = _rows()
        self.assertEqual(len(rows), len(PLAN) * len(THRESHOLDS))
        self.assertEqual(list(rows[0]), occ.FIELDS)

    def test_roi_failed_keeps_rows_with_empty_scores(self):
        rows = _rows(failed=True, sources={})
        self.assertEqual(len(rows), len(PLAN) * len(THRESHOLDS))
        for r in rows:
            self.assertEqual((r["roi_failed"], r["score_original"], r["score_modified"],
                              r["delta_score"], r["label_flipped"]), (1, "", "", "", ""))

    def test_missing_source_keeps_row_with_empty_scores(self):
        missing = occ.Planned("forehead", "real", "occlude", "127")
        sources = {p: s for p, s in _sources().items() if p != missing}
        for r in _rows(sources):
            empty = r["perturbation_id"] == missing.perturbation_id
            self.assertEqual(r["score_modified"] == "", empty)
            self.assertEqual(r["label_flipped"] == "", empty)

    def test_delta_and_flip_consistent_for_both_thresholds(self):
        rgb = _rgb(3)
        original = _score(rgb)
        for r in _rows(rgb=rgb):
            self.assertAlmostEqual(r["delta_score"], r["score_modified"] - original, places=12)
            self.assertEqual(r["label_flipped"],
                             int((original >= r["threshold"]) != (r["score_modified"] >= r["threshold"])))

    def test_seed_only_for_random_positions(self):
        for r in _rows():
            kind = r["perturbation_id"].split("|")[1]
            random = r["method"] == "occlude" and kind != "real"
            self.assertEqual(r["seed"], control_seed("s1", r["region"], kind) if random else "")


if __name__ == "__main__":
    unittest.main()
