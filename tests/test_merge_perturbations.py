"""tools/merge_perturbations.py 的檢查邏輯測試。"""

import unittest

from experiments.occlusion.run import FIELDS
from tools.merge_perturbations import check


def _row(sid="s1", model="m", pid="eyes|real|occlude|127", tid="official",
         roi_failed="0", before="0.5", after="0.4"):
    row = {k: "" for k in FIELDS}
    row.update(sample_id=sid, model=model, perturbation_id=pid, threshold_id=tid,
               roi_failed=roi_failed, score_original=before, score_modified=after,
               delta_score="" if after == "" else str(float(after) - float(before)),
               threshold="0.5")
    return row


class CheckTests(unittest.TestCase):
    def test_clean_rows_pass(self):
        rows = [_row(), _row(pid="mouth|real|occlude|127")]
        self.assertEqual(check(rows), [])

    def test_duplicate_key_detected(self):
        rows = [_row(), _row()]
        self.assertTrue(any("重複" in p for p in check(rows)))

    def test_delta_mismatch_detected(self):
        bad = _row()
        bad["delta_score"] = "0.9"
        self.assertTrue(any("delta_score" in p for p in check([bad])))

    def test_sample_set_mismatch_detected(self):
        rows = [_row(sid="s1", model="a"), _row(sid="s2", model="b")]
        self.assertTrue(any("sample_id 集合" in p for p in check(rows)))

    def test_expected_failed_count(self):
        rows = [_row(sid="s1", roi_failed="1", after="", before="")]
        self.assertTrue(any("ROI 失敗" in p for p in check(rows, expected_failed=2)))


if __name__ == "__main__":
    unittest.main()
