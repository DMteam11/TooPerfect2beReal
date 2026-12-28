"""experiments/occlusion/analyze.py 的單元測試：使用小型合成資料。"""

import unittest

try:
    import numpy as np
    import pandas as pd

    from experiments.occlusion import analyze
except ImportError:  # 分析套件見 requirements-analysis.txt
    analyze = None

REAL = "eyes|real|occlude|127"
CTL = "eyes|ctl|occlude|127"


def _manifest():
    return pd.DataFrame({"sample_id": ["a", "b"], "label": [0, 1], "source": ["140k", "140k"],
                         "generator": ["", "stylegan"], "group": ["ffhq", "stylegan"],
                         "identity_key": ["i1", "i2"]})


def _results():
    """b 的對照組沒有分數（對照放不下）。"""
    rows = []
    for sample in ("a", "b"):
        for pid, modified in ((REAL, 0.7), (CTL, 0.3)):
            empty = sample == "b" and pid == CTL
            for tid, thr in (("official", 0.5), ("pilot_youden", 0.2)):
                rows.append({
                    "sample_id": sample, "model": "m", "perturbation_id": pid, "region": "eyes",
                    "method": "occlude", "strength": "127", "roi_failed": 0, "score_original": 0.4,
                    "score_modified": None if empty else modified,
                    "delta_score": None if empty else modified - 0.4,
                    "threshold_id": tid, "threshold": thr,
                    "label_flipped": None if empty else int((0.4 >= thr) != (modified >= thr)),
                })
    return pd.DataFrame(rows)


@unittest.skipIf(analyze is None, "未安裝 pandas")
class AnalyzeLoadingTests(unittest.TestCase):
    def test_consistent_results_pass(self):
        analyze.check_results(_results(), _manifest())

    def test_wrong_delta_rejected(self):
        results = _results()
        results.loc[0, "delta_score"] = 0.0
        with self.assertRaisesRegex(ValueError, "delta_score"):
            analyze.check_results(results, _manifest())

    def test_wrong_flip_rejected(self):
        results = _results()
        results.loc[0, "label_flipped"] = 1 - results.loc[0, "label_flipped"]
        with self.assertRaisesRegex(ValueError, "label_flipped"):
            analyze.check_results(results, _manifest())

    def test_missing_row_rejected(self):
        with self.assertRaisesRegex(ValueError, "列數"):
            analyze.check_results(_results().iloc[1:], _manifest())

    def test_counts_use_one_row_per_score(self):
        scores = analyze.score_table(_results(), _manifest())
        self.assertEqual(len(scores), 4)

        valid = analyze.valid_counts(scores).set_index(["perturbation_id", "group"])
        self.assertEqual(valid.loc[(CTL, "all"), "n_total"], 2)
        self.assertEqual(valid.loc[(CTL, "all"), "n_valid"], 1)
        self.assertEqual(valid.loc[(CTL, "stylegan"), "n_empty_other"], 1)

        paired = analyze.paired_counts(scores).set_index(["comparison", "group"])
        self.assertEqual(paired.loc[("eyes", "all"), "n_real"], 2)
        self.assertEqual(paired.loc[("eyes", "all"), "n_paired"], 1)
        self.assertEqual(paired.loc[("eyes", "stylegan"), "n_paired"], 0)

    def test_weighted_bootstrap_matches_expanded_samples(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=7)
        weights = rng.integers(0, 4, size=(50, 7))
        weights[:, 0] += 1
        means, medians = analyze.bootstrap_mean_median(values, weights)
        for row, mean, median in zip(weights, means, medians):
            expanded = np.repeat(values, row)
            self.assertAlmostEqual(mean, expanded.mean())
            self.assertAlmostEqual(median, np.median(expanded))

    def test_cluster_draws_keep_identity_together(self):
        index, counts = analyze.cluster_draws(np.array(["a", "a", "b"]), 20, 1)
        self.assertEqual(len(index), 2)
        self.assertTrue((counts.sum(axis=1) == 2).all())

    def test_delta_stats_skip_empty_scores(self):
        scores = analyze.score_table(_results(), _manifest())
        stats = analyze.delta_stats(scores, n_boot=20).set_index(["perturbation_id", "group"])
        self.assertAlmostEqual(stats.loc[(REAL, "all"), "mean_delta"], 0.3)
        self.assertEqual(stats.loc[(CTL, "all"), "n"], 1)
        self.assertNotIn((CTL, "stylegan"), stats.index)

    def test_flip_rates_use_prediction_denominators(self):
        flips = analyze.flip_rates(_results(), _manifest())
        flips = flips.set_index(["perturbation_id", "threshold_id", "group"])
        official = flips.loc[(REAL, "official", "all")]
        self.assertEqual((official["n_pred_real"], official["real_to_fake"]), (2, 2))
        self.assertEqual(official["real_to_fake_rate"], 1.0)
        self.assertTrue(pd.isna(official["fake_to_real_rate"]))

    def test_logit_rejects_saturated_scores(self):
        with self.assertRaises(ValueError):
            analyze.logit(np.array([0.5, 1.0]))

    def test_holm_is_monotone_and_keeps_order(self):
        np.testing.assert_allclose(analyze.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        np.testing.assert_allclose(analyze.holm([0.6, 0.7]), [1.0, 1.0])

    def test_paired_stats_use_samples_with_both_scores(self):
        scores = analyze.score_table(_results(), _manifest())
        stats = analyze.paired_stats(scores, n_boot=20)
        self.assertEqual(len(stats), 1)
        row = stats.iloc[0]
        self.assertEqual((row["comparison"], row["n"]), ("eyes", 1))
        self.assertAlmostEqual(row["mean_diff"], 0.4)
        self.assertEqual(row["frac_positive"], 1.0)

    def test_group_differences_subtract_real_group_from_fake_group(self):
        results = _results()
        results = results[results["perturbation_id"].isin([REAL, CTL])].copy()
        # 讓 b 的對照組也有分數：b 的差值 = 0.3 − 0.2 = 0.1，a 的差值 = 0.4。
        fill = (results["sample_id"] == "b") & (results["perturbation_id"] == CTL)
        results.loc[fill, ["score_modified", "delta_score"]] = [0.6, 0.2]
        results.loc[(results["sample_id"] == "b") & (results["perturbation_id"] == REAL),
                    ["score_modified", "delta_score"]] = [0.7, 0.3]
        scores = analyze.score_table(results, _manifest())
        row = analyze.group_differences(scores, n_boot=20).iloc[0]
        self.assertEqual((row["real_group"], row["fake_group"]), ("ffhq", "stylegan"))
        self.assertFalse(row["shared_identities"])
        self.assertAlmostEqual(row["mean_gap"], 0.1 - 0.4)

    def test_added_strengths_do_not_change_main_family_correction(self):
        base = _results()
        smooth = []
        for strength in ("strong", "light"):
            for real, ctl in (("skin|real", "background|ctl"),):
                part = base[base["perturbation_id"].isin([REAL, CTL])].copy()
                part["perturbation_id"] = part["perturbation_id"].map(
                    {REAL: f"{real}|frequency|{strength}", CTL: f"{ctl}|frequency|{strength}"})
                part["method"], part["strength"] = "frequency", strength
                smooth.append(part)
        main_only = analyze.paired_stats(analyze.score_table(
            pd.concat([base, smooth[0]]), _manifest()), n_boot=20)
        both = analyze.paired_stats(analyze.score_table(
            pd.concat([base, *smooth]), _manifest()), n_boot=20)
        self.assertEqual(list(both["holm_family"]), ["main", "main", "strength"])
        np.testing.assert_allclose(both["wilcoxon_p_holm"].iloc[:2], main_only["wilcoxon_p_holm"])

    def test_correct_split_uses_original_decision_and_label(self):
        results = _results()
        scores = analyze.score_table(results, _manifest())
        split = analyze.correct_split_stats(scores, results, n_boot=20)
        # 只有 a（真圖，原分數 0.4 ≥ 門檻 0.2 → 判假）兩邊都有分數。
        self.assertEqual(len(split), 1)
        row = split.iloc[0]
        self.assertEqual((row["truth"], row["correct"], row["n"]), ("real", False, 1))

    def test_magnitude_compares_absolute_change(self):
        scores = analyze.score_table(_results(), _manifest())
        signed = analyze.paired_stats(scores, n_boot=20)
        size = analyze.magnitude_stats(scores, n_boot=20)
        self.assertEqual(len(size), len(signed))
        self.assertTrue((size["mean_real"] >= signed["mean_real"].abs() - 1e-12).all())
        self.assertTrue((size["mean_ctl"] >= signed["mean_ctl"].abs() - 1e-12).all())


if __name__ == "__main__":
    unittest.main()
