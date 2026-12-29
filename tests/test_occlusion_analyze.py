"""experiments/occlusion/analyze.py 與 stats.py 的單元測試：使用小型合成資料。"""

import unittest

try:
    import numpy as np
    import pandas as pd

    from experiments.occlusion import analyze, stats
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

        self.assertEqual(valid.loc[(REAL, "real"), "n_total"], 1)   # 真圖、假圖另有彙總
        self.assertEqual(valid.loc[(REAL, "fake"), "n_total"], 1)

    def test_weighted_bootstrap_matches_expanded_samples(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=7)
        weights = rng.integers(0, 4, size=(50, 7))
        weights[:, 0] += 1
        means, medians = stats.bootstrap_mean_median(values, weights)
        for row, mean, median in zip(weights, means, medians):
            expanded = np.repeat(values, row)
            self.assertAlmostEqual(mean, expanded.mean())
            self.assertAlmostEqual(median, np.median(expanded))

    def test_cluster_draws_keep_identity_together(self):
        index, counts = stats.cluster_draws(np.array(["a", "a", "b"]), 20, 1)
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

    def test_logit_keeps_tiny_scores_and_handles_rounding_to_one(self):
        low, half, top = stats.logit(np.array([1e-24, 0.5, 1.0]))
        self.assertAlmostEqual(low, np.log(1e-24))   # 極小值不可截斷
        self.assertEqual(half, 0)
        self.assertTrue(np.isfinite(top) and top > 16)
        for bad in (0.0, 1.1):
            with self.assertRaises(ValueError):
                stats.logit(np.array([bad]))

    def test_weighted_auc_matches_expanded_samples(self):
        rng = np.random.default_rng(0)
        fake = np.array([True, False] * 6)
        score = rng.integers(0, 5, 12) / 5   # 含同分
        weights = rng.integers(0, 3, (30, 12))
        weights[:, :2] += 1
        for row, value in zip(weights, stats.weighted_auc(fake, score, weights)):
            f, x = np.repeat(fake, row), np.repeat(score, row)
            pairs = x[f][:, None] - x[~f][None, :]
            self.assertAlmostEqual(value, ((pairs > 0) + (pairs == 0) / 2).mean())
        only_real = np.where(fake, 0, 1)[None, :]
        self.assertTrue(np.isnan(stats.weighted_auc(fake, score, only_real)[0]))

    def test_holm_is_monotone_and_keeps_order(self):
        np.testing.assert_allclose(stats.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        np.testing.assert_allclose(stats.holm([0.6, 0.7]), [1.0, 1.0])

    def test_paired_stats_use_samples_with_both_scores(self):
        scores = analyze.score_table(_results(), _manifest())
        table = analyze.paired_stats(scores, analyze.control_comparisons(scores), n_boot=20)
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual((row["comparison"], row["contrast"], row["n"]), ("eyes", "real-ctl", 1))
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
        row = analyze.group_differences(scores, analyze.control_comparisons(scores), n_boot=20).iloc[0]
        self.assertEqual((row["real_group"], row["fake_group"]), ("ffhq", "stylegan"))
        self.assertFalse(row["shared_identities"])
        self.assertAlmostEqual(row["mean_gap"], 0.1 - 0.4)

    def test_comparisons_cover_controls_positions_and_fills(self):
        ids = [f"eyes|{k}|occlude|{f}" for k in ("real", "ctl", "in", "out") for f in ("127", "ring")]
        ids += ["skin|real|occlude|127", "skin|real|frequency|strong", "background|ctl|frequency|strong"]
        scores = pd.DataFrame([dict(zip(("perturbation_id", "region", "method", "strength"),
                                        (p, *[p.split("|")[i] for i in (0, 2, 3)]))) for p in ids])
        found = {(c.name, c.contrast, c.strength) for c in analyze.control_comparisons(scores)}
        self.assertEqual(found, {("eyes", c, f) for c in ("real-ctl", "real-in", "real-out", "in-out")
                                 for f in ("127", "ring")} | {("skin_vs_background", "real-ctl", "strong")})
        fills = {(c.name, c.contrast, c.strength, c.first) for c in analyze.fill_comparisons(scores)}
        self.assertEqual(fills, {("eyes", k, "127-ring", f"eyes|{k}|occlude|127") for k in ("real", "ctl", "in", "out")})

        basic = analyze.gray_and_smoothing(scores)
        self.assertEqual(set(basic["strength"]), {"127", "strong"})
        self.assertNotIn("eyes|in|occlude|127", set(basic["perturbation_id"]))

    def test_holm_families_split_occlusion_and_smoothing(self):
        table = pd.DataFrame({"model": "m", "scale": "probability", "method": ["occlude", "occlude", "frequency"],
                              "wilcoxon_p": [0.01, 0.04, 0.03]})
        np.testing.assert_allclose(analyze.add_holm(table)["wilcoxon_p_holm"], [0.02, 0.04, 0.03])

    def test_correct_split_uses_original_decision_and_label(self):
        results = _results()
        scores = analyze.score_table(results, _manifest())
        split = analyze.correct_split_stats(scores, results, analyze.control_comparisons(scores), n_boot=20)
        # 只有 a（真圖，原分數 0.4 ≥ 門檻 0.2 → 判假）兩邊都有分數。
        self.assertEqual(len(split), 1)
        row = split.iloc[0]
        self.assertEqual((row["truth"], row["correct"], row["n"]), ("real", False, 1))

    def test_magnitude_compares_absolute_change(self):
        results = _results()
        control = (results["perturbation_id"] == CTL) & results["score_modified"].notna()
        results.loc[control, "score_modified"] = 0.0
        results.loc[control, "delta_score"] = -0.4
        scores = analyze.score_table(results, _manifest())
        pairs = analyze.control_comparisons(scores)
        # 部位 +0.3、對照 −0.4：帶正負號時部位較高，看幅度時部位較小。
        self.assertAlmostEqual(analyze.paired_stats(scores, pairs, n_boot=20)["mean_diff"][0], 0.7)
        self.assertAlmostEqual(analyze.paired_stats(scores, pairs, n_boot=20, magnitude=True)["mean_diff"][0], -0.1)

    def test_occluded_auc_unchanged_by_constant_shift(self):
        n, rows = 20, []
        for i in range(2 * n):
            fake = i >= n
            for region, kind, shift in (("eyes", "real", 0.2), ("eyes", "ctl", 0.1), ("skin", "real", 0.0)):
                score = 0.1 + 0.4 * fake + 0.005 * (i % n)
                rows.append({"sample_id": f"s{i}", "identity_key": f"i{i}", "model": "m", "method": "occlude",
                             "perturbation_id": f"{region}|{kind}|occlude|ring", "score_original": score,
                             "score_modified": score + shift, "group": "stylegan" if fake else "ffhq"})
        table = analyze.occluded_auc(pd.DataFrame(rows), n_boot=50).set_index("region")
        self.assertTrue((table[["auc_original", "auc_occluded", "auc_reference"]] == 1).all(axis=None))
        self.assertTrue((table["auc_diff"] == 0).all())
        self.assertEqual(table["reference"].to_dict(), {"eyes": "ctl", "skin": "original"})


if __name__ == "__main__":
    unittest.main()
