"""CPU-only tests for averages over topics without qrels and for undefined p-values. No JVM, index, or dataset download."""
import math
import unittest

import pandas as pd
import pyterrier as pt


def _frames():
    # topic 3 has no qrels
    topics = pd.DataFrame({"qid": ["1", "2", "3"], "query": ["a", "b", "c"]})
    qrels = pd.DataFrame({"qid": ["1", "2"], "docno": ["d1", "d2"], "label": [1, 1]})
    run_a = pd.DataFrame({"qid": ["1", "2", "3"], "docno": ["d1", "dx", "d9"], "score": [1.0] * 3, "rank": [0] * 3})
    run_b = pd.DataFrame({"qid": ["1", "2", "3"], "docno": ["dx", "d2", "d9"], "score": [1.0] * 3, "rank": [0] * 3})
    return topics, qrels, [run_a, run_b]


class TestExperimentUnjudgedTopics(unittest.TestCase):

    def test_perquery_both_averages_match_perquery_false(self):
        topics, qrels, runs = _frames()
        measures = ["map", "P_1", "num_q"]
        for plan in ["linear", "tree"]:
            with self.subTest(plan=plan):
                expected = pt.Experiment(runs, topics, qrels, measures, names=["A", "B"], perquery=False, plan=plan)
                with self.assertWarns(UserWarning):
                    averages, perquery = pt.Experiment(runs, topics, qrels, measures, names=["A", "B"], perquery="both", plan=plan)
                # the unjudged topic is still reported per query, as NaN
                self.assertTrue(perquery[perquery.qid == "3"]["value"].isna().all())
                pd.testing.assert_frame_equal(expected, averages)
                self.assertEqual([0.5, 0.5], averages["map"].tolist())
                self.assertEqual([0.5, 0.5], averages["P_1"].tolist())
                self.assertEqual([2, 2], averages["num_q"].tolist())

                with self.assertWarns(UserWarning):
                    averages_dict, _ = pt.Experiment(runs, topics, qrels, measures, names=["A", "B"], perquery="both", dataframe=False, plan=plan)
                self.assertEqual({"map": 0.5, "P_1": 0.5, "num_q": 2}, averages_dict["A"])

    def test_render_mean_skips_nan(self):
        from pyterrier._evaluation._rendering import RenderFromPerQuery
        r = RenderFromPerQuery(["bm25"])
        r.add_metrics(0, {"q1": {"AP": 1.0, "num_q": 1}, "q2": {"AP": 0.5, "num_q": 1}, "q3": {"AP": float("NaN"), "num_q": float("NaN")}}, 0.0)
        averages = r.averages(dataframe=False)["bm25"]
        self.assertEqual(0.75, averages["AP"])
        self.assertEqual(2, averages["num_q"])


class TestExperimentCorrectionUndefinedPValues(unittest.TestCase):

    # per-query AP of a baseline, a system identical to it (ttest_rel gives a NaN p-value) and two improved systems
    PER_QUERY = [
        [0.1, 0.2, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1, 0.2],
        [0.1, 0.2, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1, 0.2],
        [0.3, 0.4, 0.3, 0.5, 0.2, 0.6, 0.5, 0.4, 0.1, 0.3],
        [0.2, 0.1, 0.4, 0.3, 0.2, 0.4, 0.5, 0.2, 0.3, 0.2],
    ]

    def _render(self, baseline, method):
        from scipy import stats
        from pyterrier._evaluation._rendering import RenderFromPerQuery
        names = ["base", "same", "better", "other"]
        r = RenderFromPerQuery(names, baseline=baseline, test_fn=stats.ttest_rel, correction=method)
        for sysid, values in enumerate(self.PER_QUERY):
            r.add_metrics(sysid, {"q%d" % q: {"AP": v} for q, v in enumerate(values)}, 0.0)
        return r.averages()

    def test_single_baseline_excludes_undefined_p_values(self):
        from scipy import stats
        from statsmodels.stats.multitest import multipletests
        raw = [stats.ttest_rel(self.PER_QUERY[i], self.PER_QUERY[0])[1] for i in (2, 3)]
        self.assertTrue(math.isnan(stats.ttest_rel(self.PER_QUERY[1], self.PER_QUERY[0])[1]))
        for method in ["holm", "bonferroni", "fdr_bh", "hommel"]:
            with self.subTest(method=method):
                df = self._render(0, method)
                exp_reject, exp_corrected, _, _ = multipletests(raw, method=method)
                self.assertEqual([False, False] + list(exp_reject), df["AP reject"].tolist())
                self.assertTrue(df["AP p-value corrected"].iloc[:2].isna().all())
                self.assertEqual(list(exp_corrected), df["AP p-value corrected"].iloc[2:].tolist())

    def test_multiple_baselines_excludes_undefined_p_values(self):
        from scipy import stats
        from statsmodels.stats.multitest import multipletests
        # vs base: same is undefined; vs same: base is undefined, better and other repeat the base comparisons
        raw = [stats.ttest_rel(self.PER_QUERY[i], self.PER_QUERY[0])[1] for i in (2, 3)] * 2
        df = self._render([0, 1], "holm")
        _, exp_corrected, _, _ = multipletests(raw, method="holm")
        self.assertEqual(list(exp_corrected[:2]), df["AP p-value (vs base) corrected"].iloc[2:].tolist())
        self.assertEqual(list(exp_corrected[2:]), df["AP p-value (vs same) corrected"].iloc[2:].tolist())
        self.assertTrue(df["AP p-value (vs base) corrected"].iloc[:2].isna().all())
        self.assertTrue(df["AP p-value (vs same) corrected"].iloc[:2].isna().all())
