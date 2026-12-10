"""CPU-only tests for averages over topics without qrels. No JVM, index, or dataset download."""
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

