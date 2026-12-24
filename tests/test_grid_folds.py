from unittest.mock import patch

import pandas as pd
import pyterrier as pt


def test_kfold_shared_qrels_match_per_fold_qrels():
    topics = [pd.DataFrame({"qid": [qid], "query": ["test"]}) for qid in ("a", "b", "c")]
    folds = [
        pd.DataFrame({"qid": [qid, qid], "docno": ["d1", "d2"], "label": [1, 0]})
        for qid in ("a", "b", "c")
    ]
    pipeline = pt.Transformer.identity()

    for qrels in (folds, pd.concat(folds), pt.model.to_ir_measures(pd.concat(folds))):
        with patch("pyterrier._evaluation._grid.GridSearch", return_value=(pipeline, 0.0, [])) as search:
            pt.KFoldGridSearch(pipeline, {}, topics, qrels)
        assert search.call_count == 3
        for fold, call in enumerate(search.call_args_list):
            train_topics, train_qrels = call.args[2:4]
            expected = pd.concat([q for i, q in enumerate(folds) if i != fold])
            assert set(train_topics.qid) == set(expected.qid)
            if isinstance(qrels, pd.DataFrame) and "query_id" in qrels:
                expected = pt.model.to_ir_measures(expected)
            pd.testing.assert_frame_equal(train_qrels.reset_index(drop=True), expected.reset_index(drop=True))
