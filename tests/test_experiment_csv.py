import csv

import pandas as pd
import pyterrier as pt


def test_save_csv_preserves_identifiers_on_overwrite(tmp_path):
    qids = ["01", "1", "NA"]
    topics = pd.DataFrame({"qid": qids, "query": ["one", "two", "three"]})
    qrels = pd.DataFrame({"qid": qids, "docno": ["a", "b", "c"], "label": [1, 1, 1]})
    run = pd.DataFrame({"qid": qids, "docno": ["a", "a", "c"],
                        "score": [1., 1., 1.], "rank": [0, 0, 0]})

    pt.Experiment([run, run], topics, qrels, ["map"], names=["01", "02"], save_dir=str(tmp_path))
    updated = run.assign(docno=["a", "b", "c"])
    pt.Experiment([updated], topics, qrels, ["map"], names=["02"],
                  save_dir=str(tmp_path), save_mode="overwrite")

    with (tmp_path / "aggregated.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert sorted(row["name"] for row in rows) == ["01", "02"]
    with (tmp_path / "perquery.csv").open(newline="") as f:
        scores = sorted((row["name"], row["qid"], float(row["value"])) for row in csv.DictReader(f))
    assert scores == [
        ("01", "01", 1.), ("01", "1", 0.), ("01", "NA", 1.),
        ("02", "01", 1.), ("02", "1", 1.), ("02", "NA", 1.),
    ]
