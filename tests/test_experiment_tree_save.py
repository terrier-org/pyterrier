import pickle

import pandas as pd
import pytest

import pyterrier as pt


class CountingRetriever(pt.Transformer):
    def __init__(self):
        self.calls = 0

    def transform(self, topics):
        self.calls += 1
        return pd.DataFrame({
            "qid": topics["qid"],
            "docno": "d1",
            "score": 1.0,
            "rank": 0,
        })


@pytest.fixture
def data():
    topics = pd.DataFrame({"qid": ["q1", "q2", "q3"], "query": ["a", "b", "c"]})
    qrels = pd.DataFrame({"qid": ["q1", "q2", "q3"], "docno": "d1", "label": 1})
    return topics, qrels


@pytest.mark.parametrize("batch_size", [None, 2])
def test_tree_save_reuse_shared_pipelines(tmp_path, data, batch_size):
    topics, qrels = data
    retriever = CountingRetriever()
    systems = [retriever, retriever >> pt.RankCutoff(1)]
    names = ["first", "cutoff"]
    kwargs = dict(plan="tree", verbose=False, validate="ignore", save_dir=str(tmp_path),
                  batch_size=batch_size, names=names, perquery="both")

    original = pt.Experiment(systems, topics, qrels, ["map"], **kwargs)
    assert retriever.calls == (1 if batch_size is None else 2)
    for name in names:
        assert len(pt.io.read_results(str(tmp_path / f"{name}.res.gz"))) == 3
    assert set(pd.read_csv(tmp_path / "aggregated.csv")["name"]) == set(names)
    assert len(pd.read_csv(tmp_path / "perquery.csv")) == 6

    retriever.calls = 0
    reused = pt.Experiment(systems, topics, qrels, ["map"], save_mode="reuse", **kwargs)
    assert retriever.calls == 0
    for left, right in zip(original, reused):
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))

    (tmp_path / "cutoff.res.gz").unlink()
    retriever.calls = 0
    partial = pt.Experiment(systems, topics, qrels, ["map"], save_mode="reuse", **kwargs)
    assert retriever.calls == (1 if batch_size is None else 2)
    for left, right in zip(original, partial):
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))

    with pytest.raises(ValueError, match="already exists"):
        pt.Experiment(systems, topics, qrels, ["map"], save_mode="error", **kwargs)
    with pytest.warns(UserWarning, match="already exists"):
        pt.Experiment(systems, topics, qrels, ["map"], save_mode="warn", **kwargs)
    for name in names:
        assert len(pt.io.read_results(str(tmp_path / f"{name}.res.gz"))) == 3
    pt.Experiment(systems, topics, qrels, ["map"], save_mode="overwrite", **kwargs)
    for name in names:
        assert len(pt.io.read_results(str(tmp_path / f"{name}.res.gz"))) == 3


@pytest.mark.parametrize("save_format,extension", [
    (pickle, "mod"),
    ((pd.read_csv, pd.DataFrame.to_csv), "custom"),
])
def test_tree_save_custom_formats(tmp_path, data, save_format, extension):
    topics, qrels = data
    retriever = CountingRetriever()
    kwargs = dict(plan="tree", verbose=False, validate="ignore", save_dir=str(tmp_path),
                  names=["run"], save_format=save_format)
    original = pt.Experiment([retriever], topics, qrels, ["map"], **kwargs)
    assert (tmp_path / f"run.{extension}").exists()
    reused = pt.Experiment([retriever], topics, qrels, ["map"], save_mode="reuse", **kwargs)
    assert retriever.calls == 1
    pd.testing.assert_frame_equal(original, reused)


def test_tree_save_batch_failure_cleans_partial_results(tmp_path, data):
    topics, qrels = data

    class FailingRetriever(CountingRetriever):
        def transform(self, topics):
            if self.calls:
                raise ValueError("failed on second batch")
            return super().transform(topics)

    with pytest.raises(ValueError, match="failed on second batch"):
        pt.Experiment([FailingRetriever()], topics, qrels, ["map"], plan="tree",
                      verbose=False, validate="ignore", save_dir=str(tmp_path),
                      names=["run"], batch_size=2)
    assert not (tmp_path / "run.res.gz").exists()


def test_tree_save_does_not_write_dataframe_system(tmp_path, data):
    topics, qrels = data
    results = CountingRetriever().transform(topics)
    pt.Experiment([results], topics, qrels, ["map"], plan="tree", verbose=False,
                  validate="ignore", save_dir=str(tmp_path), names=["run"])
    assert not (tmp_path / "run.res.gz").exists()


@pytest.mark.parametrize("first_plan,second_plan", [("linear", "tree"), ("tree", "linear")])
def test_saved_runs_are_interoperable_between_plans(tmp_path, data, first_plan, second_plan):
    topics, qrels = data
    retriever = CountingRetriever()
    kwargs = dict(verbose=False, validate="ignore", save_dir=str(tmp_path), names=["run"])
    original = pt.Experiment([retriever], topics, qrels, ["map"], plan=first_plan, **kwargs)
    reused = pt.Experiment([retriever], topics, qrels, ["map"], plan=second_plan,
                           save_mode="reuse", **kwargs)
    assert retriever.calls == 1
    pd.testing.assert_frame_equal(original, reused)


@pytest.mark.parametrize("plan", ["linear", "tree"])
def test_warn_batch_replaces_existing_results(tmp_path, data, plan):
    topics, qrels = data
    kwargs = dict(plan=plan, verbose=False, validate="ignore", save_dir=str(tmp_path),
                  names=["run"], batch_size=2)
    pt.Experiment([CountingRetriever()], topics, qrels, ["map"], **kwargs)
    with pytest.warns(UserWarning, match="already exists"):
        pt.Experiment([CountingRetriever()], topics, qrels, ["map"], **kwargs)
    assert len(pt.io.read_results(str(tmp_path / "run.res.gz"))) == len(topics)


def test_tree_save_batch_rejects_custom_format(tmp_path, data):
    topics, qrels = data
    with pytest.raises(AssertionError, match="not supported"):
        pt.Experiment([CountingRetriever()], topics, qrels, ["map"], plan="tree",
                      verbose=False, validate="ignore", save_dir=str(tmp_path),
                      names=["run"], batch_size=2, save_format=pickle)


def test_tree_overwrite_preserves_unexecuted_files_on_failure(tmp_path, data):
    topics, qrels = data
    kwargs = dict(plan="tree", verbose=False, validate="ignore", save_dir=str(tmp_path),
                  names=["first", "second"])
    pt.Experiment([CountingRetriever(), CountingRetriever()], topics, qrels, ["map"], **kwargs)
    original_second = (tmp_path / "second.res.gz").read_bytes()

    class FailingRetriever(pt.Transformer):
        def transform(self, topics):
            raise ValueError("execution failed")

    with pytest.raises(ValueError, match="execution failed"):
        pt.Experiment([FailingRetriever(), CountingRetriever()], topics, qrels, ["map"],
                      save_mode="overwrite", **kwargs)
    assert (tmp_path / "second.res.gz").read_bytes() == original_second


@pytest.mark.parametrize("plan", ["linear", "tree"])
@pytest.mark.parametrize("save_format,extension", [
    ("trec", "res.gz"),
    ((pd.read_csv, pd.DataFrame.to_csv), "custom"),
])
def test_reuse_filters_withheld_documents(tmp_path, plan, save_format, extension):
    topics = pd.DataFrame({"qid": ["1", "2"], "query": ["one", "two"]})
    run = pd.DataFrame({
        "qid": ["1", "1", "2"],
        "docno": ["12", "11", "12"],
        "score": [2., 1., 3.],
        "rank": [0, 1, 0],
    })
    # Document 12 is withheld for query 1 but relevant for query 2.
    qrels = run[["qid", "docno"]].assign(label=[-100, 1, 1])
    path = tmp_path / f"run.{extension}"
    if save_format == "trec":
        pt.io.write_results(run, str(path))
    else:
        run.to_csv(path, index=False)
    original = path.read_bytes()
    retriever = CountingRetriever()

    with pytest.warns(UserWarning, match="withheld"):
        result = pt.Experiment([retriever], topics, qrels, ["map"], plan=plan,
                               names=["run"], save_dir=str(tmp_path), save_mode="reuse",
                               save_format=save_format, verbose=False, validate="ignore")

    assert retriever.calls == 0
    assert path.read_bytes() == original
    assert result.loc[0, "map"] == 1.0
