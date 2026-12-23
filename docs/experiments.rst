Running Experiments
-------------------

PyTerrier aims to make it easy to conduct an information retrieval experiment, namely, to run a transformer 
pipeline over a set of queries, and evaluating the outcome using standard information retrieval evaluation 
metrics based on known relevant documents (obtained from a set relevance assessments, also known as *qrels*).


NB: For calculating evaluation metrics, we use `ir_measures <https://github.com/terrierteam/ir_measures>`_ library,
which includes implementations of many standard metrics. By default, to calculate more measures, ir_measures uses our fork of 
the `pytrec_eval <https://github.com/cvangysel/pytrec_eval>`_ library, which itself is a Python wrapper around 
the widely-used `trec_eval evaluation tool <https://github.com/usnistgov/trec_eval>`_.

The main way to achieve this is using ``pt.Experiment()``. If you have an existing results dataframe, you can use
``pt.Evaluate()``.

API
========

.. autofunction:: pyterrier.Experiment()

.. autofunction:: pyterrier.Evaluate()

Examples
========

Average Effectiveness
~~~~~~~~~~~~~~~~~~~~~

Getting average effectiveness over a set of topics::

    dataset = pt.get_dataset("vaswani")
    # vaswani dataset provides an index, topics and qrels

    # lets generate two BRs to compare
    tfidf = pt.terrier.Retriever(dataset.get_index(), wmodel="TF_IDF")
    bm25 = pt.terrier.Retriever(dataset.get_index(), wmodel="BM25")

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"]
    )

The returned dataframe is as follows:

.. include:: ./_includes/experiment-basic.rst

Each row represents one system. We can manually set the names of the systems, using the `names=` kwarg, as follows::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        names=["TF_IDF", "BM25"]
    )

This produces dataframes that are more easily interpretable.

.. include:: ./_includes/experiment-names.rst

You can also provide systems as a dictionary, where keys are used as system names and can be referenced directly as the baseline::

    pt.Experiment(
        {"TF_IDF": tfidf, "BM25": bm25},
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        baseline="TF_IDF",
    )

We can also reduce the number of decimal places reported using the `round=` kwarg, as follows::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        round={"map" : 4, "recip_rank" : 3},
        names=["TF_IDF", "BM25"]
    )

The result is as follows:

.. include:: ./_includes/experiment-round.rst

Passing an integer value to `round=` (e.g. `round=3`) applies rounding to all evaluation measures.


Significance Testing
~~~~~~~~~~~~~~~~~~~~

We can perform significance testing by specifying the index of which transformer we consider to be our baseline,
e.g. `baseline=0`::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        names=["TF_IDF", "BM25"],
        baseline=0
    )

If the systems are provided as a dictionary, the keys are used as system names and the baseline can be specified by key::

    pt.Experiment(
        {"TF_IDF": tfidf, "BM25": bm25},
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        baseline="TF_IDF",
    )

Multiple baselines can be provided as a list of indices or names. A single baseline keeps the
existing column names (``map +``, ``map p-value``, …). Multiple baselines suffix comparative
columns with the baseline name, e.g. ``map p-value (vs TF_IDF)``. When ``correction=`` is also
set, a single baseline corrects per measurement across systems, while multiple baselines apply
correction across baseline comparisons::

    pl2 = pt.terrier.Retriever(dataset.get_index(), wmodel="PL2")
    results = pt.Experiment(
        {"TF_IDF": tfidf, "BM25": bm25, "PL2": pl2},
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        baseline=["TF_IDF", "BM25"],
        correction="bonferroni",
        round=4
    )

For example, selecting the measure and raw p-value columns from ``results``::

    results[[
        "name",
        "map",
        "map p-value (vs TF_IDF)",
        "map p-value (vs BM25)",
    ]]

produces a DataFrame with a distinct p-value column for each baseline:

.. include:: ./_includes/experiment-multiple-baselines.rst

In this case, additional columns are returned for each measure, indicating 
the number of queries improved compared to the baseline, the number of queries
degraded, as well as the paired t-test p-value in the difference between each
row and the baseline row. NB: For the baseline, these values are NaN (not applicable).

.. include:: ./_includes/experiment-sig.rst

For this test collection, between the TF_IDF and BM25 weighting models, there is no 
significant difference observed in terms of MAP, but there is a significant different in terms of 
mean reciprocal rank (*p<0.05*). Indeed, while BM25 improves average precision for 46 queries 
over TF_IDF, it degrades it for 45; on the other hand, the rank of the first relevant document 
is improved for 16 queries by BM25 over TD_IDF.

Further more, modern experimental convention suggests that it is important to correct for multiple
testing in the comparative evaluation of many IR systems. Experiments provides supported for the
multiple testing correction methods supported by the `statsmodels package <https://www.statsmodels.org/dev/generated/statsmodels.stats.multitest.multipletests.html#statsmodels.stats.multitest.multipletests>`_,
such as `Bonferroni`::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map"],
        names=["TF_IDF", "BM25"],
        baseline=0,
        correction='bonferroni'
    )

This adds two further columns for each measure, denoting if the null hypothesis can be rejected (e.g. `"map reject"`),
as well as the corrected p value (`"map p-value corrected"`), as shown below:

.. include:: ./_includes/experiment-sig-corr.rst

The table below summarises the multiple testing correction methods supported:

.. include:: ./_includes/experiment-corr-methods.rst

Any value in the Aliases column can be passed to Experiment's `correction=` kwarg.

Per-query Effectiveness
~~~~~~~~~~~~~~~~~~~~~~~

Finally, if necessary, we can request per-query performances using the `perquery=True` kwarg::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        names=["TF_IDF", "BM25"],
        perquery=True
    )

This provides a dataframe where each row is the performance of a given system for a give query on a particular evaluation measure.

.. include:: ./_includes/experiment-perq.rst

NB: For brevity, we only show the top 5 rows of the returned table.

Saving and Reusing Results 
~~~~~~~~~~~~~~~~~~~~~~~~~~

For some research tasks, it is considered good practice to save your results files when conducting experiments. This allows
several advantages:

 - It permits additional evaluation (e.g. more measures, more signifiance tests) without re-applying potentially slow transformer pipelines.
 - It allows transformer results to be made available for other experiments, perhaps as a virtual data appendix in a paper.

Saving can be enabled by adding the ``save_dir`` as a kwarg to pt.Experiment::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        names=["TF_IDF", "BM25"],
        save_dir="./",
    )

This will save two files, namely, TF_IDF.res.gz and BM25.res.gz to the current directory. If these files already exist,
they will be "reused", i.e. loaded and evaluated in preference to application of the tfidf and/or bm25 transformers. 
If experiments are being conducted on multiple different topic sets, care should be taken to ensure that previous 
results for a different topic set are not reused for evaluation.

If a transformer has been updated, outdated results files can be mistakenly used. To prevent this, set the ``save_mode`` 
kwarg to ``"overwrite"``::

    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map", "recip_rank"],
        names=["TF_IDF", "BM25"],
        save_dir="./",
        save_mode="overwrite"
    )

Saving Evaluation Results as CSVs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Whenever ``save_dir`` is set, ``pt.Experiment`` also writes two CSV summary files to that directory:

 - ``aggregated.csv`` — one row per system with a ``name`` column followed by one column per evaluation measure (mirrors the default ``pt.Experiment`` return value).
 - ``perquery.csv`` — a long-format table with columns ``name``, ``qid``, ``measure``, and ``value``, giving per-query metric values for every system.

These files are always written regardless of the value of the ``perquery`` kwarg.

If either CSV file already exists (e.g. from a previous call that evaluated ``TF_IDF`` and ``BM25``), rows for systems that are *not* part of the current experiment are loaded from the existing file and merged into the new output. This means that results accumulate across separate experiment calls made to the same ``save_dir``, so no previously-evaluated system's data is lost when a subsequent experiment evaluates only a subset of systems::

    # First run: evaluates TF_IDF and BM25; writes TF_IDF.res.gz, BM25.res.gz, aggregated.csv, perquery.csv
    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map"],
        names=["TF_IDF", "BM25"],
        save_dir="./runs",
    )

    # Second run: evaluates PL2 only; TF_IDF and BM25 rows are preserved in the CSV files
    pt.Experiment(
        [pl2],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=["map"],
        names=["PL2"],
        save_dir="./runs",
    )
    # ./runs/aggregated.csv now contains rows for TF_IDF, BM25, and PL2
    # ./runs/perquery.csv   now contains per-query rows for all three systems

Re-running an existing system replaces its rows rather than duplicating them, so the CSV files always contain exactly one row per unique system name in ``aggregated.csv`` (and one row per system/query/measure combination in ``perquery.csv``).

Missing Topics and/or Qrels
~~~~~~~~~~~~~~~~~~~~~~~~~~~

There is not always a one-to-one correspondance between the topic/query IDs (qids) that appear in
the provided ``topics`` and ``qrels``. Qids that appear in topics but not qrels can be due to incomplete judgments,
such as in sparsely labeled datasets or shared tasks that choose to omit some topics (e.g., due to cost).
Qids that appear in qrels but no in topics can happen when running a subset of topics for testing purposes
(e.g., ``topics.head(5)``).

The ``filter_by_qrels`` and ``filter_by_topics`` parameters control the behaviour of an experiment when topics and qrels
do not perfectly overlap. When ``filter_by_qrels=True``, topics are filtered down to only the ones that have qids in the
qrels. Similarly, when ``filter_by_topics=True``, qrels are filtered down to only the ones that have qids in the topics.

For example, consier topics that include qids ``A`` and ``B`` and qrels that include ``B`` and ``C``. The results with
each combination of settings are:

+----------------------+----------------------+------------------+--------------------------------------------------------------------+
| ``filter_by_topics`` | ``filter_by_qrels``  | Results consider | Notes                                                              |
+======================+======================+==================+====================================================================+
| ``True`` (default)   | ``False`` (default)  | ``A,B``          | ``C`` is removed because it does not appear in the topics.         |
+----------------------+----------------------+------------------+--------------------------------------------------------------------+
| ``True`` (default)   | ``True``             | ``B``            | Acts as an intersection of the qids found in the qrels and topics. |
+----------------------+----------------------+------------------+--------------------------------------------------------------------+
| ``False``            | ``False`` (default)  | ``A,B,C``        | Acts as a union of the qids found in qrels and topics.             |
+----------------------+----------------------+------------------+--------------------------------------------------------------------+
| ``False``            | ``True``             | ``B,C``          | ``A`` is removed because it does not appear in the qrels.          |
+----------------------+----------------------+------------------+--------------------------------------------------------------------+

Note that, following IR evaluation conventions, topics that have no relevance judgments (``A`` in the above example)
do not contribute to relevance-based measures (e.g., ``map``), but still contribute to efficiency measures (e.g., ``mrt``).
As such, aggregate relevance-based measures will not change based on the value of ``filter_by_qrels``. When ``perquery=True``,
topics that have no relevance judgments (``A``) will give a value of ``NaN``, indicating that they are not defined
and should not contribute to the average.

The defaults (``filter_by_topics=True`` and ``filter_by_qrels=False``) were chosen because they likely reflect the intent
of the user in most cases. In particular, it runs all topics requested and evaluates on only those topics. However, you
may want to change these settings in some circumstnaces. E.g.:

 - If you want to save time and avoid running topics that will not be evaluated, set ``filter_by_qrels=True``.
   This can be particularly helpful for large collections with many missing judgments, such as MS MARCO.
 - If you want to evaluate across all topics from the qrels set ``filter_by_topics=False``.

Note that in all cases, if a requested topic that appears in the qrels returns no results, it will properly contribute
a score of 0 for evaluation.


Withheld Documents
~~~~~~~~~~~~~~~~~~

Some datasets include documents in their qrels that should **not** be retrieved — for example, documents that are
considered distractors or that fall outside the scope of the topic. A noteable example is the `BRIGHT <https://brightbenchmark.github.io/>`_ benchmark (Beyond Retrieval: Is your
model Genuinely Hard?), which is intended to be a challenging retrieval benchmark for reasoning-intensive queries. In IR Datasets,
the BRIGHT qrels contain douments labelled ``-100`` to indicate documents that must be withheld from system outputs before evaluation;
including them would lead to inflated retrieval scores.

``pt.Experiment()`` automatically handles these withheld documents. When any ``label == -100`` rows are found in
the qrels, it:

1. Emits a ``UserWarning`` reporting the number of withheld documents and affected queries.
2. Appends a filter to every pipeline that removes the withheld ``(qid, docno)`` pairs from system outputs **before** evaluation.
3. Drops the withheld rows from the qrels used for metric computation.

This means no special handling is required from the user — simply pass the raw qrels from the dataset and
``pt.Experiment()`` will take care of the rest::

    import pyterrier as pt

    dataset = pt.get_dataset("irds:bright/biology")
    bm25 = pt.terrier.Retriever.from_dataset(dataset, wmodel="BM25")

    pt.Experiment(
        [bm25],
        dataset.get_topics(),
        dataset.get_qrels(),   # qrels may contain label==-100 withheld docs
        eval_metrics=["map", "ndcg_cut_10"],
    )
    # UserWarning: Found N withheld document(s) (label==-100) across M query/queries in qrels.
    #              These documents will be removed from system outputs before evaluation.

The warning is informational — it confirms that the withheld-document filtering is active. No action is required
from the user.


Available Evaluation Measures
=============================

All `trec_eval <https://github.com/usnistgov/trec_eval>`_ evaluation measure are available. 
Often used measures, including the name that must be used, are:

- Mean Average Precision (`map`).
- Mean Reciprocal Rank (`recip_rank`).
- Normalized Discounted Cumulative Gain (`ndcg`), or calculated at a given rank cutoff (e.g. `ndcg_cut_5`).
- Number of queries (`num_q`) - not averaged.
- Number of retrieved documents (`num_ret`) - not averaged.
- Number of relevant documents (`num_rel`) - not averaged.
- Number of relevant documents retrieved (`num_rel_ret`) - not averaged.
- Interpolated recall precision curves (`iprec_at_recall`). This is family of measures, so requesting `iprec_at_recall` will output measurements for `IPrec@0.00`, `IPrec@0.10`, etc.
- Precision at rank cutoff (e.g. `P_5`).
- Recall (`recall`) will generate recall at different cutoffs, such as `recall_5`, etc.).
- Mean response time (`mrt`) will report the average number of milliseconds to conduct a query (this is calculated by ``pt.Experiment()`` directly, not pytrec_eval).
- trec_eval measure *families* such as `official`, `set` and `all_trec` will be expanded. These result in many measures being returned. For instance, asking for `official` results in the following (very wide) output reporting the usual default metrics of trec_eval:

.. include:: ./_includes/experiment-official.rst


See also a `list of common TREC eval measures <http://www.rafaelglater.com/en/post/learn-how-to-use-trec_eval-to-evaluate-your-information-retrieval-system>`_.

Evaluation Measures Objects
===========================

Using the `ir_measures <https://github.com/terrierteam/ir_measures>`_ Python package, PyTerrier supports evaluation measure objects. These make it easier to 
express measure configurations such as rank cutoffs::

    from pyterrier.measures import *
    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics(),
        dataset.get_qrels(),
        eval_metrics=[AP, RR, nDCG@5],
    )

NB: We have to use `from pyterrier.measures import *`, as `from pt.measures import *` wont work.

More specifically, lets consider the TREC Deep Learning track passage ranking task, which requires NDCG\@10, NDCG\@100 (using graded labels), as well as MRR\@10 and MAP using binary labels 
(where relevant is grade 2 and above). The necessary incantation of `pt.Experiment()` looks like::

    from pyterrier.measures import *
    dataset = pt.get_dataset("trec-deep-learning-passages")
    pt.Experiment(
        [tfidf, bm25],
        dataset.get_topics("test-2019"),
        dataset.get_qrels("test-2019"),
        eval_metrics=[RR(rel=2), nDCG@10, nDCG@100, AP(rel=2)],
    )

The available evaluation measure objects are listed below.

.. autofunction:: pyterrier.measures.P

.. autofunction:: pyterrier.measures.R

.. autofunction:: pyterrier.measures.AP

.. autofunction:: pyterrier.measures.RR

.. autofunction:: pyterrier.measures.nDCG

.. autofunction:: pyterrier.measures.ERR

.. autofunction:: pyterrier.measures.Success

.. autofunction:: pyterrier.measures.Judged

.. autofunction:: pyterrier.measures.NumQ

.. autofunction:: pyterrier.measures.NumRet

.. autofunction:: pyterrier.measures.NumRelRet

.. autofunction:: pyterrier.measures.NumRel

.. autofunction:: pyterrier.measures.Rprec

.. autofunction:: pyterrier.measures.Bpref

.. autofunction:: pyterrier.measures.infAP

Validation of Transformers
==========================

When formulating pipelines for a ``pt.Experiment()``, its possible to formulate invalid pipelines, e.g. a transformer that does not produce the expected columns, or a transformer that does not accept the input columns of the previous transformer. 
To mitigate this, ``pt.Experiment()`` will validate the transformers in the pipeline, and raise an error if the pipeline is invalid.

This validation is controlled by the `validate=` kwarg, which can take the following values:
- ``"warn"`` (default): If the pipeline is invalid, a warning is issued, but the experiment proceeds. Pipelines that do not validate will still run, but may produce unexpected results.
- ``"error"``: If the pipeline is invalid, an error is raised, and the experiment does not proceed. If a pipeline is not validated, the user is informed such that the experiment fails-fast.
- ``"ignore"``: No validation is performed, and the experiment proceeds. This is useful for pipelines that are known to be valid, but cannot be validated due to transformer objects that cannot be inspected to determing their input and output columns.

Validation uses ``pt.inspect.transformer_outputs()`` to determine the output columns of each transformer in the pipeline, and whether they match the expected input columns of the next transformer, and that the overall result of the pipeline has the expected columns for the evaluation measures requested. 
Most transformers can be validated automatically, particularly if they respond correctly to an empty DataFrame input. Other transformers may require a `transform_outputs` method to be implemented, which returns the expected output columns of the transformer.

If a pipeline fails validation, the user is informed of the problem, and, if `validate="error"` is set, the experiment does not proceed.
On the other hand, if a pipeline cannot be validated (because a transformer cannot be inspected), a warning is issued, and the experiment proceeds.

Experiment Planning for Shared Computation
==========================================

In many IR pipeline experiment settings, several pipelines share substantial computation. ``pt.Experiment`` supports experiment planning via the ``plan`` kwarg, which provides options to detect how shared computation is detected and reused.

Users can choose between two planning strategies:

- ``plan="linear"``: Uses linear execution. This corresponds to computing each stage sequentially, and is the default behaviour.
- ``plan="tree"``: Uses tree execution, which can detect and reuse shared subsequences beyond the initial common prefix.

For a simple pair of pipelines, the tree excecution plan avoids repeated execution of the same initial retriever::

    from pyterrier_t5 import MonoT5ReRanker, DuoT5ReRanker
    bm25 = pt.terrier.Retriever.from_dataset('vaswani', 'terrier_stemmed_text', wmodel='BM25', num_results=100)
    monoT5 = MonoT5ReRanker()
    duoT5 = DuoT5ReRanker()

    pt.Experiment(
        [bm25, bm25 >> monoT5],
        pt.get_dataset('vaswani').get_topics(),
        pt.get_dataset('vaswani').get_qrels(),
        eval_metrics=['map'],
        plan='linear',
    )

Without reuse, ``bm25`` would be executed once per pipeline. Under ``plan="linear"``, the shared prefix is executed once and reused by downstream stages.

The benefit of ``plan="tree"`` is more pronounced when pipelines share deeper subsequences::

    pt.Experiment(
        [
            bm25 % 100,
            bm25 % 100 >> monoT5,
            bm25 % 100 >> monoT5 % 10 >> duoT5,
            bm25 % 100 >> monoT5 % 20 >> duoT5,
        ],
        dataset.get_topics(),
        dataset.get_qrels(),
        [NDCG@10],
        plan='tree',
    )

In this example, both plans identify ``bm25 % 100`` as a shared prefix. However, ``plan="tree"`` can additionally identify the shared ``monoT5`` subsequence and reuse it across branches, reducing redundant computation relative to ``plan="linear"``. The following progress visualization illustrates the execution of the above experiment under ``plan="tree"``. Each transformer is represented as a node in the tree, with color indicating its execution status: red for not yet executed, yellow for currently executing, and green for completed. This visualisation is shown unless ``verbose=False`` is set.

.. figure:: /_static/tree.gif
   :alt: Progress visualisation of the execution of the above experiment under ``plan="tree"``. 
   :width: 90%
   :align: center

   Progress visualisation of the execution of the above experiment under ``plan="tree"``.
