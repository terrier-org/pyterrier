import pyterrier as pt
from pyterrier.model import coerce_dataframe_types
from ._rendering import _convert_measures
from . import MEASURES_TYPE, SYSTEM_OR_RESULTS_TYPE, SAVEMODE_TYPE, SAVEFORMAT_TYPE

import ir_measures
import pandas as pd
import tqdm as tqdm_module
from ir_measures import Measure, Metric
import os
import types
from typing import Any, Dict, Iterator, Sequence
from warnings import warn

#list(iter_calc([ir_measures.AP], qrels, run))
#[Metric(query_id='Q0', measure=AP, value=1.0), Metric(query_id='Q1', measure=AP, value=1.0)]
def _ir_measures_to_dict(
        seq : Iterator[Metric], 
        measures: Sequence[Measure],
        rev_mapping : Dict[Measure,str], 
        num_q : int,
        perquery : bool = True,
        backfill_qids : Sequence[str] | None = None) -> Dict[str, Dict[str, float]] | Dict[str, float]:
    from collections import defaultdict
    if perquery:
        # qid -> measure -> value
        rtr_perquery : Dict[str, Dict[str, float]] = defaultdict(dict)
        for metric in seq:
            measure = metric.measure
            measure_name = rev_mapping.get(measure, str(measure))
            rtr_perquery[metric.query_id][measure_name] = metric.value
        # When reporting per-query results, it can desirable to show something for topics that were executed
        # do not have corresponding qrels. If the caller passes in backfill_qids, we'll ensure that these
        # qids are present, and if not add placeholders with NaN values for all measures.
        if backfill_qids is not None:
            backfill_count = 0
            for qid in backfill_qids:
                if qid not in rtr_perquery:
                    backfill_count += 1
                    for m in measures:
                        rtr_perquery[qid][rev_mapping.get(m, str(m))] = float('NaN')
            if backfill_count > 0:
                warn(f'{backfill_count} topic(s) not found in qrels. Scores for these topics are given as NaN and should not contribute to averages.')
        return rtr_perquery
    assert backfill_qids is None, "backfill_qids only supported when perquery=True"
    
    metric_agg = {rev_mapping.get(m, str(m)): m.aggregator() for m in measures}
    for metric in seq:
        measure_name = rev_mapping.get(metric.measure, str(metric.measure))
        metric_agg[measure_name].add(metric.value)
    
    rtr_aggregated : Dict[str,float] = {} # measure -> value
    for m_name in metric_agg:
        rtr_aggregated[m_name] = metric_agg[m_name].result()
    return rtr_aggregated

def _validate_R_is_res(df : pd.DataFrame):
    found = []
    unfound = []
    for c in ["qid", "docno", "score", "rank"]:
        if c in df.columns:
            found.append(c)
        else:
            unfound.append(c)
    if len(unfound):
        raise TypeError("save_dir was set, but results dont look like R (expected and found %s, missing %s). You probably need to set save_format kwarg, "
                        "e.g. save_format=pickle" %
                        (str(found), str(unfound)))


def _save_file_path(save_dir: str, name: str, save_format: SAVEFORMAT_TYPE) -> str:
    """Build the system's result filename using the extension for its save format."""
    if save_format == 'trec':
        ext = 'res.gz'
    elif isinstance(save_format, types.ModuleType):
        ext = 'mod'
    elif isinstance(save_format, tuple):
        ext = 'custom'
    else:
        raise ValueError("Unrecognised save_mode %s" % str(save_format))
    return os.path.join(save_dir, "%s.%s" % (name, ext))


def _prepare_save_file(save_file: str, save_mode: SAVEMODE_TYPE | None,
                       save_format: SAVEFORMAT_TYPE, *, remove_on_overwrite: bool = True) -> pd.DataFrame | None:
    """Apply the existing-file policy, returning saved results only when reusing.

    Removal can be deferred until writing so that unexecuted tree branches retain their files.
    """
    if not os.path.exists(save_file):
        return None
    if save_mode == 'reuse':
        if save_format == 'trec':
            return pt.io.read_results(save_file)
        if isinstance(save_format, types.ModuleType):
            with pt.io.autoopen(save_file, 'rb') as fin:
                return save_format.load(fin)
        if isinstance(save_format, tuple) and len(save_format) == 2:
            with pt.io.autoopen(save_file, 'rb') as fin:
                return save_format[0](fin)
        raise ValueError("Unknown save_format %s" % str(save_format))
    if save_mode == 'overwrite':
        if remove_on_overwrite:
            os.remove(save_file)
    elif save_mode == 'warn':
        warn(("save_dir is set, but the file '%s' already exists. If you are aware of are happy to reuse this " % save_file)+
             "file to speed up evaluation, set save_mode='reuse'; if you want to overwrite it, set save_mode='overwrite'."+
             " To make this condition an error, use save_mode='error'.")
    elif save_mode == 'error':
        raise ValueError(("save_dir is set, but the file '%s' already exists. If you are aware of are happy to reuse this " % save_file)+
                         "file to speed up evaluation, set save_mode='reuse'; if you want to overwrite it, set save_mode='overwrite'."+
                         "To make this condition a warning, use save_mode='warn'.")
    else:
        raise ValueError("Unknown save_mode argument '%s', valid options are 'error', 'warn', 'reuse' or 'overwrite'." % save_mode)
    return None


def _write_save_file(res: pd.DataFrame, save_file: str, save_format: SAVEFORMAT_TYPE,
                     append: bool = False) -> None:
    """Write system results in the configured format, optionally appending TREC batches."""
    if save_format == 'trec':
        _validate_R_is_res(res)
        pt.io.write_results(res, save_file, append=append)
    elif isinstance(save_format, types.ModuleType):
        with pt.io.autoopen(save_file, 'wb') as fout:
            save_format.dump(res, fout)
    elif isinstance(save_format, tuple) and len(save_format) == 2:
        with pt.io.autoopen(save_file, 'wb') as fout:
            save_format[1](res, fout)
    else:
        raise ValueError("Unknown save_format %s" % str(save_format))


def _run_and_evaluate(
        system : SYSTEM_OR_RESULTS_TYPE,
        topics : pd.DataFrame | None,
        qrels: pd.DataFrame,
        metrics : MEASURES_TYPE,
        pbar : tqdm_module.tqdm | None = None,
        save_mode : SAVEMODE_TYPE | None = None,
        save_file : str | None = None,
        save_format : SAVEFORMAT_TYPE = 'trec',
        perquery : bool = False,
        batch_size : int | None = None,
        backfill_qids : Sequence[str] | None = None,
        withheld_filter: pt.Transformer | None = None):

    if pbar is None:
        pbar = pt.tqdm(disable=True)

    metrics, rev_mapping = _convert_measures(metrics)
    qrels = pt.model.to_ir_measures(qrels)
    from timeit import default_timer as timer
    runtime : float = 0.
    num_q = qrels['query_id'].nunique()
    if save_file is not None:
        saved = _prepare_save_file(save_file, save_mode, save_format)
        if saved is not None:
            system = saved

    res : pd.DataFrame
    # if its a DataFrame, use it as the results
    if isinstance(system, pd.DataFrame):
        res = coerce_dataframe_types(system)
        # Reused runs bypass the pipeline filter. Match IDs after restoring their string types.
        if withheld_filter is not None:
            res = withheld_filter.transform(res)
        if len(res) == 0:
            if topics is None:
                raise ValueError("No topics specified, and no results in dataframe")
            else:
                raise ValueError("%d topics, but no results in dataframe" % len(topics))
        evalMeasuresDict = _ir_measures_to_dict(
            ir_measures.iter_calc(metrics, qrels, pt.model.to_ir_measures(res)),
            metrics,
            rev_mapping,
            num_q,
            perquery,
            backfill_qids)
        pbar.update()

    elif batch_size is None:

        assert topics is not None, "topics must be specified"
        #transformer, evaluate all queries at once

        starttime = timer()
        res = system.transform(topics)
        endtime = timer()
        runtime =  float(endtime - starttime) * 1000.

        # write results to save_file; we can be sure this file does not exist
        if save_file is not None:
            _write_save_file(res, save_file, save_format)
        res = coerce_dataframe_types(res)

        if len(res) == 0:
            raise ValueError("%d topics, but no results received from %s" % (len(topics), str(system)) )

        evalMeasuresDict = _ir_measures_to_dict(
            ir_measures.iter_calc(metrics, qrels, pt.model.to_ir_measures(res)),
            metrics,
            rev_mapping,
            num_q,
            perquery,
            backfill_qids)
        pbar.update()
    else:
        assert topics is not None, "topics must be specified"
        if save_file is not None:
            # only 
            assert save_format == 'trec', 'save_format=%s is not supported when save_dir is enabled and batch_size is not None' % str(save_format)

        #transformer, evaluate queries in batches
        assert batch_size > 0
        starttime = timer()
        evalMeasuresDict = {}
        remaining_qrel_qids = set(qrels.query_id)
        try:
            batch_topics : pd.DataFrame
            for i, (res, batch_topics) in enumerate( system.transform_gen(topics, batch_size=batch_size, output_topics=True)):
                if len(res) == 0:
                    raise ValueError("batch of %d topics, but no results received in batch %d from %s" % (len(batch_topics), i, str(system) ) )
                endtime = timer()
                runtime += (endtime - starttime) * 1000.

                # write results to save_file; we will append for subsequent batches
                if save_file is not None:
                    _write_save_file(res, save_file, save_format, append=i > 0)

                res = coerce_dataframe_types(res)
                batch_qids = set(batch_topics.qid)
                batch_qrels = qrels[qrels.query_id.isin(batch_qids)] # filter qrels down to just the qids that appear in this batch
                remaining_qrel_qids.difference_update(batch_qids)
                batch_backfill = [qid for qid in backfill_qids if qid in batch_qids] if backfill_qids is not None else None
                evalMeasuresDict.update(_ir_measures_to_dict( # type: ignore[arg-type]
                    ir_measures.iter_calc(metrics, batch_qrels, pt.model.to_ir_measures(res)),
                    metrics,
                    rev_mapping,
                    num_q,
                    perquery=True,
                    backfill_qids=batch_backfill))
                pbar.update()
                starttime = timer()
        except:
            # if an error is thrown, we need to clean up our existing file
            if save_file is not None and os.path.exists(save_file):
                os.remove(save_file)
            raise
        if remaining_qrel_qids:
            # there are some qids in the qrels that were not in the topics. Get the default values for these and update evalMeasuresDict
            missing_qrels = qrels[qrels.query_id.isin(remaining_qrel_qids)]
            empty_res = pd.DataFrame([], columns=['query_id', 'doc_id', 'score'])
            evalMeasuresDict.update(_ir_measures_to_dict( # type: ignore[arg-type]
                ir_measures.iter_calc(metrics, missing_qrels, empty_res),
                metrics,
                rev_mapping,
                num_q,
                perquery=True))
        if not perquery:
            # aggregate measures if not in per query mode
            aggregators: Dict[str, Any] = {rev_mapping.get(m, str(m)): m.aggregator() for m in metrics}
            q : str
            for q in evalMeasuresDict:
                for metric in metrics:
                    s_metric = rev_mapping.get(metric, str(metric))
                    aggregators[s_metric].add(evalMeasuresDict[q][s_metric]) #type: ignore
            evalMeasuresDict = {m: agg.result() for m, agg in aggregators.items()}
    return (runtime / num_q, evalMeasuresDict)
