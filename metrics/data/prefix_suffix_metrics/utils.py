import typing
import pandas as pd


def _get_prefixes_of_trace(trace: typing.List[str]) -> typing.Set[typing.Tuple[str]]:
    prefixes = [trace[:i] for i in range(1, len(trace))]
    unique_prefixes = set(tuple(prefix) for prefix in prefixes)
    return unique_prefixes


def _get_suffixes_of_trace(trace: typing.List[str]) -> typing.Set[typing.Tuple[str]]:
    suffixes = [trace[i:] for i in range(1, len(trace))]
    unique_suffixes = set(tuple(suffix) for suffix in suffixes)
    return unique_suffixes


def get_prefixes_of_event_log(event_log: pd.DataFrame) -> typing.Set[typing.Tuple[str]]:
    all_prefixes = []
    for case_id, trace in event_log.groupby('case:concept:name'):
        trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
        prefixes = _get_prefixes_of_trace(trace_as_list)
        all_prefixes.extend(prefixes)
    return set(all_prefixes)


def get_suffixes_of_event_log(event_log: pd.DataFrame) -> typing.Set[typing.Tuple[str]]:
    all_suffixes = []
    for case_id, trace in event_log.groupby('case:concept:name'):
        trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
        suffixes = _get_suffixes_of_trace(trace_as_list)
        all_suffixes.extend(suffixes)

    return set(all_suffixes)
