import typing

import pandas as pd
import pm4py
from pm4py.objects.log.obj import EventLog

#model = pm4py.read_bpmn('./data/')

def get_case_ids(event_log: EventLog | pd.DataFrame) -> typing.Set:
    if isinstance(event_log, EventLog):
        return set([trace.attributes['concept:name'] for trace in event_log])
    else:
        return set([s for s in event_log['case:concept:name'].unique()])


def get_activities(event_log: pd.DataFrame) -> typing.Set[str]:
    return set([s for s in event_log['concept:name'].unique()])


def get_variants(event_log: pd.DataFrame):
    df = event_log.copy()
    df_trace_idx = df.groupby('case:concept:name').cumcount()
    df['@@index_in_trace'] = df_trace_idx

    variants = []
    df = df.sort_values(['case:concept:name', '@@index_in_trace']).groupby('case:concept:name')
    for groupName, df_group in df:
        variants.append(' '.join([event['concept:name'] + "|" for _, event in df_group.iterrows()]))

    return set(variants)


def filter_by_cases(event_log: pd.DataFrame, case_ids: typing.List[str]):
    df = event_log.loc[event_log['case:concept:name'].isin(case_ids)]
    return df


def only_control_flow(trace) -> str:
    return ' '.join([event['concept:name'] + "|" for event in trace])

