import typing

import pandas as pd
from pm4py.objects.log.obj import EventLog


def get_case_ids(event_log: EventLog | pd.DataFrame) -> typing.Set:
    if isinstance(event_log, EventLog):
        return set([trace.attributes['concept:name'] for trace in event_log])
    else:
        return set([s for s in event_log['case:concept:name'].unique()])


def get_activities(event_log: pd.DataFrame) -> typing.Set[str]:
    return set([s for s in event_log['concept:name'].unique()])
