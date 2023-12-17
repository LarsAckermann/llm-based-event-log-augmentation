import json
import random
import typing
import uuid

import numpy as np
import pandas as pd
from pm4py.objects.log.obj import EventLog

from augmentation.model.llm_input_output import EventOutputSchema, TraceOutputSchema, EventLogOutputSchema


def get_case_ids(event_log: EventLog | pd.DataFrame) -> typing.Set:
    if isinstance(event_log, EventLog):
        return set([trace.attributes['concept:name'] for trace in event_log])
    else:
        return set([s for s in event_log['case:concept:name'].unique()])


def get_activities(event_log: pd.DataFrame) -> typing.Set[str]:
    return set([s for s in event_log['concept:name'].unique()])


def get_resources(event_log: pd.DataFrame) -> typing.List[str]:
    return event_log['org:resource'].unique().tolist()


def sample_traces(event_log: pd.DataFrame, num_samples: int, strategy: str) -> typing.List[pd.DataFrame]:
    assert strategy in ['uniform', 'rarity']

    cases = event_log['case:concept:name'].unique()
    if len(cases.tolist()) < num_samples:
        raise ValueError(f'Sampling {num_samples} traces, but log only contains {len(cases.tolist())}, '
                         f'returning only {num_samples} traces!')
    else:
        if strategy == 'uniform':
            cases = _sample_cases_uniformly(event_log, num_samples, cases)
        else:
            cases = _sample_cases_by_rarity(event_log, num_samples, cases)
    return [
        event_log[event_log['case:concept:name'] == c] for c in cases
    ]


def _sample_cases_uniformly(_: pd.DataFrame, num_samples: int, cases: str) -> typing.Iterable[str]:
    return np.random.choice(cases, num_samples, replace=False)


def _sample_cases_by_rarity(event_log: pd.DataFrame, num_samples: int, cases: str) -> typing.Iterable[str]:
    trace_variants: typing.Dict[str, typing.List[str]] = {}
    for case in cases:
        trace = event_log[event_log['case:concept:name'] == case]
        trace_id = get_trace_flow(trace)
        if trace_id not in trace_variants:
            trace_variants[trace_id] = []
        trace_variants[trace_id].append(case)
    traces_count = [len(traces) for traces in trace_variants.values()]
    total_count = sum(traces_count)

    # invert the chance to draw this trace --> rare = high chance, common = low chance
    p = [total_count / v for v in traces_count]

    # rescale to sum(p) == 1.0
    total_count = sum(p)
    p = [v / total_count for v in p]

    selected_trace_variants = np.random.choice(list(trace_variants.keys()), num_samples, replace=True, p=p)
    return [random.choice(trace_variants[trace_variant_id]) for trace_variant_id in selected_trace_variants]


def get_trace_flow(trace: pd.DataFrame) -> str:
    return ' >> '.join([e for e in trace['concept:name']])


def trace_contains_activity(trace: pd.DataFrame, activity: str) -> bool:
    return activity in trace['concept:name'].unique()


def get_trace_prefix(trace: pd.DataFrame, prefix_length=2) -> pd.DataFrame:
    return trace.head(prefix_length)


def get_num_traces(event_log: pd.DataFrame) -> int:
    return len(event_log['case:concept:name'].unique().tolist())


def get_trace_length(trace: pd.DataFrame) -> int:
    return len(trace.index)


def format_trace(trace: pd.DataFrame, masking_probability=0.0) -> str:
    formatted_events = []
    for event in trace.iterrows():
        formatted_event = format_event(event[1], masking_probability)
        formatted_events.append(formatted_event)
    return ' >> '.join(formatted_events)


def format_event(event: pd.Series, masking_probability=.0) -> str:
    activity = format_event_data(event, 'concept:name', masking_probability)
    resource = format_event_data(event, 'org:resource', masking_probability)
    timestamp = format_event_data(event, 'time:timestamp', masking_probability)
    return f'{activity}"|"{resource}"|"{timestamp}'


def format_event_data(event: pd.Series, key: str, masking_probability=.0) -> str:
    if random.random() < masking_probability:
        return '?'
    event_data_attribute = event[key]
    if not isinstance(event_data_attribute, str):
        event_data_attribute = str(event_data_attribute)
    return event_data_attribute


def format_event_log_for_llm(event_log: pd.DataFrame, masking_probability=.0) -> EventLogOutputSchema:
    event_log_output = EventLogOutputSchema(traces=[])
    for case_id, trace in event_log.groupby(by='case:concept:name'):
        trace_for_llm = format_trace_for_llm(trace, masking_probability)
        event_log_output.traces.append(trace_for_llm)
    return event_log_output


def format_trace_for_llm(trace: pd.DataFrame, masking_probability=.0) -> TraceOutputSchema:
    trace_output = TraceOutputSchema(events=[])
    for event in trace.iterrows():
        formatted_event = format_event_for_llm(event[1], masking_probability)
        trace_output.events.append(formatted_event)
    return trace_output


def format_event_for_llm(event: pd.Series, masking_probability=.0) -> EventOutputSchema:
    activity = format_event_data(event, 'concept:name', masking_probability)
    resource = format_event_data(event, 'org:resource', masking_probability)
    timestamp = format_event_data(event, 'time:timestamp', masking_probability)
    event_output = EventOutputSchema(event_data=[activity, resource, timestamp])
    return event_output


def parse_trace(formatted_trace: str, attributes: typing.List[str] = None) -> pd.DataFrame:
    if formatted_trace.find('\\n'):
        formatted_events = formatted_trace.split('\\n')
    if formatted_trace.find('>>'):
        formatted_events = formatted_trace.split('>>')
    else:
        formatted_events = formatted_trace.split(' >> ')

    case_id = f'case_{uuid.uuid4()}'
    events = [parse_event(e, case_id, attributes) for e in formatted_events]
    return pd.concat(events)


def parse_event(formatted_event: str, case_id: str, attributes: typing.List[str] = None) -> pd.DataFrame:
    if attributes is None:
        attributes = ['concept:name', 'org:resource', 'time:timestamp', 'case:concept:name']
    # strip leading and trailing quotation marks "
    formatted_event = formatted_event[1:-1]
    activity, resource, timestamp = formatted_event.split('"|"')
    event = pd.DataFrame([[activity, resource, timestamp, case_id]], columns=attributes)
    event['time:timestamp'] = pd.to_datetime(event['time:timestamp'])
    return event


def format_event_log(event_log: pd.DataFrame) -> str:
    return format_trace(event_log)
