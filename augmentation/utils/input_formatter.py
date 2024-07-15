import random
import typing

import pandas as pd

from augmentation.model.output_schema import EventLogOutputSchema, TraceOutputSchema, EventOutputSchema
from utils import event_log_utils

TRACE_SEPARATOR = '\n'
EVENT_SEPARATOR = ' > '


# FORMAT A LOG AS STRING:
def format_event_log(event_log: pd.DataFrame, masking_probability=.0) -> str:
    traces = []
    for index, case_id, trace in enumerate(event_log_utils.get_traces(event_log)):
        traces.append(format_trace(index, trace, masking_probability))
    return join_formatted_traces(traces=traces)


def join_formatted_traces(traces: typing.List[str]) -> str:
    return TRACE_SEPARATOR.join(traces)


def format_trace(index: int, trace: pd.DataFrame, masking_probability=.0) -> str:
    formatted_events = []
    for pos, event in trace.iterrows():
        formatted_event = format_event(event, masking_probability)
        formatted_events.append(formatted_event)
    return f'{" > ".join(formatted_events)}'


def format_event(event: pd.Series, masking_probability=.0) -> str:
    activity = format_event_data(event, 'concept:name', masking_probability)
    # resource = format_event_data(event, 'org:resource', masking_probability)
    timestamp = format_event_data(event, 'time:timestamp', masking_probability)
    # return f'{activity}|{resource}|{timestamp}'
    return f'"{activity}"|"{timestamp}"'


def format_event_data(event: pd.Series, key: str, masking_probability=.0) -> str:
    if random.random() < masking_probability:
        return '?'
    event_data_attribute = event[key]
    if not isinstance(event_data_attribute, str):
        event_data_attribute = str(event_data_attribute)
    return event_data_attribute


# FORMAT A LOG AS JSON:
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
