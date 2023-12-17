import datetime
import typing
import uuid

import pandas as pd

from augmentation.model.llm_input_output import EventLogOutputSchema, EventOutputSchema, TraceOutputSchema

attributes = ['concept:name', 'org:resource', 'time:timestamp', 'case:concept:name']


def event_data_array_to_case_event_array(event: EventOutputSchema, case_id: str) -> typing.List[str | datetime.datetime]:
    timestamp = pd.to_datetime(event.event_data[2])
    return [event.event_data[0], event.event_data[1], timestamp, case_id]


def event_to_dataframe(event: EventOutputSchema, case_id: str) -> pd.DataFrame:
    event = pd.DataFrame([event_data_array_to_case_event_array(event, case_id)], columns=attributes)
    return event


def log_to_dataframe(event_log_output: EventLogOutputSchema) -> pd.DataFrame:
    all_events = []
    for trace in event_log_output.traces:
        case_id = f'case_{uuid.uuid4()}'
        events = [event_to_dataframe(event, case_id) for event in trace.events]
        all_events.append(events)
    return pd.concat(all_events)


def trace_to_dataframe(trace: TraceOutputSchema) -> pd.DataFrame:
    case_id = f'case_{uuid.uuid4()}'
    events = [event_to_dataframe(event, case_id) for event in trace.events]
    return pd.concat(events)
