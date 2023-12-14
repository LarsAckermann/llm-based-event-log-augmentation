import uuid

import pandas as pd

from augmentation.model.llm_input_output import EventLogOutputSchema, EventOutputSchema

attributes = ['concept:name', 'org:resource', 'time:timestamp', 'case:concept:name']


def event_to_dataframe(event: EventOutputSchema, case_id: str) -> pd.DataFrame:
    event = pd.DataFrame([[event.activity, event.resource, event.timestamp, case_id]], columns=attributes)
    event['time:timestamp'] = pd.to_datetime(event['time:timestamp'])
    return event


def log_to_dataframe(event_log_output: EventLogOutputSchema) -> pd.DataFrame:
    all_events = []
    for trace in event_log_output.traces:
        case_id = f'case_{uuid.uuid4()}'
        events = [event_to_dataframe(event, case_id) for event in trace.events]
        all_events.append(events)
    return pd.concat(all_events)