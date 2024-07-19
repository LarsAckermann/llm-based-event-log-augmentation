import datetime
import json
import typing
import uuid

import langchain.output_parsers.pydantic as lc_pydantic
import langchain_core.pydantic_v1 as lc_pydantic_v1
import pandas as pd

attributes = ['concept:name', 'org:resource', 'time:timestamp', 'case:concept:name']


class EventOutputSchema(lc_pydantic_v1.BaseModel):
    event_data: typing.List[typing.Union[str, datetime.datetime]] = lc_pydantic_v1.Field(
        description='Array of event details in the form [<activity>, <resource>, <timestamp>]')

    # activity: str = lc_pydantic_v1.Field('One working step in a process')
    # resource: str = lc_pydantic_v1.Field('Performer of the activity (e.g., role or name)')
    # timestamp: str = lc_pydantic_v1.Field('Timestamp when activity has been executed (format yyyy-MM-dd HH:mm)')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)

    def to_dataframe(self, case_id: str) -> pd.DataFrame:
        event = pd.DataFrame([event_data_array_to_case_event_array(self, case_id)], columns=attributes)
        return event


class TraceOutputSchema(lc_pydantic_v1.BaseModel):
    events: typing.List[EventOutputSchema] = lc_pydantic_v1.Field(
        description='Sequence of events forming a record of one process execution')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)

    def to_dataframe(self) -> pd.DataFrame:
        case_id = f'case_{uuid.uuid4()}'
        events = [self.event_to_dataframe(event, case_id) for event in self.events]
        return pd.concat(events)


class EventLogOutputSchema(lc_pydantic_v1.BaseModel):
    traces: typing.List[TraceOutputSchema] = lc_pydantic_v1.Field(
        description='Collection of traces forming a set of process executions')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)

    def to_dataframe(self) -> pd.DataFrame:
        all_events = []
        for trace in self.traces:
            case_id = f'case_{uuid.uuid4()}'
            events = [event.to_dataframe(case_id) for event in trace.events]
            all_events.append(events)
        return pd.concat(all_events)


def event_data_array_to_case_event_array(event: EventOutputSchema, case_id: str) -> typing.List[
    str | datetime.datetime]:
    timestamp = pd.to_datetime(event.event_data[2])
    return [event.event_data[0], event.event_data[1], timestamp, case_id]
