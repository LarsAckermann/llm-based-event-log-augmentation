import typing
import uuid

import pandas as pd
from langchain import schema as lc_schema

COMPACT_EVENT_CHAIN_FORMAT_INSTRUCTIONS = """The output should be formatted as a string following the schema below. 
Write all traces line by line (separator: \\n) Each trace consists of events, separated by >, each event consists of 
attributes, separated by | and enclosed in ".\n
The first attribute is the Activity, describing what was done in this event. The second attribute is the Resource, 
that triggered the event. The third attribute is the Timestamp, that describes when the event was triggered.
It is essential that you generate exactly the specified number of traces. Do not include anything but traces in your responses!

An example of a valid output consisting of two traces is:
"Apply for trip" | "Employee" | "2010-12-30 10:02:00+00:00" > "Approve application" | "CEO" | "2010-12-30 10:45:00+00:00"\n
"Apply for trip" | "Employee" | "2011-08-12 08:38:17+00:00" > "Reject application" | "CEO" | "2011-08-14 11:56:02+00:00"
"""

COMPACT_EVENT_CHAIN_FORMAT_INSTRUCTIONS_NO_RESOURCE = """The output should be formatted as a string following the schema below. 
Write all traces line by line (separator: \\n) Each trace consists of events, separated by >, each event consists of 
attributes, separated by | and enclosed in ".\n
The first attribute is the Activity, describing what was done in this event. The second attribute is the Timestamp, that describes when the event was triggered.
It is essential that you generate exactly the specified number of traces. Do not include anything but traces in your responses!

An example of a valid output consisting of two traces is:
"Apply for trip" | "2010-12-30 10:02:00+00:00" > "Approve application" | "2010-12-30 10:45:00+00:00"\n
"Apply for trip" | "2011-08-12 08:38:17+00:00" > "Reject application" | "2011-08-14 11:56:02+00:00"
"""

COMPACT_EVENT_CHAIN_FORMAT_INSTRUCTIONS_NO_RESOURCE_CONDENSED_TIME = """The output should be formatted as a string following the schema below. 
Write all traces line by line (separator: \\n) Each trace consists of events, separated by >, each event consists of 
attributes, separated by | and enclosed in ".\n
The first attribute is the Activity, describing what was done in this event. The second attribute is the Timestamp, that describes when the event was triggered.
It is essential that you generate exactly the specified number of traces. Do not include anything but traces in your responses!

An example of a valid output consisting of two traces is:
"Apply for trip" | "2010-12-30 10:02:00" > "Approve application" | "2010-12-30 10:45:00"\n
"Apply for trip" | "2011-08-12 08:38:17" > "Reject application" | "2011-08-14 11:56:02"
"""


class CompactEventChainOutputParser(lc_schema.BaseOutputParser[pd.DataFrame]):
    def parse(self, text: str) -> pd.DataFrame:
        try:
            return self._parse_log(text)
        except ValueError as e:
            name = pd.DataFrame.__name__
            msg = f"Failed to parse {name} from completion: {text}. Got: {e}"
            raise lc_schema.OutputParserException(msg, llm_output=text)

    def get_format_instructions(self) -> str:
        return COMPACT_EVENT_CHAIN_FORMAT_INSTRUCTIONS_NO_RESOURCE_CONDENSED_TIME

    @property
    def _type(self) -> str:
        return "eventchain"

    def _parse_log(self, formatted_log: str, attributes: typing.List[str] = None) -> pd.DataFrame:
        augmentation_results = []
        for trace_string in formatted_log.strip().split('\n'):
            augmentation_results.append(self._parse_trace(trace_string.strip()))
        return pd.concat(augmentation_results)

    def _parse_trace(self, formatted_trace: str, attributes: typing.List[str] = None) -> pd.DataFrame:
        if formatted_trace.find('\\n'):
            formatted_events = formatted_trace.split('\\n')
        if formatted_trace.find('>'):
            formatted_events = formatted_trace.split('>')
        else:
            formatted_events = formatted_trace.split(' > ')

        case_id = f'case_{uuid.uuid4()}'
        events = [self._parse_event(e, case_id, attributes) for e in formatted_events]
        return pd.concat(events)

    def _parse_event(self, formatted_event: str, case_id: str, attributes: typing.List[str] = None) -> pd.DataFrame:
        if attributes is None:
            # attributes = ['concept:name', 'org:resource', 'time:timestamp', 'case:concept:name']
            attributes = ['concept:name', 'time:timestamp', 'case:concept:name']
        # activity, resource, timestamp = formatted_event.split('|')
        activity, timestamp = formatted_event.split('|')
        # strip leading and trailing quotation marks "
        activity = activity.strip()
        activity = activity.strip('"')
        # resource = resource.strip()[1:-1]
        timestamp = timestamp.strip()
        timestamp = timestamp.strip('"')

        # event = pd.DataFrame([[activity, resource, timestamp, case_id]], columns=attributes)
        event = pd.DataFrame([[activity, timestamp, case_id]], columns=attributes)
        event['time:timestamp'] = pd.to_datetime(event['time:timestamp'])
        return event
