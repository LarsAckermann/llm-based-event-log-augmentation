import re
import typing
import uuid

import pandas as pd
from langchain import schema as lc_schema

from augmentation.utils import load_prompt

RESULT_MARKER = '# RESULT #'
FORMATTING_PATH_KEY = 'formatting_path'


class CompactEventChainOutputParser(lc_schema.BaseOutputParser[pd.DataFrame]):

    def __init__(self, formatting_instructions: str):
        super().__init__()
        # TODO: Ugly!
        CompactEventChainOutputParser.get_format_instructions = lambda x: formatting_instructions

    def parse(self, text: str) -> pd.DataFrame:
        try:
            return self._parse_log(text)
        except ValueError as e:
            name = pd.DataFrame.__name__
            msg = f"Failed to parse {name} from completion: {text}. Got: {e}"
            raise lc_schema.OutputParserException(msg, llm_output=text)

    def get_format_instructions(self) -> str:
        raise NotImplementedError('Override this method dynamically (e.g., lambda) to make format instructions dynamic!')


    @property
    def _type(self) -> str:
        return "eventchain"

    def _parse_log(self, formatted_log: str, attributes: typing.List[str] = None) -> pd.DataFrame:
        augmentation_results = []

        if RESULT_MARKER in formatted_log:
            log_to_parse = formatted_log.split(RESULT_MARKER)[1].strip()
        else:
            log_to_parse = formatted_log.strip()

        for trace_string in re.split(r'\n+', log_to_parse):
            augmentation_results.append(self._parse_trace(trace_string.strip()))
        return pd.concat(augmentation_results)

    def _parse_trace(self, formatted_trace: str, attributes: typing.List[str] = None) -> pd.DataFrame:
        if formatted_trace.find('\n'):
            formatted_events = formatted_trace.split('\n')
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
        activity = activity.strip('"\n\\n')
        timestamp = timestamp.strip()
        timestamp = timestamp.strip('"\n\\n')
        timestamp = pd.to_datetime(timestamp, utc=True)
        # event = pd.DataFrame([[activity, resource, timestamp, case_id]], columns=attributes)
        event = pd.DataFrame([[activity, timestamp, case_id]], columns=attributes)
        return event
