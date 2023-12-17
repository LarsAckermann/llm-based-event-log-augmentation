import array
import dataclasses
import json
import typing
from datetime import datetime

import langchain.output_parsers.pydantic as lc_pydantic
import langchain.prompts as lc_prompts
import langchain.pydantic_v1 as lc_pydantic_v1
import pandas as pd
from langchain.prompts import chat as lc_chat

from utils import event_log_utils


@dataclasses.dataclass
class TaskDescription:
    system_prompt: str

    def __post_init__(self):
        TaskDescription.validate_system_prompt(self.system_prompt)

    @staticmethod
    def validate_system_prompt(sys_prompt: str):
        assert sys_prompt, '"task_description" must not be empty or null"'
        assert '{event_log}' in sys_prompt, 'Placeholder "event_log" missing!'
        assert '{activities}' in sys_prompt, 'Placeholder "activities" missing!'
        assert '{resources}' in sys_prompt, 'Placeholder "resources" missing!'


class EventOutputSchema(lc_pydantic.BaseModel):
    event_data: typing.List[typing.Union[str, datetime]] = lc_pydantic_v1.Field(
        description='Array of event details in the form [<activity>, <resource>, <timestamp>]')

    # activity: str = lc_pydantic_v1.Field('One working step in a process')
    # resource: str = lc_pydantic_v1.Field('Performer of the activity (e.g., role or name)')
    # timestamp: str = lc_pydantic_v1.Field('Timestamp when activity has been executed (format yyyy-MM-dd HH:mm)')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)


class TraceOutputSchema(lc_pydantic.BaseModel):
    events: typing.List[EventOutputSchema] = lc_pydantic_v1.Field(
        description='Sequence of events forming a record of one process execution')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)


class EventLogOutputSchema(lc_pydantic.BaseModel):
    traces: typing.List[TraceOutputSchema] = lc_pydantic_v1.Field(
        description='Collection of traces forming a set of process executions')

    def to_json(self):
        return json.dumps(self, default=lambda o: o.__dict__,
                          sort_keys=True, indent=4)


def create_system_message(task_description: TaskDescription, activities: typing.Set[str], resources: typing.List[str],
                          event_log: pd.DataFrame) -> lc_chat.BaseMessage:
    system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate.from_template(
        template=task_description.system_prompt,
        input_variables=['event_log', 'activities', 'resources'])

    event_log_as_string = event_log_utils.format_event_log_for_llm(event_log).to_json()
    system_message = system_message_prompt_template.format(
        event_log=event_log_as_string,
        activities=activities,
        resources=resources)

    print(f'System message: {system_message}')
    return system_message


def create_input_message_prompt_template(
        output_parser: lc_pydantic.PydanticOutputParser) -> lc_prompts.HumanMessagePromptTemplate:
    template = lc_prompts.PromptTemplate(
        template='Input:\n {input}',
        input_variables=['input'],
        partial_variables={'format_instructions': output_parser.get_format_instructions()}
    )
    return lc_prompts.HumanMessagePromptTemplate.from_template('{input}', partial_variables={
        'format_instructions': output_parser.get_format_instructions()})
    # return input_prompt_template.format(input=input_as_string)
