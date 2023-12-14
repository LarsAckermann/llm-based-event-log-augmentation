import dataclasses
import typing

import langchain.output_parsers.pydantic as lc_pydantic
import langchain.prompts as lc_prompts
import langchain.pydantic_v1 as lc_pydantic_v1
import pandas as pd
from langchain.prompts import chat as lc_chat

input_prompt_template = lc_chat.HumanMessagePromptTemplate(template='Input:\n {input}')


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
    activity: str = lc_pydantic_v1.Field('One working step in a process')
    resource: str = lc_pydantic_v1.Field('Performer of the activity (e.g., role or name)')
    timestamp: str = lc_pydantic_v1.Field('Timestamp when activity has been executed (format yyyy-MM-dd HH:mm)')


class TraceOutputSchema(lc_pydantic.BaseModel):
    events: typing.List[EventOutputSchema] = lc_pydantic_v1.Field(
        description='Sequence of events forming a record of one process execution')


class EventLogOutputSchema(lc_pydantic.BaseModel):
    traces: typing.List[TraceOutputSchema] = lc_pydantic_v1.Field(
        description='Collection of traces forming a set of process executions')


def input_prompt_template(input_as_string: str,
                          output_parser: lc_pydantic.PydanticOutputParser) -> lc_chat.BaseMessage:
    prompt = lc_prompts.HumanMessagePromptTemplate(
        template=input_prompt_template,
        input_variables=['input'],
        partial_variables={'format_instructions': output_parser.get_format_instructions()}
    )

    return prompt.format(input=input_as_string)
