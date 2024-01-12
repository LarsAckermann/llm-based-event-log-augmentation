import dataclasses
import typing

import langchain.prompts as lc_prompts
import pandas as pd
from langchain import schema as lc_schema
from langchain.prompts import chat as lc_chat

from augmentation.utils import input_formatter
import tiktoken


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
        # assert '{resources}' in sys_prompt, 'Placeholder "resources" missing!'


def create_system_message(task_description: TaskDescription, activities: typing.Set[str], resources: typing.List[str],
                          event_log: pd.DataFrame, number_of_output_traces: int) -> lc_chat.BaseMessage:
    system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate.from_template(
        template=task_description.system_prompt,
        # input_variables=['event_log', 'activities', 'resources'])
        input_variables=['number_of_output_traces', 'event_log', 'activities'])

    event_log_as_string = input_formatter.format_event_log(event_log)
    system_message = system_message_prompt_template.format(
        event_log=event_log_as_string,
        activities=activities,
        amount=number_of_output_traces)
        # resources=resources)

    print(f'System message: {system_message}')
    return system_message


def create_input_message_prompt_template(
        parser: lc_schema.BaseOutputParser, input_trace: str) -> lc_schema.BaseMessage:
    input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
        '{format_instructions}\nInput:\n{input}',
        input_variables=['format_instructions', 'input'],
        partial_variables={
            'format_instructions':
                parser.get_format_instructions()})
    return input_prompt_template.format(input=input_trace, format_instructions=parser.get_format_instructions())
