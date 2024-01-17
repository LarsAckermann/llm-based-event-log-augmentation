import dataclasses
import typing

import langchain.prompts as lc_prompts
import pandas as pd
from langchain import schema as lc_schema
from langchain.prompts import chat as lc_chat
import langchain_core.messages as lc_c_messages

from augmentation.utils import input_formatter, log_partitioner
from augmentation.utils.log_partitioner import InputPartitioner


@dataclasses.dataclass
class TaskDescription:
    system_prompt: str

    def __post_init__(self):
        TaskDescription.validate_system_prompt(self.system_prompt)

    @staticmethod
    def validate_system_prompt(sys_prompt: str):
        d: lc_c_messages.BaseMessage
        assert sys_prompt, '"task_description" must not be empty or null"'
        assert '{event_log}' in sys_prompt, 'Placeholder "event_log" missing!'
        assert '{activities}' in sys_prompt, 'Placeholder "activities" missing!'
        # assert '{resources}' in sys_prompt, 'Placeholder "resources" missing!'


def create_system_message(task_description: TaskDescription, activities: typing.Set[str]) -> lc_c_messages.BaseMessage:
    system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate.from_template(
        template=task_description.system_prompt,
        input_variables=['activities'])

    system_message = system_message_prompt_template.format(
        activities=activities,
        # TODO: This should be refactored. It should be possible to select event payload fields in augmentation config.
        # resources=resources
    )

    print(f'System message: {system_message}')
    return system_message

def create_event_log_messages(event_log: pd.DataFrame, model_name: str, max_tokens: int) -> typing.List[lc_c_messages.AIMessage]:
    log_input_partitioning = InputPartitioner.partition_log_reading(event_data=event_log, max_tokens=max_tokens, model_name=model_name)



def create_input_message_prompt_template_with_format_instructions(
        parser: lc_schema.BaseOutputParser, input_trace: str,
        number_of_traces_to_generate: int) -> lc_c_messages.BaseMessage:
    """
    Generates an input message that continues a previously started generation chain. Only use when already started
    a conversation with output format instructions (see create_input_message_prompt_template_with_format_instructions).
    :param input_trace: An optional prefix to complete via augmentation.
    :param number_of_traces_to_generate: Number of traces aka size of the output.
    :return: An input message for continuing a previously started generation chain.
    """

    if input_trace:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            '{format_instructions}\nNow generate exactly {amount} traces for the following input:\n{input}',
            input_variables=['format_instructions', 'input', 'amount'],
            partial_variables={
                'format_instructions':
                    parser.get_format_instructions()})
        return input_prompt_template.format(input=input_trace, amount=number_of_traces_to_generate,
                                            format_instructions=parser.get_format_instructions())
    else:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            '{format_instructions}\nNow generate exactly {amount} traces!',
            input_variables=['format_instructions', 'amount'],
            partial_variables={
                'format_instructions':
                    parser.get_format_instructions()})
        return input_prompt_template.format(amount=number_of_traces_to_generate,
                                            format_instructions=parser.get_format_instructions())


def create_continuation_input_message_prompt_template(input_trace: str,
                                                      number_of_traces_to_generate: int) -> lc_c_messages.BaseMessage:
    """
    Generates an input message that continues a previously started generation chain. Only use when already started
    a conversation with output format instructions (see create_input_message_prompt_template_with_format_instructions).
    :param input_trace: An optional prefix to complete via augmentation.
    :param number_of_traces_to_generate: Number of traces aka size of the output.
    :return: An input message for continuing a previously started generation chain.
    """
    if input_trace:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            'Generate {amount} traces for the following input:\n{input}',
            input_variables=['input', 'amount'])
        return input_prompt_template.format(input=input_trace, amount=number_of_traces_to_generate)
    else:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            'Generate {amount} traces!',
            input_variables=['amount'])
        return input_prompt_template.format(amount=number_of_traces_to_generate)

