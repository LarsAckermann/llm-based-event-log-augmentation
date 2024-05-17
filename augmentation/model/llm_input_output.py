import dataclasses
import typing

import langchain.prompts as lc_prompts
import langchain_core.messages as lc_c_messages
import pandas as pd
from langchain import schema as lc_schema
from langchain_community.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

from augmentation.experiment.ll_models import ModelInformation
from augmentation.experiment.prompts import ProvideInputPrompts, TaskInitAndRefreshPrompt
from augmentation.utils.log_partitioner import InputPartitioner


@dataclasses.dataclass
class TaskDescription:
    prompt_name: str
    task_instructions: TaskInitAndRefreshPrompt

    def __post_init__(self):
        TaskDescription.validate_system_prompt(self.task_instructions.task_prompt)
        TaskDescription.validate_system_prompt(self.task_instructions.refresh_prompt)

    @staticmethod
    def validate_system_prompt(sys_prompt: str):
        d: lc_c_messages.BaseMessage
        assert sys_prompt, '"task_description" must not be empty or null"'
        assert '{activities}' in sys_prompt, 'Placeholder "activities" missing!'
        # assert '{resources}' in sys_prompt, 'Placeholder "resources" missing!'


def create_system_message(task_description: TaskDescription, activities: typing.Set[str], event_log) -> lc_c_messages.BaseMessage:
    system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate.from_template(
        template=task_description.task_instructions.task_prompt,
        input_variables=['activities'])

    system_message = system_message_prompt_template.format(
        activities=activities,
        # TODO: This should be refactored. It should be possible to select event payload fields in augmentation config.
        # resources=resources
    )

    print(f'System message: {system_message}')
    return system_message


def create_event_log_messages(event_log: pd.DataFrame, model: ChatOpenAI, model_information: ModelInformation) \
        -> list[tuple[HumanMessage, AIMessage]]:
    partitioned_log = InputPartitioner.partition_log_reading(model_information=model_information, event_data=event_log,
                                                             model=model)
    return generate_log_input_message_pairs(partitioned_log=partitioned_log)


def create_input_placeholder_message() -> typing.Tuple[str, str]:
    return 'human', '{command}'


def create_input_message_prompt_with_format_instructions(parser: lc_schema.BaseOutputParser,
                                                         number_of_traces_to_generate: int,
                                                         input_trace: str | None = None) \
        -> lc_c_messages.BaseMessage:
    """
    Generates an input message that continues a previously started generation chain. Only use when already started
    a conversation with output format instructions (see create_input_message_prompt_template_with_format_instructions).
    :param parser: Parser for transforming model output to defined data structure.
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
            '{format_instructions}\nNow generate exactly {amount} traces not yet seen in the log!',
            input_variables=['format_instructions', 'amount'],
            partial_variables={
                'format_instructions':
                    parser.get_format_instructions()})
        return input_prompt_template.format(amount=number_of_traces_to_generate,
                                            format_instructions=parser.get_format_instructions())


def create_refreshing_input_message_prompt_with_format_instructions(refreshing_instructions: str,
                                                                    number_of_traces_to_generate: int,
                                                                    parser: lc_schema.BaseOutputParser,
                                                                    input_trace: str | None = None):
    refreshing_message = create_input_message_prompt_with_format_instructions(parser=parser, input_trace=input_trace,
                                                                              number_of_traces_to_generate=number_of_traces_to_generate)
    refreshing_message.content = f'{refreshing_instructions}\n{refreshing_message.content}'
    return refreshing_message


def create_continuation_input_message_prompt(input_trace: str,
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
            'Generate {amount} more traces not yet in the log!',
            input_variables=['amount'])
        return input_prompt_template.format(amount=number_of_traces_to_generate)


def generate_log_input_message_pairs(partitioned_log: typing.List[str]) -> typing.List[
    typing.Tuple[lc_c_messages.HumanMessage, lc_c_messages.AIMessage]]:
    assert len(partitioned_log) > 0, 'Cannot process an empty log!'

    message_pairs = [

    ]
    for idx, log_partition in enumerate(partitioned_log):
        if idx == 0:
            message_pairs.append(
                (lc_c_messages.HumanMessage(content=ProvideInputPrompts.START_LOADING_EVENT_LOG.value),
                 lc_c_messages.AIMessage(content=log_partition)
                 ))
        else:
            message_pairs.append((
                lc_c_messages.HumanMessage(content=ProvideInputPrompts.CONTINUE_LOADING_EVENT_LOG.value),
                lc_c_messages.AIMessage(content=log_partition)
            ))
    lc_c_messages.HumanMessage(content=ProvideInputPrompts.CONTINUE_LOADING_EVENT_LOG.value),
    lc_c_messages.AIMessage(content=ProvideInputPrompts.DONE_LOADING_EVENT_LOG.value)
    return message_pairs
