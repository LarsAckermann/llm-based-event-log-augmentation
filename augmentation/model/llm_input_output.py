import dataclasses
import typing

import langchain.prompts as lc_prompts
import langchain_core.messages as lc_c_messages
import pandas as pd
from langchain_core.language_models import BaseChatModel

from augmentation.experiment.ll_models import ModelInformation
from augmentation.experiment.prompts import TaskInitAndRefreshPrompt
from augmentation.utils import input_formatter
from augmentation.utils.log_partitioner import InputPartitioner, CONTEXT_SIZE_SAFETY_BUFFER_FACTOR
from utils import event_log_utils


@dataclasses.dataclass
class TaskDescription:
    prompt_name: str
    task_instructions: TaskInitAndRefreshPrompt
    validate_prompt: bool

    def __post_init__(self):
        if self.validate_prompt:
            TaskDescription.validate_system_prompt(self.task_instructions.task_prompt)
            TaskDescription.validate_system_prompt(self.task_instructions.refresh_prompt)

    @staticmethod
    def validate_system_prompt(sys_prompt: str):
        d: lc_c_messages.BaseMessage
        assert sys_prompt, '"task_description" must not be empty or null"'
        assert '{activities}' in sys_prompt, 'Placeholder "activities" missing!'
        assert '{traces}' in sys_prompt, 'Placeholder "traces" missing!'
        assert '{amount}' in sys_prompt, 'Placeholder "amount" missing!'
        # assert '{resources}' in sys_prompt, 'Placeholder "resources" missing!'


def encode_event_log(event_log: pd.DataFrame, model: BaseChatModel, model_information: ModelInformation) -> str:
    if event_log.empty:
        return ''

    log_as_traces = event_log_utils.get_traces(event_log=event_log)
    overall_tokens = 0
    current_message_content = []
    for index, (case_id, trace) in enumerate(log_as_traces):
        formatted_trace = input_formatter.format_trace(index=index, trace=trace, masking_probability=.0)
        expected_number_of_tokens = InputPartitioner.determine_number_of_tokens(content=formatted_trace,
                                                                                model=model)
        overall_tokens += expected_number_of_tokens
        current_message_content.append(formatted_trace)

    print(
        f'Number of event log tokens: {overall_tokens} ')

    assert overall_tokens * CONTEXT_SIZE_SAFETY_BUFFER_FACTOR < model_information.max_context_size, \
        f"""Event log exceeds maximum context window 
            size of model {model_information.model_name} (context window: {model_information.max_context_size}, 
            number of log tokens: {overall_tokens})"""

    return input_formatter.join_formatted_traces(current_message_content)


def create_system_message(task_description: TaskDescription, format_instructions: str, activities: typing.Set[str],
                          event_log, model: BaseChatModel, number_of_traces_to_generate_in_first_iteration: int,
                          model_information: ModelInformation) -> lc_c_messages.BaseMessage:
    system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate.from_template(
        template=task_description.task_instructions.task_prompt,
        input_variables=['activities', 'format', 'traces', 'amount'])

    system_message = system_message_prompt_template.format(
        activities=activities,
        traces=encode_event_log(event_log=event_log, model=model, model_information=model_information),
        format=format_instructions,
        amount=number_of_traces_to_generate_in_first_iteration
        # TODO: This should be refactored. It should be possible to select event payload fields in augmentation config.
        # resources=resources
    )

    print(f'System message: {system_message}')
    return system_message


def create_event_log_message_content(event_log: pd.DataFrame, model: BaseChatModel,
                                     model_information: ModelInformation) -> str:
    return InputPartitioner.early_failing_log_reading(model_information=model_information, event_data=event_log,
                                                      model=model)


def create_input_placeholder_message() -> typing.Tuple[str, str]:
    return 'human', '{command}'


def create_intial_input_message_prompt(number_of_traces_to_generate: int,
                                       event_log_as_string: str = None,
                                       input_trace: str | None = None) \
        -> lc_c_messages.BaseMessage:
    """
    Generates an input message starts a generation chain.
    :param event_log_as_string: The traces that are going to be augmented.
    :param input_trace: An optional prefix to complete via augmentation.
    :param number_of_traces_to_generate: Number of traces aka size of the output.
    :return: An input message for starting a generation chain.
    """

    if input_trace:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            template='Given event log:\n{traces}\nNow generate exactly {amount} traces for the following input:\n{input}',
            input_variables=['traces', 'input', 'amount'])
        return input_prompt_template.format(input=input_trace, amount=number_of_traces_to_generate,
                                            traces=event_log_as_string)
    else:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            template='Given event log:\n{traces}\nNow generate exactly {amount} traces not yet seen in the log!',
            input_variables=['traces', 'amount'])

        return input_prompt_template.format(amount=number_of_traces_to_generate,
                                            traces=event_log_as_string)


def create_continuation_input_message_prompt(number_of_traces_to_generate: int,
                                             input_trace: str | None = None) \
        -> lc_c_messages.BaseMessage:
    """
    Generates an input message continues a previously started generation chain. Only use when already started
    a conversation with output format instructions (see create_input_message_prompt_template_with_format_instructions).
    :param input_trace: An optional prefix to complete via augmentation.
    :param number_of_traces_to_generate: Number of traces aka size of the output.
    :return: An input message for continuing a previously started generation chain.
    """

    if input_trace:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            template='Now generate exactly {amount} traces for the following input:\n{input}',
            input_variables=['input', 'amount'])
        return input_prompt_template.format(input=input_trace, amount=number_of_traces_to_generate)
    else:
        input_prompt_template = lc_prompts.HumanMessagePromptTemplate.from_template(
            template='Now generate exactly {amount} traces not yet seen in the log!', input_variables=['amount'])

        return input_prompt_template.format(amount=number_of_traces_to_generate)
