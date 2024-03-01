import abc
import dataclasses
import math

import pandas as pd
from langchain_community.chat_models import ChatOpenAI

from augmentation.experiment.ll_models import ModelInformation
from augmentation.utils import input_formatter
from utils import event_log_utils

MAX_TOKENS_SAFETY_BUFFER_FACTOR = 1.2
CONTEXT_SIZE_SAFETY_BUFFER_FACTOR = 1.1


@dataclasses.dataclass
class Partitioning:
    # Number of generation steps/API requests
    number_of_iterations: int
    # Number of traces generated with one API request
    number_of_traces_per_iteration: int
    # Remaining number of traces to generate (!=0 if number_of_iterations * number_of_traces_per_iteration < number of
    # traces to generate
    rest: int
    # Number of iterations after which the task needs to be refreshed (cf. context window size of the model used)
    refresh_after_iterations: int


class Partitioner(abc.ABC):
    @staticmethod
    def determine_number_of_tokens(content: str, model: ChatOpenAI) -> int:
        """
        Determines the number of tokens that the given model is going to process when processing event_data
        :param content: A trace, a log or some other content that should be processed by the given model
        :param model: The large language model used
        :return: An estimated number of tokens to be processed by the model (ATTENTION: This computation is not exact!
        Please refer to https://jtokkit.knuddels.de/docs/getting-started/recipes/chatml).
        """
        return model.get_num_tokens(content)


class OutputPartitioner(Partitioner):
    @staticmethod
    def determine_max_number_of_traces_per_iteration(event_log: pd.DataFrame, max_tokens: int,
                                                     model: ChatOpenAI) -> int:
        longest_trace_in_log = event_log_utils.get_longest_trace(event_log)
        encoded_longest_trace_in_log = input_formatter.format_trace(longest_trace_in_log)
        number_of_tokens_of_longest_trace = OutputPartitioner.determine_number_of_tokens(
            content=encoded_longest_trace_in_log, model=model)

        print(f'Longest trace\' number of tokens: {number_of_tokens_of_longest_trace}')
        max_number_of_traces_per_iteration = math.floor(
            max_tokens / (number_of_tokens_of_longest_trace * MAX_TOKENS_SAFETY_BUFFER_FACTOR))

        assert max_number_of_traces_per_iteration > 0, ('Longest input trace is too long (a single trace can exceed '
                                                        'the model\'s maximum number of tokens)!')

        return max_number_of_traces_per_iteration

    @staticmethod
    def partition_trace_generation(model_information: ModelInformation, model: ChatOpenAI, augmentation_factor: float,
                                   event_data: pd.DataFrame) -> Partitioning:
        """
        Computes partitioning information for generating output recurrently.
        """
        assert augmentation_factor > 1.0, 'augmentation_factor must be higher than 1.0!'
        assert len(event_data) > 0.0, 'Cannot compute output partitioning for an empty event log!'

        number_of_traces_given = len(event_log_utils.get_case_ids(event_log=event_data))
        number_of_output_traces = math.ceil(augmentation_factor * number_of_traces_given) - number_of_traces_given
        max_number_of_traces_per_iteration = OutputPartitioner.determine_max_number_of_traces_per_iteration(
            event_log=event_data, max_tokens=model_information.max_tokens, model=model)

        if number_of_output_traces <= max_number_of_traces_per_iteration:
            return Partitioning(number_of_iterations=1,
                                number_of_traces_per_iteration=number_of_output_traces,
                                rest=0,
                                refresh_after_iterations=0)
        else:
            number_of_iterations = math.floor(number_of_output_traces / max_number_of_traces_per_iteration)
            number_of_traces_for_last_iteration = number_of_output_traces - number_of_iterations * max_number_of_traces_per_iteration

            traces_per_iteration = [max_number_of_traces_per_iteration] * number_of_iterations
            if number_of_traces_for_last_iteration > 0:
                traces_per_iteration.append(number_of_traces_for_last_iteration)

            # Assuming the maximum number of output tokens per iteration leads to a conservative estimation of the
            # number of iterations after which the task should be refreshed.
            refreshing_necessary_after_iterations = math.floor(
                model_information.max_context_size / model_information.max_tokens)
            # Adding a safety buffer (refresh sooner than the very last opportunity)
            refreshing_necessary_after_iterations = max(1, math.ceil(refreshing_necessary_after_iterations / 2))

            return Partitioning(number_of_iterations=number_of_iterations,
                                number_of_traces_per_iteration=max_number_of_traces_per_iteration,
                                refresh_after_iterations=refreshing_necessary_after_iterations,
                                rest=number_of_traces_for_last_iteration)


class InputPartitioner(Partitioner):

    @staticmethod
    def partition_log_reading(model_information: ModelInformation, model: ChatOpenAI, event_data: pd.DataFrame):
        """
        Partitions a given log into a set of messages depending on the maximum number of tokens per message. Takes into
        account a safety buffer of 5%, since models often add additional tokens to each message
        (see https://jtokkit.knuddels.de/docs/getting-started/recipes/chatml).
        :param model_information: The maximum number of tokens the used model accepts
        :param model: The large language model used
        :param event_data: The event log to partition
        :return: The event log encoded as a string and partitioned into multiple messages.
        """

        log_as_traces = event_log_utils.get_traces(event_log=event_data)
        overall_tokens = 0
        current_tokens = 0
        current_message_content = []
        messages = []
        for case_id, trace in log_as_traces:
            formatted_trace = input_formatter.format_trace(trace=trace, masking_probability=.0)
            expected_number_of_tokens = InputPartitioner.determine_number_of_tokens(content=formatted_trace,
                                                                                    model=model)

            if (
                    current_tokens + expected_number_of_tokens) * MAX_TOKENS_SAFETY_BUFFER_FACTOR > model_information.max_tokens:
                messages.append(input_formatter.join_formatted_traces(current_message_content))
                overall_tokens += current_tokens
                current_tokens = 0
                current_message_content.clear()
            else:
                current_message_content.append(formatted_trace)
                current_tokens += expected_number_of_tokens

        print(
            f'Number of event log tokens: {overall_tokens} ')

        # If there is something
        if len(current_message_content) > 0:
            messages.append(input_formatter.join_formatted_traces(current_message_content))

        assert overall_tokens * CONTEXT_SIZE_SAFETY_BUFFER_FACTOR < model_information.max_context_size, \
            f"""Event log exceeds maximum context window 
        size of model {model_information.model_name} (context window: {model_information.max_context_size}, 
        number of log tokens: {overall_tokens})"""

        return messages
