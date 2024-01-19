import dataclasses
import math

import pandas as pd
from langchain_community.chat_models import ChatOpenAI

from augmentation.experiment.ll_models import ModelInformation
from augmentation.utils import input_formatter
from utils import event_log_utils


@dataclasses.dataclass
class Partitioning:
    number_of_iterations: int
    number_of_traces_per_iteration: int
    rest: int


class OutputPartitioner:
    @staticmethod
    def partition_trace_generation(model: str, augmentation_factor: float,
                                   event_data: pd.DataFrame) -> Partitioning:
        """
        Computes partitioning information for generating output recurrently.
        """
        assert augmentation_factor > 1.0, 'augmentation_factor must be higher than 1.0!'
        assert len(event_data) > 0.0, 'Cannot compute output partitioning for an empty event log!'

        number_of_traces_given = len(event_log_utils.get_case_ids(event_log=event_data))
        number_of_output_traces = math.ceil(augmentation_factor * number_of_traces_given) - number_of_traces_given
        # TODO: Calculate this based on the maximum trace length and a heuristic including a safety buffer (find longest trace via method from utils (to be implemented), tokenize it using LLM tokenizer,
        #  estimate maximum number of output trace, define heuristics for safety buffer, apply to split input (take care how task is defined)!
        max_number_of_traces_per_iteration = 2

        if number_of_output_traces <= max_number_of_traces_per_iteration:
            return Partitioning(number_of_iterations=1,
                                number_of_traces_per_iteration=number_of_output_traces,
                                rest=0)
        else:
            number_of_iterations = math.ceil(number_of_output_traces / max_number_of_traces_per_iteration)
            number_of_traces_for_last_iteration = number_of_output_traces - number_of_iterations * max_number_of_traces_per_iteration

            traces_per_iteration = [max_number_of_traces_per_iteration] * number_of_iterations
            if number_of_traces_for_last_iteration > 0:
                traces_per_iteration.append(number_of_traces_for_last_iteration)

            return Partitioning(number_of_iterations=number_of_iterations,
                                number_of_traces_per_iteration=max_number_of_traces_per_iteration,
                                rest=number_of_traces_for_last_iteration)


class InputPartitioner:
    @staticmethod
    def determine_number_of_input_tokens(trace: str, model: ChatOpenAI) -> int:
        """
        Determines the number of tokens that the given model is going to process when processing event_data
        :param trace: A trace encoded as string
        :param model: The large language model used
        :return: An estimated number of tokens to be processed by the model (ATTENTION: This computation is not exact!
        Please refer to https://jtokkit.knuddels.de/docs/getting-started/recipes/chatml).
        """
        return model.get_num_tokens(trace)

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
            expected_number_of_tokens = InputPartitioner.determine_number_of_input_tokens(trace=formatted_trace,
                                                                                          model=model)

            if (current_tokens + expected_number_of_tokens) * 1.05 > model_information.max_tokens:
                messages.append(input_formatter.join_formatted_traces(current_message_content))
                overall_tokens += current_tokens
                current_tokens = 0
                current_message_content.clear()
            else:
                current_message_content.append(formatted_trace)
                current_tokens += expected_number_of_tokens

        # If there is something
        if len(current_message_content) > 0:
            messages.append(input_formatter.join_formatted_traces(current_message_content))

        assert overall_tokens * 1.1 < model_information.max_context_size, f"""Event log exceeds maximum context window 
        size of model {model_information.model_name} (context window: {model_information.max_context_size}, 
        number of log tokens: {overall_tokens})"""

        return messages
