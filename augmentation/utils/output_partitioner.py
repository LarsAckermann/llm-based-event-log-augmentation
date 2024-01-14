import dataclasses
import math
import typing

import pandas as pd

import tiktoken

from utils import event_log_utils


@dataclasses.dataclass
class OutputPartitioning:
    number_of_iterations: int
    number_of_traces_per_iteration: int
    rest: int


class OutputPartitioner:
    @staticmethod
    def partition_trace_generation(model: str, augmentation_factor: float,
                                   event_data: pd.DataFrame) -> OutputPartitioning:
        """
        Computes partitioning information for generating output recurrently.
        """
        assert augmentation_factor > 1.0, 'augmentation_factor must be higher than 1.0!'
        assert len(event_data) > 0.0, 'Cannot compute output partitioning for an empty event log!'

        number_of_traces_given = len(event_log_utils.get_case_ids(event_log=event_data))
        number_of_output_traces = math.ceil(augmentation_factor * number_of_traces_given) - number_of_traces_given
        # TODO: Calculate this based on the maximum trace length and a heuristic including a safety buffer (find longest trace via method from utils (to be implemented), tokenize it using LLM tokenizer,
        #  estimate maximum number of output trace, define heuristics for safety buffer, apply to split input (take care how task is defined)!
        max_number_of_traces_per_iteration = 3

        if number_of_output_traces <= max_number_of_traces_per_iteration:
            return OutputPartitioning(number_of_iterations=1,
                                      number_of_traces_per_iteration=number_of_output_traces,
                                      rest=0)
        else:
            number_of_iterations = math.ceil(number_of_output_traces / max_number_of_traces_per_iteration)
            number_of_traces_for_last_iteration = number_of_output_traces - number_of_iterations * max_number_of_traces_per_iteration

            traces_per_iteration = [max_number_of_traces_per_iteration] * number_of_iterations
            if number_of_traces_for_last_iteration > 0:
                traces_per_iteration.append(number_of_traces_for_last_iteration)

            return OutputPartitioning(number_of_iterations=number_of_iterations,
                                      number_of_traces_per_iteration=max_number_of_traces_per_iteration,
                                      rest=number_of_traces_for_last_iteration)
