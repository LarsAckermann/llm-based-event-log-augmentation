import math
import typing
import pandas as pd
from evaluation.log_creation.formular_process import process_facts as pf
from evaluation.log_creation.formular_process.long_term_log_creation import generate_long_term_event_log
from evaluation.log_creation.formular_process.scarce_log_creation import generate_scarce_event_log
from evaluation.log_creation import log_creation_utils


def create_log(number_of_traces: int, number_to_create: int, percentage_scarce: float, start_date: str,
               end_date_scarcity: str, end_date: str, max_loop_iterations_scarcity: int = 2,
               max_loop_iterations_long_term: int = 4) -> typing.Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert number_of_traces > 0, f'Number of traces to be generated must be > 0, but was {number_of_traces}'
    assert 0 <= percentage_scarce <= 1, f'percentage_scare must be >= 0 and <=1, but was {percentage_scarce}'
    assert number_to_create >= number_of_traces, f'number_to_create must be greater or equals to number_of_traces, ' \
                                                 f'but was {number_to_create} >= {number_of_traces}'

    number_of_scarce_traces = math.floor(number_of_traces * percentage_scarce)
    number_of_long_term_traces = number_of_traces - number_of_scarce_traces

    assert number_of_long_term_traces + number_of_scarce_traces == number_of_traces

    scarce_log = generate_scarce_event_log(number_of_traces=number_to_create,
                                           max_iterations_loop=max_loop_iterations_scarcity,
                                           start_date=start_date,
                                           end_date=end_date_scarcity,
                                           durations=pf.DURATIONS)

    if number_to_create > number_of_scarce_traces:
        scarce_log = log_creation_utils.subsample_event_log(scarce_log, target_size=number_of_scarce_traces)

    long_time_event_log = generate_long_term_event_log(number_of_traces=number_to_create,
                                                       start_date=end_date_scarcity,
                                                       end_date=end_date,
                                                       durations=pf.DURATIONS,
                                                       max_iterations_loop=max_loop_iterations_long_term)

    if number_to_create > number_of_long_term_traces:
        long_time_event_log = log_creation_utils.subsample_event_log(long_time_event_log,
                                                                     target_size=number_of_long_term_traces)

    return pd.concat([scarce_log, long_time_event_log]), scarce_log, long_time_event_log

