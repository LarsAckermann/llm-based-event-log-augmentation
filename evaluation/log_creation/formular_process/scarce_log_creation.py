import random
import datetime
import typing
import pandas as pd
from evaluation.log_creation.formular_process import process_facts as pf
from evaluation.log_creation.log_creation_utils import random_iso_timestamp, create_event, get_next_timestamp


def search_information(case_id: str, max_iterations: int, previous_timestamp: datetime, previous_activity: str, durations: typing.Dict) -> typing.List:
    sequence = []

    iterations = random.randint(1, max_iterations)

    next_timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)
    for i in range(iterations):
        first_event = create_event(case_id, pf.SEARCH_REQUIRED_INFORMATION_FOR_FORM, next_timestamp)
        sequence.append(first_event)
        if i < iterations - 1:
            next_timestamp = sequence[-1]['time:timestamp'] + datetime.timedelta(seconds=3600)
        else:
            next_timestamp = get_next_timestamp(sequence[-1]['time:timestamp'], pf.SEARCH_REQUIRED_INFORMATION_FOR_FORM,
                                                durations)
        second_event = create_event(case_id, pf.CHECK_THE_INFORMATION_FOUND_FOR_COMPLETENESS, next_timestamp)
        next_timestamp = get_next_timestamp(next_timestamp, pf.CHECK_THE_INFORMATION_FOUND_FOR_COMPLETENESS, durations)
        sequence.append(second_event)

    return sequence


def generate_scarce_event_log(number_of_traces: int, max_iterations_loop: int,
                              start_date: str, end_date: str, durations: typing.Dict) -> pd.DataFrame:
    assert max_iterations_loop >= 1, f'max_iterations_loop must be at least 1 but was {max_iterations_loop}'

    to_create = number_of_traces
    scarce_event_log = []

    while to_create > 0:
        case_id = f'scarce_{to_create}'
        trace = []
        start_timestamp = random_iso_timestamp(start_date, end_date)

        trace.append(create_event(case_id, pf.SELECT_A_FORM, start_timestamp))
        next_timestamp = get_next_timestamp(start_timestamp, pf.SELECT_A_FORM, durations)
        trace.append(create_event(case_id, pf.DOWNLOAD_THE_FORM, next_timestamp))

        loop = search_information(case_id, max_iterations_loop, trace[-1]['time:timestamp'], pf.DOWNLOAD_THE_FORM, durations)
        trace.extend(loop)

        next_timestamp = get_next_timestamp(loop[-1]['time:timestamp'], pf.CHECK_THE_INFORMATION_FOUND_FOR_COMPLETENESS, durations)
        trace.append(create_event(case_id, pf.ENTER_MASTER_DATA_IN_THE_FORM, next_timestamp))

        next_timestamp = get_next_timestamp(next_timestamp, pf.ENTER_MASTER_DATA_IN_THE_FORM, durations)
        trace.append(create_event(case_id, pf.ENTER_MEASURES_IN_THE_FORM, next_timestamp))

        next_timestamp = get_next_timestamp(next_timestamp, pf.ENTER_MEASURES_IN_THE_FORM, durations)
        trace.append(create_event(case_id, pf.CHECK_COMPLETENESS_OF_FORM, next_timestamp))

        next_timestamp = get_next_timestamp(next_timestamp, pf.CHECK_COMPLETENESS_OF_FORM, durations)
        trace.append(create_event(case_id, pf.SEND_FORM_DIGITALLY, next_timestamp))

        scarce_event_log.extend(trace)
        to_create = to_create - 1

    return pd.DataFrame(scarce_event_log)
