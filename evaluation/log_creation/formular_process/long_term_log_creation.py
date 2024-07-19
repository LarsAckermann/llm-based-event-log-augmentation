import math
import typing
import pandas as pd
import datetime
import random
from evaluation.log_creation.formular_process import process_facts as pf
from evaluation.log_creation.log_creation_utils import random_iso_timestamp, create_event, get_next_timestamp


def get_activities_of_trace(trace: typing.List) -> typing.Set[str]:
    return set([x['concept:name'] for x in trace])


def send_form(previous_timestamp: datetime, previous_activity: str, previous_trace: typing.List, case_id: str, durations: typing.Dict) -> typing.List:
    send_digitally = random.randint(0, 1)

    sequence = []
    # Send form digitally
    if send_digitally == 1:
        if pf.PRINT_THE_FORM in get_activities_of_trace(previous_trace):
            timestamp_scan = get_next_timestamp(previous_timestamp, previous_activity, durations)
            sequence.append(create_event(case_id, pf.SCAN_PRINTED_FORM, timestamp_scan))
            next_timestamp = get_next_timestamp(timestamp_scan, pf.SCAN_PRINTED_FORM, durations)
        else:
            next_timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)

        sequence.append(create_event(case_id, pf.SEND_FORM_DIGITALLY, next_timestamp))

    # Send form analogously
    if send_digitally == 0:
        if pf.PRINT_THE_FORM not in get_activities_of_trace(previous_trace):
            timestamp_print = get_next_timestamp(previous_timestamp, previous_activity, durations)
            sequence.append(create_event(case_id, pf.PRINT_THE_FORM, timestamp_print))
            next_timestamp = get_next_timestamp(timestamp_print, pf.PRINT_THE_FORM, durations)
        else:
            next_timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)

        sequence.append(create_event(case_id, pf.SEND_FORM_ANALOGOUSLY, next_timestamp))

    return sequence


def optional_completeness_check(previous_timestamp: datetime, previous_activity: str, case_id: str, durations: typing.Dict):
    skip = random.randint(0, 1)

    if skip == 1:
        return None

    timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)
    return create_event(case_id, pf.CHECK_COMPLETENESS_OF_FORM, timestamp)


def fill_form_part(previous_timestamp: datetime, previous_activity: str, case_id: str, durations: typing.Dict) -> typing.List:
    order = random.randint(0, 1)

    sequence = []

    next_timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)

    if order == 1:
        sequence.append(create_event(case_id, pf.ENTER_MASTER_DATA_IN_THE_FORM, next_timestamp))

        next_timestamp = get_next_timestamp(next_timestamp, pf.ENTER_MASTER_DATA_IN_THE_FORM, durations)
        sequence.append(create_event(case_id, pf.ENTER_MEASURES_IN_THE_FORM, next_timestamp))

    if order == 0:
        sequence.append(create_event(case_id, pf.ENTER_MEASURES_IN_THE_FORM, next_timestamp))

        next_timestamp = get_next_timestamp(next_timestamp, pf.ENTER_MEASURES_IN_THE_FORM, durations)
        sequence.append(create_event(case_id, pf.ENTER_MASTER_DATA_IN_THE_FORM, next_timestamp))

    return sequence


def optional_print_part(case_id, previous_trace: typing.List) -> typing.Dict | None:
    optional_print = random.randint(0, 1)

    if optional_print == 1:
        time_span = (previous_trace[-1]['time:timestamp'] - previous_trace[1]['time:timestamp']).total_seconds() * 1.05
        time_span = math.ceil(time_span)
        execution_timestamp = previous_trace[1]['time:timestamp'] + datetime.timedelta(
            seconds=random.randint(1, time_span))

        return create_event(case_id, pf.PRINT_THE_FORM, execution_timestamp)

    return None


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


def generate_long_term_event_log(number_of_traces: int, start_date: str, end_date: str,
                                 durations: typing.Dict, max_iterations_loop: int = 3) -> pd.DataFrame:
    assert max_iterations_loop >= 1, f'max_iterations_loop must be at least 1 but was {max_iterations_loop}'

    to_create = number_of_traces
    long_term_event_log = []

    while to_create > 0:
        case_id = f'long_{to_create}'
        trace = []
        start_timestamp = random_iso_timestamp(start_date, end_date)

        trace.append(create_event(case_id, pf.SELECT_A_FORM, start_timestamp))

        next_timestamp = get_next_timestamp(start_timestamp, pf.SELECT_A_FORM, durations)
        trace.append(create_event(case_id, pf.DOWNLOAD_THE_FORM, next_timestamp))

        loop = search_information(case_id, max_iterations_loop, trace[-1]['time:timestamp'], pf.DOWNLOAD_THE_FORM,
                                  durations)
        trace.extend(loop)

        fill_part = fill_form_part(trace[-1]['time:timestamp'], trace[-1]['concept:name'], case_id, durations)
        trace.extend(fill_part)

        check_event = optional_completeness_check(trace[-1]['time:timestamp'], trace[-1]['concept:name'], case_id,
                                                  durations)
        if check_event is not None:
            trace.append(check_event)

        print_event = optional_print_part(case_id, trace)
        if print_event is not None:
            trace.append(print_event)
        trace.sort(key=lambda x: x['time:timestamp'], reverse=False)

        send_part = send_form(trace[-1]['time:timestamp'], trace[-1]['concept:name'], trace, case_id, durations)
        trace.extend(send_part)

        long_term_event_log.extend(trace)

        to_create = to_create - 1

    return pd.DataFrame(long_term_event_log)

