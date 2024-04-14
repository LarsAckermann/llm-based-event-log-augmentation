import typing
import pandas as pd
import datetime
import random
from evaluation.log_creation.order_to_cash_process import process_facts as pf
from evaluation.log_creation.log_creation_utils import random_iso_timestamp, create_event, get_next_timestamp


def case_incorrect_order(case_id: str, previous_timestamp: datetime, previous_activity: str, durations: typing.Dict):
    timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)
    return create_event(case_id, pf.ARCHIVE_ORDER, timestamp)


def payment_loop(case_id: str, max_iterations: int, previous_timestamp: datetime, previous_activity: str, durations: typing.Dict) -> typing.List:
    sequence = []

    iterations = random.randint(0, max_iterations)
    next_timestamp = get_next_timestamp(previous_timestamp, previous_activity, durations)

    if iterations == 0:
        sequence.append(create_event(case_id, pf.CHECK_PAYMENT, next_timestamp))
    else:
        for i in range(iterations):
            check_payment_event = create_event(case_id, pf.CHECK_PAYMENT, next_timestamp)
            sequence.append(check_payment_event)

            next_timestamp = get_next_timestamp(next_timestamp, pf.CHECK_PAYMENT, durations)
            send_reminder_event = create_event(case_id, pf.SEND_REMINDER, next_timestamp)
            sequence.append(send_reminder_event)

            next_timestamp = get_next_timestamp(next_timestamp, pf.SEND_REMINDER, durations)

        check_payment_event = create_event(case_id, pf.CHECK_PAYMENT, next_timestamp)
        sequence.append(check_payment_event)

    return sequence


def generate_long_term_event_log(number_of_traces: int, start_date: str, end_date: str,
                                 durations: typing.Dict, max_iterations_loop: int = 3) -> pd.DataFrame:
    assert max_iterations_loop >= 1, f'max_iterations_loop must be at least 1 but was {max_iterations_loop}'

    long_term_event_log = []

    for i in range(number_of_traces, 0, -1):
        case_id = f'long_{i}'
        trace = []
        next_timestamp = random_iso_timestamp(start_date, end_date)

        trace.append(create_event(case_id, pf.CHECK_ORDER, next_timestamp))

        # Check correctness of order
        order_correct = random.randint(0, 1)
        if order_correct == 1:
            activity_names = [pf.CONFIRM_ORDER, pf.PERFORM_SERVICE, pf.SEND_INVOICE]
            next_timestamp = get_next_timestamp(trace[-1]['time:timestamp'], trace[-1]['concept:name'], durations)

            for activity in activity_names:
                trace.append(create_event(case_id, activity, next_timestamp))
                next_timestamp = get_next_timestamp(trace[-1]['time:timestamp'], trace[-1]['concept:name'], durations)

            # Payment loop
            loop = payment_loop(case_id, max_iterations_loop, trace[-1]['time:timestamp'], trace[-1]['concept:name'], durations)
            trace.extend(loop)
        else:
            trace.append(case_incorrect_order(case_id, trace[-1]['time:timestamp'], trace[-1]['concept:name'], durations))

        long_term_event_log.extend(trace)

    return pd.DataFrame(long_term_event_log)

