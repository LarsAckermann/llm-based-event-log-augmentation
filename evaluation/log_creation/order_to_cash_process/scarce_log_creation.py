import typing
import pandas as pd
from evaluation.log_creation.order_to_cash_process import process_facts as pf
from evaluation.log_creation.log_creation_utils import random_iso_timestamp, create_event, get_next_timestamp


def generate_scarce_event_log(number_of_traces: int, start_date: str, end_date: str,
                              durations: typing.Dict[str, int]) -> pd.DataFrame:
    """
    Generates a DataFrame representing an event log with a sequence of events
    for a number of traces within specified start and end dates.

    Parameters:
    - number_of_traces (int): The number of traces to generate.
    - start_date (str): The earliest possible start date for the initial event in each trace.
    - end_date (str): The latest possible end date for the initial event in each trace.
    - durations (Dict[str, int]): Dictionary mapping activity names to durations.

    Returns:
    - pd.DataFrame: A DataFrame containing the event logs.
    """

    # IMPORTANT: Since the model is a strict sequential one, the following list defines the order
    activity_names = [pf.CHECK_ORDER, pf.CONFIRM_ORDER, pf.PERFORM_SERVICE, pf.SEND_INVOICE, pf.CHECK_PAYMENT]
    scarce_event_log = []

    for i in range(number_of_traces, 0, -1):
        case_id = f'scarce_{i}'
        trace = []
        next_timestamp = random_iso_timestamp(start_date, end_date)

        for activity in activity_names:
            trace.append(create_event(case_id, activity, next_timestamp))
            next_timestamp = get_next_timestamp(next_timestamp, activity, durations)

        scarce_event_log.extend(trace)

    return pd.DataFrame(scarce_event_log)
