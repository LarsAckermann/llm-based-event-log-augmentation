import typing
import datetime
import random
import pandas as pd
from utils import event_log_utils


def create_event(case_id: str, activity: str, timestamp: datetime = None) -> typing.Dict:
    return {
        'case:concept:name': case_id,
        'concept:name': activity,
        'time:timestamp': timestamp
    }


def random_iso_timestamp(start_date: str, end_date: str) -> datetime:
    """
    Generates a random ISO timestamp between start_date and end_date.

    Parameters:
    - start_date (str): The start date in 'YYYY-MM-DD' format.
    - end_date (str): The end date in 'YYYY-MM-DD' format.

    Returns:
    - str: A random ISO timestamp in 'YYYY-MM-DDTHH:MM:SS' format between the start and end dates.
    """
    start = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.datetime.strptime(end_date, "%Y-%m-%d")

    # Swap dates if start_date is after end_date
    if start > end:
        start, end = end, start

    # Generate a random timestamp between start and end
    random_timestamp = random.randint(int(start.timestamp()), int(end.timestamp()))
    random_date = datetime.datetime.fromtimestamp(random_timestamp)

    # Convert to ISO format
    return random_date


def get_next_timestamp(previous_timestamp: datetime, previous_activity: str, durations: typing.Dict) -> datetime:
    min_duration, max_duration = durations[previous_activity]
    duration = random.randint(min_duration, max_duration)
    return previous_timestamp + datetime.timedelta(seconds=duration)


def subsample_event_log(event_log: pd.DataFrame, target_size: int) -> pd.DataFrame:
    num_of_traces = event_log_utils.get_num_traces(event_log)

    if num_of_traces > target_size:
        all_case_ids = [c for c in set(event_log['case:concept:name'].unique())]
        all_case_ids.sort()

        variants = [v for v in event_log_utils.get_variants(event_log)]
        variants.sort()

        event_log['trace_variant'] = event_log.groupby('case:concept:name')['concept:name'].transform(
            lambda x: only_control_flow(x))

        unique_variants = event_log['trace_variant'].unique()

        variant_to_case_id = {}
        for variant in unique_variants:
            case_id = event_log[event_log['trace_variant'] == variant]['case:concept:name'].iloc[0]
            variant_to_case_id[variant] = case_id

        ready = False
        if len(variants) >= target_size:
            print("WARNING: More variants than target size. Your event log may be incomplete")
            ready = True
        selected_case_ids = list(variant_to_case_id.values())[:target_size]

        remaining_case_ids = [x for x in all_case_ids if x not in selected_case_ids]
        remaining_case_ids = [c for c in remaining_case_ids]
        if not ready:
            to_create = target_size - len(selected_case_ids)
            for i in range(to_create):
                random.shuffle(remaining_case_ids)
                selected_case_ids.append(remaining_case_ids.pop(0))

        assert len(selected_case_ids) == target_size, f'Error during subsampling, ' \
                                                      f'{len(selected_case_ids)} != {target_size}'

        sampled_log = event_log[event_log['case:concept:name'].isin(selected_case_ids)]
        sampled_log = sampled_log.drop('trace_variant', axis=1)

        return sampled_log

    else:
        print('WARNING: Event Log contains equals or less traces than target size, why no subsampling was performed')
        return event_log


def only_control_flow(trace) -> str:
    return ' '.join([event + "|" for event in trace])
