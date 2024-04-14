import typing
import datetime
import random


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