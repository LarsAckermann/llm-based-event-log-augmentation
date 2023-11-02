import random
import string
import typing
import pandas as pd
import pm4py
from tqdm import tqdm


def generate_random_string(length: int, use_letters: bool = True, use_numbers: bool = True,
                           use_special_chars: bool = True) -> str:
    chars = ''
    if use_letters:
        chars += string.ascii_letters
    if use_numbers:
        chars += string.digits
    if use_special_chars:
        chars += string.punctuation

    if not chars:
        raise ValueError('At least one character type should be selected.')

    random_string = ''.join(random.choice(chars) for _ in range(length))
    return random_string


def generate_unique_random_strings(strings: typing.List[str], length: int,
                                   use_letters: bool = True, use_numbers: bool = True,
                                   use_special_chars: bool = True):
    generated_strings = set()
    unique_strings = []

    for _ in strings:
        while True:
            random_string = generate_random_string(length, use_letters, use_numbers, use_special_chars)
            if random_string not in generated_strings:
                generated_strings.add(random_string)
                unique_strings.append(random_string)
                break

    return unique_strings


def get_activities(event_log: pd.DataFrame) -> typing.List[str]:
    return event_log['concept:name'].unique().tolist()


def get_resources(event_log: pd.DataFrame) -> typing.List[str]:
    return event_log['org:resource'].unique().tolist()


def anonymize_event_log(event_log: pd.DataFrame, to_encode: typing.List[str]) -> pd.DataFrame:
    random_strings = generate_unique_random_strings(to_encode, 5)
    translation = {}
    for i, j in zip(to_encode, random_strings):
        translation[i] = j

    anonymized_event_log = event_log.__deepcopy__()
    for i in tqdm(anonymized_event_log.index, colour='green', unit='Events'):
        activity = anonymized_event_log.at[i, 'concept:name']
        anonymized_event_log.at[i, 'concept:name'] = translation[activity]

        resource = anonymized_event_log.at[i, 'org:resource']
        anonymized_event_log.at[i, 'org:resource'] = translation[resource]

    return anonymized_event_log


def anonymize(event_logs: typing.List[pd.DataFrame]) -> typing.List[pd.DataFrame]:
    to_encode = []
    for event_log in tqdm(event_logs, unit='Event Logs'):
        to_encode.extend(get_activities(event_log))
        to_encode.extend(get_resources(event_log))

    to_encode = list(set(to_encode))

    anonymized_event_logs = []
    for event_log in tqdm(event_logs, unit='Event Logs'):
        anonymized_event_logs.append(anonymize_event_log(event_log, to_encode))

    return anonymized_event_logs


event_log_df = pm4py.read_xes('D:/Data/Real_Life_Event_Logs/Helpdesk.xes')
anonymize([event_log_df])
