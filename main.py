import typing

import anonymize
import pandas as pd


class EventLogDFBuilder:
    def __init__(self, case_ids: typing.List[str], activities: typing.List[str], time_stamps: typing.List[str],
                 resources: typing.List[str]):
        self._resources = resources
        self._time_stamps = time_stamps
        self._case_ids = case_ids
        self._activities = activities

    def build(self) -> pd.DataFrame:
        it = iter([self._activities, self._time_stamps, self._resources])
        the_len = len(self._case_ids)
        if not all(len(l) == the_len for l in it):
            raise ValueError('not all lists have same length!')

        return pd.DataFrame.from_dict(
            data={
                'case:concept:name': self._case_ids,
                'concept:name': self._case_ids,
                'time:timestamp': self._case_ids,
                'org:resource': self._case_ids
            }
        )


if __name__ == '__main__':
    event_log = pd.DataFrame.from_dict()

    event_log_builder = EventLogDFBuilder(
        case_ids=['1', '2', '3'],
        activities=['Print form', 'Enter core data', 'Fill in data processor information', 'Check completed form',
                    'Send form'],
        time_stamps=['12:02', '12:08', '14:09']
    )
    activities_encoded = anonymize.generate_unique_random_strings(all_activities, 2)
    print(activities_encoded)
