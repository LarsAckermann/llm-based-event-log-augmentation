import typing
import pandas as pd


class DummyEvent:
    def __init__(self, case_id: str, activity: str, time_stamp: str, resource: str):
        self.resource = resource
        self.time_stamp = time_stamp
        self.activity = activity
        self.case_id = case_id

    def as_array(self) -> typing.List[str]:
        return [self.case_id, self.activity, self.time_stamp, self.resource]


class DummyEventLogDFBuilder:
    def __init__(self, events: typing.List[DummyEvent]):
        self._events = events

    def build(self) -> pd.DataFrame:
        return pd.DataFrame.from_dict(
            columns=['case:concept:name',
                     'concept:name',
                     'time:timestamp',
                     'org:resource'],
            orient='index',
            data={f'row_{idx}': event.as_array() for (idx, event) in enumerate(self._events)}
        )


def toy_example_abstract_ab_and_c_xor_d() -> pd.DataFrame:
    return DummyEventLogDFBuilder([
        DummyEvent(case_id='1', activity='A', time_stamp='2023-11-02 10:30', resource='Max'),
        DummyEvent(case_id='1', activity='B', time_stamp='2023-11-02 10:31', resource='Max'),
        DummyEvent(case_id='1', activity='C', time_stamp='2023-11-02 10:32', resource='Max'),

        DummyEvent(case_id='2', activity='A', time_stamp='2023-11-03 10:32', resource='Max'),
        DummyEvent(case_id='2', activity='C', time_stamp='2023-11-03 10:33', resource='Max'),
        DummyEvent(case_id='2', activity='B', time_stamp='2023-11-03 10:34', resource='Max'),

        DummyEvent(case_id='3', activity='A', time_stamp='2023-11-04 10:35', resource='Max'),
        DummyEvent(case_id='3', activity='B', time_stamp='2023-11-04 10:36', resource='Max'),
        DummyEvent(case_id='3', activity='C', time_stamp='2023-11-04 10:37', resource='Max'),
        DummyEvent(case_id='3', activity='D', time_stamp='2023-11-04 10:38', resource='Max'),
    ]).build()
