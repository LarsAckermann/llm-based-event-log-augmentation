import typing
import pandas as pd
import anonymize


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


def example_trace() -> pd.DataFrame:
    return (DummyEventLogDFBuilder([
        DummyEvent(case_id='1', activity='Fill in sugar', time_stamp='2023-11-02 10:30', resource='Max'),
        DummyEvent(case_id='1', activity='Mix all ingredients', time_stamp='2023-11-02 10:31', resource='Maya'),
        DummyEvent(case_id='1', activity='Prepare dishes', time_stamp='2023-11-02 10:32', resource='John')])
            .build())


def toy_example_abstract_ab_and_c_xor_d() -> pd.DataFrame:
    return anonymize.anonymize([toy_example_realistic_ab_and_c_xor_d()])[0]


def toy_example_realistic_ab_and_c_xor_d() -> pd.DataFrame:
    return DummyEventLogDFBuilder([
        DummyEvent(case_id='1', activity='Print form', time_stamp='2023-11-02 10:30', resource='Max'),
        DummyEvent(case_id='1', activity='Enter core data', time_stamp='2023-11-02 10:31', resource='Max'),
        DummyEvent(case_id='1', activity='Fill in detail fields', time_stamp='2023-11-02 10:32', resource='Max'),
        DummyEvent(case_id='1', activity='Send form', time_stamp='2023-11-02 10:33', resource='Max'),

        DummyEvent(case_id='2', activity='Print form', time_stamp='2023-11-03 10:32', resource='Max'),
        DummyEvent(case_id='2', activity='Fill in detail fields', time_stamp='2023-11-03 10:33', resource='Max'),
        DummyEvent(case_id='2', activity='Enter core data', time_stamp='2023-11-03 10:34', resource='Max'),
        DummyEvent(case_id='2', activity='Send form', time_stamp='2023-11-03 10:35', resource='Max'),

        DummyEvent(case_id='3', activity='Print form', time_stamp='2023-11-04 10:35', resource='Max'),
        DummyEvent(case_id='3', activity='Enter core data', time_stamp='2023-11-04 10:36', resource='Max'),
        DummyEvent(case_id='3', activity='Fill in detail fields', time_stamp='2023-11-04 10:37', resource='Max'),
        DummyEvent(case_id='3', activity='Check form', time_stamp='2023-11-04 10:38', resource='Max'),
        DummyEvent(case_id='3', activity='Send form', time_stamp='2023-11-04 10:39', resource='Max'),
    ]).build()
