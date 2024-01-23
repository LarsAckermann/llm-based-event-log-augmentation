import pm4py
import typing
import pandas as pd
from pm4py.objects.log.obj import EventLog

from splitting.splitter import get_partition
from splitting.splitter.base_splitter import AbstractSplitter
from splitting.splitter.configuration import SplitResult, SplitterConfiguration


class TimeSortingOption:
    FIRST = 'first'
    LAST = 'last'


class TimeSplitter(AbstractSplitter):
    SUPPORTED_SORTING = {TimeSortingOption.FIRST, TimeSortingOption.LAST}

    def split(self, event_log: pd.DataFrame, training_size: float = 0.8, by: str = 'first') -> typing.List[SplitResult]:
        """
        Split the event log based on time.

        :param event_log: The input event log.
        :param training_size: The proportion of data to be used for training.
        :param by: Sorting option ('first' or 'last').
        :return: List of SplitResult objects.
        """

        assert 0 < training_size < 1, f'Training size should be within the range (0, 1) but was {training_size}'
        assert by in self.SUPPORTED_SORTING, f"Invalid sorting option. Supported " \
                                             f"options: {', '.join(self.SUPPORTED_SORTING)}"

        result = []
        event_log = pm4py.convert_to_event_log(event_log)

        # Build a DataFrame with case id and the corresponding starting time
        df = TimeSplitter.create_sorted_event_log(event_log, by)
        training_cases, test_cases = get_partition(training_size, df['case_id'].values)

        train_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', training_cases)
        test_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', test_cases)

        result.append(SplitResult(f'{TimeSplitter.name()}_{by}', train_log, test_log))
        return result

    @staticmethod
    def create_sorted_event_log(event_log: EventLog, by: str) -> pd.DataFrame:
        assert by in TimeSplitter.SUPPORTED_SORTING

        data = []
        for trace in event_log:
            if len(trace) > 0:
                time = trace[0]['time:timestamp'] if by == TimeSortingOption.FIRST else trace[-1]['time:timestamp']
                data.append([trace.attributes['concept:name'], time])

        df = pd.DataFrame(data, columns=['case_id', 'time'])
        df = df.sort_values(by=['time']).reset_index(drop=True)
        return df

    @staticmethod
    def is_repeatable() -> bool:
        return False

    @staticmethod
    def name() -> str:
        return 'time'

    @staticmethod
    def check_configuration(configuration: SplitterConfiguration) -> bool:
        return (
                configuration.by is not None
                and configuration.training_size is not None
                and 0 < configuration.training_size < 1
                and configuration.by in TimeSplitter.SUPPORTED_SORTING
        )