import random
import typing
import pandas as pd
import pm4py

from splitting.splitter import get_partition
from splitting.splitter.base_splitter import AbstractSplitter
from splitting.splitter.configuration import SplitResult, SplitterConfiguration


class RandomSplitter(AbstractSplitter):
    def split(self, event_log: pd.DataFrame, training_size: float = 0.8, seed: int = 42) -> typing.List[SplitResult]:
        assert 0 < training_size < 1, f'Training size should be within the range (0, 1) but was {training_size}'

        result = []
        case_ids = [trace.attributes['concept:name'] for trace in event_log]

        random.seed(seed)
        random.shuffle(case_ids)
        training_cases, test_cases = get_partition(training_size, case_ids)

        train_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', training_cases)
        test_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', test_cases)

        result.append(SplitResult(RandomSplitter.format_id(), train_log, test_log))
        return result

    @staticmethod
    def is_repeatable() -> bool:
        return True

    @staticmethod
    def format_id() -> str:
        return 'random'

    @staticmethod
    def check_configuration(configuration: SplitterConfiguration) -> bool:
        return (
            configuration.training_size is not None
            and configuration.seeds is not None
            and configuration.repetitions is not None
            and len(configuration.seeds) == configuration.repetitions
            and configuration.repetitions >= 1
            and 0 < configuration.training_size < 1
        )