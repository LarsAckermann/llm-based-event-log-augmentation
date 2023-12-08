import pandas as pd
import pm4py
import random
import typing

from splitting.splitter.base_splitter import AbstractSplitter
from splitting.splitter.configuration import SplitResult, SplitterConfiguration


class KFoldSplitter(AbstractSplitter):
    def split(self, event_log: pd.DataFrame, folds: int = 5, seed: int = 42) -> typing.List[SplitResult]:
        """
        Split the event log into K folds for cross-validation.

        :param event_log: The input event log.
        :param folds: The number of folds for cross-validation.
        :param seed: Seed for randomization.
        :return: List of SplitResult objects.
        """

        assert len(event_log) >= folds > 1, f"The number of folds should be greater than 1 and less " \
                                            f"than or equal to the length of the event log but was {folds}."

        case_ids = [trace.attributes['concept:name'] for trace in event_log]
        fold_size = int(len(case_ids) / folds)

        random.seed(seed)
        random.shuffle(case_ids)

        subsets = []
        for i in range(0, folds):
            if i < folds - 1:
                subsets.append(case_ids[i * fold_size:(i + 1) * fold_size])
            else:
                subsets.append(case_ids[i * fold_size:])

        # Build the folds
        result = []
        for i in subsets:
            temp_subset = subsets.copy()
            test_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', i)

            temp_subset.remove(i)
            training_ids = []
            for sub in temp_subset:
                training_ids.extend(sub)

            train_log = pm4py.filter_trace_attribute_values(event_log, 'concept:name', training_ids)
            result.append(SplitResult(KFoldSplitter.format_id(), train_log, test_log))

        return result

    @staticmethod
    def is_repeatable() -> bool:
        return True

    @staticmethod
    def format_id() -> str:
        return 'k_fold'

    @staticmethod
    def check_configuration(configuration: SplitterConfiguration) -> bool:
        return (
                configuration.folds is not None
                and configuration.seeds is not None
                and configuration.repetitions is not None
                and len(configuration.seeds) == configuration.repetitions
                and configuration.folds > 1
                and configuration.repetitions >= 1
        )
