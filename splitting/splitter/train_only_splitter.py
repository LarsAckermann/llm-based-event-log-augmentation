import typing

import pandas as pd

from splitting.splitter.base_splitter import AbstractSplitter
from splitting.splitter.configuration import SplitResult, SplitterConfiguration


class TrainOnlySplitter(AbstractSplitter):
    def split(self, event_log: pd.DataFrame, training_size: float = 0.8, seed: int = 42) -> typing.List[SplitResult]:
        result = [SplitResult(f'{TrainOnlySplitter.name()}', train_log=event_log, test_log=pd.DataFrame())]
        return result

    @staticmethod
    def is_repeatable() -> bool:
        return True

    @staticmethod
    def name() -> str:
        return 'train_only'

    @staticmethod
    def check_configuration(configuration: SplitterConfiguration) -> bool:
        return True
