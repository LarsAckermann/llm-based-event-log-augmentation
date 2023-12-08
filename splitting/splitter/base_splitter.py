from abc import ABC
import pandas as pd
import typing

from splitting.splitter.configuration import SplitResult, SplitterConfiguration


class AbstractSplitter(ABC):
    def split(self, event_log: pd.DataFrame, **kwargs) -> typing.List[SplitResult]:
        raise NotImplementedError()

    @staticmethod
    def format_id() -> str:
        raise NotImplementedError()

    @staticmethod
    def is_repeatable() -> bool:
        """
        Check if the splitter is repeatable with different results.

        :return: True if repeatable with different result, False otherwise
        (i.e. in case the splitting is deterministic).
        """
        raise NotImplementedError()

    @staticmethod
    def check_configuration(configuration: SplitterConfiguration) -> bool:
        """
        Check if the provided configuration is valid for the splitter.

        :param configuration: Splitter configuration.
        :return: True if the configuration is valid, False otherwise.
        """
        raise NotImplementedError()
