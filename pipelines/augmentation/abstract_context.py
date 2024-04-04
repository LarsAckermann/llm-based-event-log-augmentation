import typing

import pandas as pd


class AbstractPipelineContext:
    def save_pipeline_result(self, step: typing.Any, result: typing.Any) -> None:
        """
        Stores an arbitrary result of the given baseline step.
        :param step: The step to store the result for
        :param result: The result to store
        """
        raise NotImplementedError('Not yet implemented')

    def get_full_event_log(self) -> pd.DataFrame:
        """
        Retrieves the full, unmodified event log processed by the current pipeline.
        :return: The full, unmodified event log
        """
        raise NotImplementedError('Not yet implemented')

    def get_unaugmented_scarce_data(self) -> pd.DataFrame:
        """
        Retrieves the scarce, unaugmented version of the training data.
        :return: The scarce, unaugmented training data
        """
        raise NotImplementedError('Not yet implemented')
