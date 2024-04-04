import typing

import pandas as pd

from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep


class Preprocessor(BasePipelineStep):

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[typing.List[pd.DataFrame], pd.DataFrame]:
        event_data_subset = train_aug[['case:concept:name', 'concept:name', 'time:timestamp']]
        event_data_subset['time:timestamp'] = pd.to_datetime(event_data_subset['time:timestamp'],
                                                             format='%Y-%m-%d %H:%M:%S')
        return event_data_subset

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return '<nothing to log>'

    @staticmethod
    def get_name() -> str:
        return 'Preprocessor'
