import typing

import pandas as pd
import numpy as np

from pipelines.augmentation.step import BasePipelineStep


class Preprocessor(BasePipelineStep):
    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        event_data_subset = event_data[['case:concept:name', 'concept:name', 'time:timestamp']]
        event_data_subset['time:timestamp'] = pd.to_datetime(event_data_subset['time:timestamp'], format='%Y-%m-%d %H:%M:%S')
        return event_data_subset

    @staticmethod
    def get_name(self) -> str:
        'Preprocessor'
