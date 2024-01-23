import typing

import pandas as pd

from pipelines.augmentation.step import BasePipelineStep


class Preprocessor(BasePipelineStep):
    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        event_data['time:timestamp'] = pd.to_datetime(event_data['time:timestamp'], format='%Y-%m-%d %H:%M:%S')

        return event_data

    @staticmethod
    def get_name(self) -> str:
        'Preprocessor'
