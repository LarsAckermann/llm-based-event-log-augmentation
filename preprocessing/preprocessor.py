import typing

import pandas as pd

from pipelines.augmentation.step import BasePipelineStep


class Preprocessor(BasePipelineStep):
    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], dry_run: bool) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        # event_data['time:timestamp'] = pd.to_datetime(event_data['time:timestamp'], format='%Y-%m-%d %H:%M:%S')

        event_data_subset = event_data[['case:concept:name', 'concept:name', 'time:timestamp']]
        event_data_subset['time:timestamp'] = pd.to_datetime(event_data_subset['time:timestamp'],
                                                             format='%Y-%m-%d %H:%M:%S')
        return event_data_subset
        # return event_data

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return '<nothing to log>'

    @staticmethod
    def get_name() -> str:
        return 'Preprocessor'
