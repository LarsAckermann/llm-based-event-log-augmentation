import os
import pandas as pd
import pm4py
from tqdm import tqdm
import typing

from pipelines.augmentation.step import BasePipelineStep
from pm4py.objects.log.obj import EventLog


class XesExporter:

    @staticmethod
    def write_xes(target_dir: str, file_name: str, event_log: pd.DataFrame | EventLog):
        os.makedirs(target_dir, exist_ok=True)
#        event_log.to_csv(os.path.join(target_dir, f'{file_name}.csv'))
        pm4py.write_xes(event_log, os.path.join(target_dir, f'{file_name}.xes'))

    @staticmethod
    def write_xes_batch(target_dir: str, file_names: typing.List[str], event_logs: typing.List[pd.DataFrame]):
        assert len(file_names) == len(event_logs), f'Expect file_names and event_logs to be of same size, ' \
                                                   f'but was {len(file_names)} and {len(event_logs)}'

        os.makedirs(target_dir, exist_ok=True)

        for file_name, event_log in tqdm(zip(file_names, event_logs)):
            pm4py.write_xes(event_log, os.path.join(target_dir, file_name))


class XesWriter(BasePipelineStep):

    def __init__(self, target_dir: str, file_name: str) -> None:
        super().__init__()
        self._file_name = file_name
        self._target_dir = target_dir

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], dry_run: bool) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:

        if dry_run:
            return event_data

        if isinstance(event_data, pd.DataFrame):
            XesExporter.write_xes(target_dir=self._target_dir, file_name=self._file_name, event_log=event_data)
        elif isinstance(event_data, list):
            for one_log in event_data:
                XesExporter.write_xes(target_dir=self._target_dir, file_name=self._file_name, event_log=one_log)
        else:
            raise ValueError('Can only write pandas DataFrames or a list of them!')

        return event_data

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return {
            'target dir': self._target_dir,
            'filename': self._file_name
        }

    @staticmethod
    def get_name() -> str:
        return 'XesWriter'
