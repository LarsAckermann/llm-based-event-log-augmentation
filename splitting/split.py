import os
import typing

import pandas as pd
import pm4py

from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.k_fold_splitter import KFoldSplitter
from splitting.splitter.random_splitter import RandomSplitter
from splitting.splitter.time_splitter import TimeSplitter
from splitting.splitter.train_only_splitter import TrainOnlySplitter


class Splitter(BasePipelineStep):

    def __init__(self, splitter_config: SplitterConfiguration, target_dir: str, verbose=False,
                 store_splits=True) -> None:
        super().__init__()
        self._configuration = splitter_config
        self._target_dir = target_dir
        self._verbose = verbose
        self._store_splits = store_splits

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[pd.DataFrame, typing.List[pd.DataFrame]]:

        if self._verbose:
            print(f' Start splitting the event log into training and test data')

        if self._configuration.name == TimeSplitter.name():
            event_log_splitter = TimeSplitter()

            assert TimeSplitter.check_configuration(self._configuration), f'TimeSplitter configuration is not correct'
            split_result = event_log_splitter.split(event_log=train_aug,
                                                    training_size=self.calculate_training_size(context=context),
                                                    by=self._configuration.by)
            if self._store_splits:
                os.makedirs(self._target_dir, exist_ok=True)
                split_result[0].store(train_dir=self._target_dir,
                                      test_dir=self._target_dir,
                                      verbose=self._verbose)

        elif self._configuration.name == RandomSplitter.name():
            event_log_splitter = RandomSplitter()

            assert event_log_splitter.check_configuration(
                self._configuration), f'RandomSplitter configuration is not correct'
            split_result = event_log_splitter.split(train_aug,
                                                    training_size=self.calculate_training_size(context=context),
                                                    seed=self._configuration.seeds[0])
            if self._store_splits:
                os.makedirs(self._target_dir, exist_ok=True)
                split_result[0].store(train_dir=os.path.join(self._target_dir, 'train.xes'),
                                      test_dir=os.path.join(self._target_dir, 'test.xes'),
                                      verbose=self._verbose)

        elif self._configuration.name == KFoldSplitter.name():
            event_log_splitter = KFoldSplitter()

            assert event_log_splitter.check_configuration(
                self._configuration), f'KFoldSplitter configuration is not correct'

            split_result = event_log_splitter.split(train_aug,
                                                    folds=self._configuration.folds,
                                                    seed=self._configuration.seeds[0])
            for i, fold in enumerate(split_result):
                if self._store_splits:
                    os.makedirs(self._target_dir, exist_ok=True)
                    fold.store(train_dir=os.path.join(self._target_dir, f'train_{i}.xes'),
                               test_dir=os.path.join(self._target_dir, f'test_{i}.xes'),
                               verbose=self._verbose)
        elif self._configuration.name == TrainOnlySplitter.name():
            event_log_splitter = TrainOnlySplitter()
            split_result = event_log_splitter.split(train_aug)
        else:
            raise ValueError(f'Splitter with name {self._configuration.name} does not exist.')

        if self._verbose:
            print(f' Splitting done!')

        train_log = pm4py.convert_to_dataframe(split_result[0].train_log)
        test_log = pm4py.convert_to_dataframe(split_result[0].test_log)
        # assert all(
        #     not case_id.startswith("scarce") for case_id in test_log['case:concept:name'].unique())
        return train_log

    def calculate_training_size(self, context: AbstractPipelineContext):
        return self._configuration.training_size

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return {
            'target dir': self._target_dir,
            'config': self._configuration.to_dict()
        }

    @staticmethod
    def get_name() -> str:
        return 'TrainTest Split'


class ScalingSubSplitter(Splitter):

    def __init__(self, splitter_config: SplitterConfiguration, target_dir: str, scaling: float, verbose=False) -> None:
        super().__init__(splitter_config, target_dir, verbose, False)
        self._scaling_factor = scaling

    def calculate_training_size(self, context: AbstractPipelineContext):
        return self._configuration.training_size / self._scaling_factor

    @staticmethod
    def get_name() -> str:
        return ScalingSubSplitter.__name__


class DummySplitter(BasePipelineStep):
    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[typing.List[pd.DataFrame], pd.DataFrame]:
        return train_aug
