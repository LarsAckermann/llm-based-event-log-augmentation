import os
import typing

import pandas as pd

from pipelines.step import BasePipelineStep
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSplitter
from splitting.splitter.random_splitter import RandomSplitter
from splitting.splitter.k_fold_splitter import KFoldSplitter


class Splitter(BasePipelineStep):

    def run(self, configuration: SplitterConfiguration, target_dir: str, event_log: pd.DataFrame,
            verbose=False) -> pd.DataFrame | typing.List[pd.DataFrame]:

        if verbose:
            print(f' Start splitting the event log into training and test data')

        os.makedirs(target_dir, exist_ok=True)

        if configuration.name == TimeSplitter.name():
            event_log_splitter = TimeSplitter()

            assert TimeSplitter.check_configuration(configuration), f'TimeSplitter configuration is not correct'
            split_result = event_log_splitter.split(event_log=event_log,
                                                    training_size=configuration.training_size,
                                                    by=configuration.by)
            split_result[0].store(train_dir=os.path.join(target_dir, 'train.xes'),
                                  test_dir=os.path.join(target_dir, 'test.xes'),
                                  verbose=verbose)

        elif configuration.name == RandomSplitter.name():
            event_log_splitter = RandomSplitter()

            assert event_log_splitter.check_configuration(configuration), f'RandomSplitter configuration is not correct'
            split_result = event_log_splitter.split(event_log,
                                                    training_size=configuration.training_size,
                                                    seed=configuration.seeds[0])
            split_result[0].store(train_dir=os.path.join(target_dir, 'train.xes'),
                                  test_dir=os.path.join(target_dir, 'test.xes'),
                                  verbose=verbose)

        elif configuration.name == KFoldSplitter.name():
            event_log_splitter = KFoldSplitter()

            assert event_log_splitter.check_configuration(configuration), f'KFoldSplitter configuration is not correct'

            split_result = event_log_splitter.split(event_log,
                                                    folds=configuration.folds,
                                                    seed=configuration.seeds[0])
            for i, fold in enumerate(split_result):
                fold.store(train_dir=os.path.join(target_dir, f'train_{i}.xes'),
                           test_dir=os.path.join(target_dir, f'test_{i}.xes'),
                           verbose=verbose)
        else:
            raise ValueError(f'Splitter with name {configuration.name} does not exist.')

        if verbose:
            print(f' Splitting done!')

        return split_result[0].train_log

    @staticmethod
    def get_name() -> str:
        return 'TrainTest Split'







