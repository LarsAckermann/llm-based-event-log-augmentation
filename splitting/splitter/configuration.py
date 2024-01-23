import typing
import dataclasses
import logging
import os

import pandas as pd
import pm4py
from pm4py.objects.log.obj import EventLog


@dataclasses.dataclass
class SplitterConfiguration:
    name: str
    training_size: typing.Optional[float] = None
    by: typing.Optional[str] = None
    seeds: typing.Optional[typing.List[int]] = None
    repetitions: typing.Optional[int] = None
    folds: typing.Optional[int] = None

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        """
        Convert the configuration to a dictionary.

        :return: Dictionary representation of the configuration.
        """
        return {
            'name': self.name,
            'training_size': self.training_size,
            'by': self.by,
            'seeds': self.seeds,
            'repetitions': self.repetitions,
            'folds': self.folds
        }

    @staticmethod
    def from_dict(data) -> 'SplitterConfiguration':
        """
        Create a SplitterConfiguration object from a dictionary.

        :param data: Dictionary containing configuration data.
        :return: SplitterConfiguration object.
        """
        return SplitterConfiguration(
            name=data['name'],
            training_size=data['training_size'],
            by=data['by'],
            seeds=data['seeds'],
            repetitions=data['repetitions'],
            folds=data['folds']
        )


@dataclasses.dataclass
class SplitResult:
    type: str
    train_log: EventLog
    test_log: EventLog

    def store(self, train_dir: str, test_dir: str, verbose: bool = False) -> typing.Tuple[str, str]:
        """
        Store the split result in XES files.

        :param train_dir: Directory to store the training log.
        :param test_dir: Directory to store the testing log.
        :param verbose: Whether to print verbose output.
        :return: Paths to the stored training and testing logs.
        """
        logger = logging.getLogger(__name__)

        if verbose:
            logger.info('Start storing split result')

        train_log_file = os.path.join(train_dir, 'train.xes')
        test_log_file = os.path.join(test_dir, 'test.xes')

        try:
            pm4py.write_xes(self.train_log, train_log_file)
            pm4py.write_xes(self.test_log, test_log_file)
        except Exception as e:
            logger.error(f'Error saving split result: {e}')
            raise e

        if verbose:
            logger.info('Finished storing split result')

        return train_log_file, test_log_file