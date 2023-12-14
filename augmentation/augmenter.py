import abc
import typing

import pandas as pd

from pipelines.augmentation.step import BasePipelineStep


class Augmentation(abc.ABC):
    def augment(self, event_data: pd.DataFrame):
        raise NotImplementedError('Implement me!')


class Augmenter(BasePipelineStep):

    def __init__(self, augmentations: typing.List[Augmentation]) -> None:
        super().__init__()
        self._augmentations = augmentations

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        all_augmentations = []
        for aug in self._augmentations:
            all_augmentations.append(aug.augment(event_data))
        return all_augmentations


class DummyAugmentation(Augmentation):

    def augment(self, event_data: pd.DataFrame) -> pd.DataFrame:
        return event_data
