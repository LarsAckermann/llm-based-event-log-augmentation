import typing
from abc import ABC

import pandas as pd

from pipelines.augmentation import AbstractPipelineContext


class BasePipelineStep(ABC):

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[typing.List[pd.DataFrame], pd.DataFrame]:
        raise NotImplementedError()

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()
