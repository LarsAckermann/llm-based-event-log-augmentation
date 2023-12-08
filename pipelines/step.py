import typing
from abc import ABC

import pandas as pd


class BasePipelineStep(ABC):

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()
