import typing
from abc import ABC

import pandas as pd


class BasePipelineStep(ABC):

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], dry_run: bool) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        raise NotImplementedError()

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()
