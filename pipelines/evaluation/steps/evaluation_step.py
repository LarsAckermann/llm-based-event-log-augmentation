import typing
from abc import ABC

import pandas as pd


class BaseEvaluationPipelineStep(ABC):

    def run(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()