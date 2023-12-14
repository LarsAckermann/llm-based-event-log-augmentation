import typing
from abc import ABC

from pipelines.augmentation.step import BasePipelineStep


class BasePipeline(ABC):

    def __init__(self, steps: typing.List[BasePipelineStep]):
        self._steps = steps

    def run(self):
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()


class AugmentationPipeline(BasePipeline):
    def run(self):
        step_result = None
        for step in self._steps:
            step_result = step.run(step_result)
