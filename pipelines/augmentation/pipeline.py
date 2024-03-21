import json
import logging
import typing
from abc import ABC

from pipelines.augmentation.step import BasePipelineStep


class BasePipeline(ABC):

    def __init__(self, steps: typing.List[BasePipelineStep], logger: logging.Logger, dry_run: bool = False):
        self._steps = steps
        self._dry_run = dry_run
        self._logger = logger

    def run(self):
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()


class AugmentationPipeline(BasePipeline):
    def run(self):
        step_result = None
        for step in self._steps:
            self.log(step)
            step_result = step.run(step_result, self._dry_run)

    def log(self, step: BasePipelineStep):
        content = step.get_logging_content()
        logging.info('Step %(name)s:\n%(config)s', {'name': step.get_name(), 'config': content})
