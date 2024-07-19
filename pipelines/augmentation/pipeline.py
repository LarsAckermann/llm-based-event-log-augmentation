import typing
from abc import ABC

from pipelines.augmentation.context import PipelineContext
from pipelines.augmentation.logger import ConfigLogger
from pipelines.augmentation.step import BasePipelineStep


class BasePipeline(ABC):

    def __init__(self, steps: typing.List[BasePipelineStep], logger: ConfigLogger, dry_run: bool = False):
        self._steps = steps
        self._dry_run = dry_run
        self._logger = logger

    def run(self):
        raise NotImplementedError()

    def get_steps(self) -> typing.List[BasePipelineStep]:
        return self._steps

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()



class AugmentationPipeline(BasePipeline):
    def run(self):
        step_result = None
        context = PipelineContext()
        for step in self._steps:
            self.log(step)
            step_result = step.run(train_aug=step_result, context=context, dry_run=self._dry_run)
            context.save_pipeline_result(step, step_result)

    def log(self, step: BasePipelineStep):
        content = step.get_logging_content()
        self._logger.log(config_to_log=content, config_to_log_key=step.get_name())
