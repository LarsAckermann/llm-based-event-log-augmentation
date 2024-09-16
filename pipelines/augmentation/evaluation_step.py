import typing
import pandas as pd

from tqdm import tqdm

from metrics.data.data_metric import AbstractDataMetric
from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep
from pipelines.evaluation.steps.conformance_evaluation import ConformanceEvaluation
from pipelines.evaluation.steps.directly_follow_duration_evaluation import DirectlyFollowDurationEvaluation
from pipelines.evaluation.steps.duration_evaluation import DurationEvaluation
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from pipelines.evaluation.steps.event_log_evaluation import EventLogCharacteristicEvaluation
from pipelines.evaluation.steps.generic_evaluation import GenericEvaluation
from pipelines.evaluation.steps.syntactical_evaluation import SyntacticalEvaluation
from pipelines.evaluation.steps.trace_variants_evaluation import TraceVariantsEvaluation
from utils.viz import PlotExporter
from pm4py.objects.bpmn.obj import BPMN


class Evaluation(BasePipelineStep):
    def __init__(self, evaluations_dir: str, augmentation_factors: typing.List[float],
                 evaluation_steps: typing.List[str], metric: AbstractDataMetric, console_only=True,
                 process_model: BPMN = None):
        self._evaluations_dir = evaluations_dir
        self._augmentation_factors = [str(aug_factor) for aug_factor in augmentation_factors]
        self._evaluation_steps = evaluation_steps
        self._console_only = console_only
        self._process_model = process_model
        self._steps = []
        self._metric = metric

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[typing.List[pd.DataFrame], pd.DataFrame]:

        self._steps.clear()

        if 'ConformanceEvaluation' in self._evaluation_steps:
            self._steps.append(ConformanceEvaluation(context.get_full_event_log(),
                                                     context.get_unaugmented_scarce_data(),
                                                     train_aug,
                                                     self._augmentation_factors,
                                                     self._process_model))
        if 'SyntacticalEvaluation' in self._evaluation_steps:
            self._steps.append(
                SyntacticalEvaluation(context.get_full_event_log(),
                                      context.get_unaugmented_scarce_data(),
                                      train_aug,
                                      self._augmentation_factors))
        if 'DirectlyFollowDurationEvaluation' in self._evaluation_steps:
            self._steps.append(
                DirectlyFollowDurationEvaluation(context.get_full_event_log(),
                                                 context.get_unaugmented_scarce_data(),
                                                 train_aug,
                                                 self._augmentation_factors))
        if 'TimeFeatureEvaluation' in self._evaluation_steps:
            self._steps.append(DurationEvaluation(context.get_full_event_log(),
                                                  context.get_unaugmented_scarce_data(),
                                                  train_aug,
                                                  self._augmentation_factors))
        if 'EventLogCharacteristicEvaluation' in self._evaluation_steps:
            self._steps.append(
                EventLogCharacteristicEvaluation(context.get_full_event_log(),
                                                 context.get_unaugmented_scarce_data(),
                                                 train_aug,
                                                 self._augmentation_factors))
        if 'TraceVariantsEvaluation' in self._evaluation_steps:
            self._steps.append(TraceVariantsEvaluation(context.get_full_event_log(),
                                                       context.get_unaugmented_scarce_data(),
                                                       train_aug,
                                                       self._augmentation_factors))
        if 'GenericEvaluation' in self._evaluation_steps:
            self._steps.append(GenericEvaluation(context.get_full_event_log(),
                                                 context.get_unaugmented_scarce_data(),
                                                 train_aug,
                                                 self._augmentation_factors,
                                                 self._metric))

        plot_exporter = PlotExporter()

        for step in tqdm(self._steps):
            step.run()
            step.print_to_console()
            if self._console_only is False:
                step.store_results(self._evaluations_dir, plot_exporter)

        return train_aug

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        logging_content = {
            'evaluation_steps': self._evaluation_steps,
            'augmentation_factors': self._augmentation_factors
        }
        generic_measurement = None
        for measurement in self.get_steps():
            if GenericEvaluation.get_name() == measurement.get_name():
                generic_measurement = measurement
        if generic_measurement is not None:
            assert isinstance(generic_measurement, GenericEvaluation)
            logging_content['generic_eval_metric'] = generic_measurement.metric.get_name()
        return logging_content

    def get_steps(self) -> typing.List[BaseEvaluationPipelineStep]:
        return self._steps

    @staticmethod
    def get_available_evaluations():
        return ['ConformanceEvaluation',
                'SyntacticalEvaluation',
                'DirectlyFollowDurationEvaluation',
                'TimeFeatureEvaluation',
                'EventLogCharacteristicEvaluation',
                'TraceVariantsEvaluation',
                'GenericEvaluation']

    @staticmethod
    def get_name() -> str:
        return 'Evaluation'
