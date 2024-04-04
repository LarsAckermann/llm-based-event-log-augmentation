import os
import typing

import pandas as pd
import pm4py
from tqdm import tqdm

from pipelines.augmentation.step import BasePipelineStep
from pipelines.evaluation.steps.conformance_evaluation import ConformanceEvaluation
from pipelines.evaluation.steps.directly_follow_duration_evaluation import DirectlyFollowDurationEvaluation
from pipelines.evaluation.steps.duration_evaluation import DurationEvaluation
from pipelines.evaluation.steps.event_log_evaluation import EventLogCharacteristicEvaluation
from pipelines.evaluation.steps.syntactical_evaluation import SyntacticalEvaluation
from pipelines.evaluation.steps.trace_variants_evaluation import TraceVariantsEvaluation
from utils.viz import PlotExporter


class Evaluation(BasePipelineStep):
    def __init__(self, data_dir: str, evaluations_dir: str, file_path: str, augmentation_factors: typing.List[float],
                 evaluation_steps: typing.List[str], console_only=True):
        self._data_dir = data_dir
        self._file_path = file_path
        self._evaluations_dir = evaluations_dir
        self._augmentation_factors = [str(aug_factor) for aug_factor in augmentation_factors]
        self._evaluation_steps = evaluation_steps
        self._console_only = console_only

    def run(self, train_scarcity: pd.DataFrame, train_aug: typing.List[pd.DataFrame], event_log_full: pd.DataFrame, dry_run: bool) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:

        train_log = pm4py.read_xes(os.path.join(self._data_dir, 'train.xes'))
        test_log = pm4py.read_xes(os.path.join(self._data_dir, 'test.xes'))
        complete_log = pm4py.read_xes(self._file_path)

        steps = []
       # if 'ConformanceEvaluation' in self._evaluation_steps:
       #     steps.append(ConformanceEvaluation(train_log, event_data, self._augmentation_factors,
       #                                        reference_log=complete_log))
        if 'SyntacticalEvaluation' in self._evaluation_steps:
            steps.append(
                SyntacticalEvaluation(event_log_full, train_scarcity, train_aug, self._augmentation_factors))
        if 'DirectlyFollowDurationEvaluation' in self._evaluation_steps:
            steps.append(
                DirectlyFollowDurationEvaluation(event_log_full, train_scarcity, train_aug, self._augmentation_factors))
        if 'TimeFeatureEvaluation' in self._evaluation_steps:
            steps.append(DurationEvaluation(event_log_full, train_scarcity, train_aug, self._augmentation_factors))
        if 'EventLogCharacteristicEvaluation' in self._evaluation_steps:
            steps.append(
                EventLogCharacteristicEvaluation(event_log_full, train_scarcity, train_aug, self._augmentation_factors))
        #if 'TraceVariantsEvaluation' in self._evaluation_steps:
        #    steps.append(TraceVariantsEvaluation(train_log, event_data, self._augmentation_factors))

        plot_exporter = PlotExporter()

        for step in tqdm(steps):
            step.run()
            step.print_to_console()
            if self._console_only is False:
                step.store_results(self._evaluations_dir, plot_exporter)

        return []

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return {
            'evaluation_steps': self._evaluation_steps,
            'augmentation_factors': self._augmentation_factors
        }

    @staticmethod
    def get_available_evaluations():
        return ['ConformanceEvaluation',
                'SyntacticalEvaluation',
                'DirectlyFollowDurationEvaluation',
                'TimeFeatureEvaluation',
                'EventLogCharacteristicEvaluation',
                'TraceVariantsEvaluation']

    @staticmethod
    def get_name() -> str:
        return 'Evaluation'
