import pandas as pd
import typing
import os
import json
from metrics.data.data_metric import AbstractDataMetric
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


class GenericEvaluation(BaseEvaluationPipelineStep):

    def __init__(self,
                 event_log_full: pd.DataFrame,
                 train_scarcity: pd.DataFrame,
                 train_aug: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str],
                 metric: AbstractDataMetric):
        assert len(train_aug) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                            f'augmentation factors must be identical, ' \
                                                            f'but was {len(train_aug)} ' \
                                                            f'and {len(augmentation_factors)}'
        self.event_log_full = event_log_full
        self.train_scarcity = train_scarcity
        self.train_aug = train_aug
        self.augmentation_factors = augmentation_factors
        self.metric = metric
        self.result = {}

    def run(self):
        base_value = self.metric.calculate(full_event_log=self.event_log_full, event_log=self.train_scarcity)
        self.result['base'] = {self.metric.get_name(): base_value}

        for aug_event_log, aug_factor in zip(self.train_aug, self.augmentation_factors):
            aug_value = self.metric.calculate(full_event_log=self.event_log_full, event_log=aug_event_log)

            self.result['aug_event_log'] = {self.metric.get_name(): aug_value}

        return self.result

    def print_to_console(self):
        report = '\n########################################\n EVALUATION ' \
                 '\n########################################\n'

        for aug_factor in self.result.keys():
            report = report + f'Aug. Factor {aug_factor}:\n'
            for metric in self.result[aug_factor].keys():
                report = report + f'\t\t {metric}: {self.result[aug_factor][metric]} \n'

        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        with open(os.path.join(result_dir, 'evaluation.json'), 'w', encoding='utf8') as f:
            json.dump(self.result, f)

    @staticmethod
    def get_name() -> str:
        return 'GenericEvaluation'
