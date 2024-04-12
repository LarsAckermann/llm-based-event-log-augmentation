import pandas as pd
import typing
import os
import json
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils import event_log_utils
from utils.viz import PlotExporter


class TraceVariantsEvaluation(BaseEvaluationPipelineStep):

    def __init__(self,
                 event_log_full: pd.DataFrame,
                 train_scarcity: pd.DataFrame,
                 train_aug: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str]):
        assert len(train_aug) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(train_aug)} ' \
                                                                       f'and {len(augmentation_factors)}'
        self.event_log_full = event_log_full
        self.train_scarcity = train_scarcity
        self.train_aug = train_aug
        self.augmentation_factors = augmentation_factors

        # Results
        self.new_variants = {}
        self.trace_variants_metrics = {}

    def run(self):
        all_variants = event_log_utils.get_variants(self.event_log_full)

        scarcity_variants = event_log_utils.get_variants(self.train_scarcity)
        scarcity_variants_valid = scarcity_variants.intersection(all_variants)

        to_explore = all_variants.difference(scarcity_variants)

        for event_log, aug_factor in zip(self.train_aug, self.augmentation_factors):
            detected_variants = event_log_utils.get_variants(event_log)

            detected_novel_variants = detected_variants.difference(scarcity_variants)
            detected_valid_variants = detected_variants.intersection(all_variants)
            detected_valid_novel_variants = detected_novel_variants.intersection(all_variants)
            detected_invalid_variants = detected_variants.difference(all_variants)
            detected_invalid_novel_variants = detected_invalid_variants.difference(scarcity_variants)

            self.new_variants[aug_factor] = [v for v in detected_variants]
            self.trace_variants_metrics[aug_factor] = {
                'Entdeckungsstand (Recall) Bestandsdaten': len(scarcity_variants) / len(all_variants),
                'Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug)': len(detected_valid_variants) / len(all_variants),
                'Precision Bestandsdaten': len(scarcity_variants) / len(scarcity_variants_valid),
                'Precision aktuell (Bestandsdaten + aug)': len(detected_valid_variants) / len(detected_variants),
                'Gefunden': len(detected_valid_novel_variants) / len(to_explore),
                'Error Rate (aug)': len(detected_invalid_variants) / len(detected_variants),
                'Precision (aug)': len(detected_valid_novel_variants) / len(detected_novel_variants),
                'Fehlerquote (aug)': len(detected_invalid_novel_variants) / len(detected_novel_variants)
            }

    def print_to_console(self):
        report = '\n########################################\n TRACE VARIANTS EVALUATION ' \
                 '\n########################################\n'

        for aug_factor in self.new_variants.keys():
            report = report + f'Aug. Factor {aug_factor}: {len(self.new_variants[aug_factor])} new variants found\n'
            for variant in self.new_variants[aug_factor]:
                report = report + f'\t\t {variant} \n'

        report = report + '----------------------------------------------------\n'

        for aug_factor in self.trace_variants_metrics.keys():
            report = report + f'Aug. Factor {aug_factor}:\n'
            for metric in self.trace_variants_metrics[aug_factor].keys():
                report = report + f'\t\t {metric}: {self.trace_variants_metrics[aug_factor][metric]} \n'

        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        with open(os.path.join(result_dir, 'trace_variants_evaluation.json'), 'w', encoding='utf8') as f:
            json.dump(self.new_variants, f)

        with open(os.path.join(result_dir, 'trace_variants_evaluation_metrics.json'), 'w', encoding='utf8') as f:
            json.dump(self.trace_variants_metrics, f)

    @staticmethod
    def get_name() -> str:
        return 'TraceVariantsEvaluation'


