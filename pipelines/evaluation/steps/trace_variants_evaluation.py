import pandas as pd
import typing
import os
import json
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils import event_log_utils
from utils.viz import PlotExporter


OVERALL_RESULT_METRIC = 'F1 Score (Bestandsdaten + aug)'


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

    def run_old(self):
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
                'Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug)': len(detected_valid_variants) / len(
                    all_variants),
                'Precision Bestandsdaten': len(scarcity_variants) / len(scarcity_variants_valid),
                'Precision aktuell (Bestandsdaten + aug)': len(detected_valid_variants) / len(detected_variants),
                'Gefunden': len(detected_valid_novel_variants) / len(to_explore),
                'Error Rate (aug)': len(detected_invalid_variants) / len(detected_variants),
                'Precision (aug)': len(detected_valid_novel_variants) / len(detected_novel_variants),
                'Fehlerquote (aug)': len(detected_invalid_novel_variants) / len(detected_novel_variants)
            }

    def run(self):
        # All known trace variants about the process
        variants_full_event_log = event_log_utils.get_variants(self.event_log_full)
        # Trace variants contained in the scarce log
        variants_scarce_log = event_log_utils.get_variants(self.train_scarcity)
        variants_scarce_log_valid = variants_scarce_log.intersection(variants_full_event_log)
        # Trace variants that should be found to compensate the lack of data
        variants_to_find = variants_full_event_log.difference(variants_scarce_log)

        for aug_event_log, aug_factor in zip(self.train_aug, self.augmentation_factors):
            variants_augmented_log = event_log_utils.get_variants(aug_event_log)

            # Extract trace variants that are novel, i.e., not already contained in the scarce log, regardless of
            # their conformance
            variants_augmented_log_novel = variants_augmented_log.difference(variants_scarce_log)
            variants_augmented_log_valid = variants_augmented_log.intersection(variants_full_event_log)

            variants_augmented_log_novel_and_valid = variants_augmented_log_novel.intersection(variants_full_event_log)

            variants_augmented_log_invalid = variants_augmented_log.difference(variants_full_event_log)
            print(variants_augmented_log_invalid)
            variants_augmented_log_novel_and_invalid = variants_augmented_log_invalid.difference(variants_scarce_log)

            self.trace_variants_metrics[aug_factor] = {
                'Entdeckungsstand (Recall) Bestandsdaten [Wie viel Prozent aller validen Varianten wurden entdeckt?]':
                    self.recall(n_valid_variants=len(variants_scarce_log_valid),
                                n_total_valid_variants=len(variants_full_event_log)),
                'Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug) '
                '[Wie viel Prozent aller validen Varianten wurden entdeckt?]': self.recall(
                    n_valid_variants=len(variants_augmented_log_valid),
                    n_total_valid_variants=len(variants_full_event_log)),

                'Precision Bestandsdaten [Wie viele Varianten der Bestandsdaten sind richtig]': self.precision(
                    n_valid_variants=len(variants_scarce_log_valid),
                    n_total_variants=len(variants_scarce_log)),
                'Precision [wie viele der neu gefundenen Varianten sind richtig] (aug)': self.precision(
                    n_valid_variants=len(variants_augmented_log_novel_and_valid),
                    n_total_variants=len(variants_augmented_log_novel)),
                'Precision aktuell (Bestandsdaten + aug) [wie viele der Varianten sind richtig]': self.precision(
                    n_valid_variants=len(variants_augmented_log_valid),
                    n_total_variants=len(variants_augmented_log)),

                'F1 Score (Bestandsdaten)': self.calculate_f1_score(
                    precision=len(variants_scarce_log_valid) / len(variants_scarce_log),
                    recall=len(variants_scarce_log_valid) / len(variants_full_event_log)
                ),
                'F1 Score (Bestandsdaten + aug)': self.calculate_f1_score(
                    precision=len(variants_augmented_log_valid) / len(variants_augmented_log),
                    recall=len(variants_augmented_log_valid) / len(variants_full_event_log)
                ),
                'Gefunden [wie viel Prozent der zu findenden Varianten wurden gefunden]': len(
                    variants_augmented_log_novel_and_valid) / len(variants_to_find),
                'Fehlerquote [wie viele der neu gefundenen Varianten sind falsch] (aug)': 0.0 if len(
                    variants_augmented_log_novel) == 0 else len(
                    variants_augmented_log_novel_and_invalid) / len(variants_augmented_log_novel)
            }

            self.new_variants[aug_factor] = [v for v in variants_augmented_log_novel_and_valid]

    def recall(self, n_valid_variants: int, n_total_valid_variants: int) -> float:
        if n_total_valid_variants > 0:
            return n_valid_variants / n_total_valid_variants
        return 0.0

    def precision(self, n_valid_variants: int, n_total_variants: int) -> float:
        if n_total_variants > 0:
            return n_valid_variants / n_total_variants
        return 0.0

    def calculate_f1_score(self, precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        else:
            return 2 * ((precision * recall) / (precision + recall))

    def print_to_console(self):
        report = '\n########################################\n TRACE VARIANTS EVALUATION ' \
                 '\n########################################\n'

        for aug_factor in self.new_variants.keys():
            report = report + f'Aug. Factor {aug_factor}: {len(self.new_variants[aug_factor])} new and valid variants found\n'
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
    def get_overall_result_metric_name() -> str:
        return OVERALL_RESULT_METRIC

    @staticmethod
    def get_name() -> str:
        return 'TraceVariantsEvaluation'
