import pandas as pd
import typing

from metrics.data.data_metric import BaseDataMetric
from utils import event_log_utils


class TraceVariantsGain(BaseDataMetric):
    @staticmethod
    def _recall(n_valid_variants: int, n_total_valid_variants: int) -> float:
        if n_total_valid_variants > 0:
            return n_valid_variants / n_total_valid_variants
        return 0.0

    @staticmethod
    def _precision(n_valid_variants: int, n_total_variants: int) -> float:

        if n_total_variants > 0:
            return n_valid_variants / n_total_variants
        return 0.0

    @staticmethod
    def _calculate_f1_score(precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        else:
            return 2 * ((precision * recall) / (precision + recall))

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> typing.Dict[str, typing.Any]:
        # All known trace variants about the process
        variants_full_event_log = event_log_utils.get_variants(full_event_log)

        # Trace variants contained in the scarce log
        variants_scarce_log = event_log_utils.get_variants(scarce_event_log)
        variants_scarce_log_valid = variants_scarce_log.intersection(variants_full_event_log)

        # Trace variants that should be found to compensate the lack of data
        variants_to_find = variants_full_event_log.difference(variants_scarce_log)

        variants_augmented_log = event_log_utils.get_variants(augmented_event_log)

        # Extract trace variants that are novel, i.e., not already contained in the scarce log, regardless of
        # their conformance
        variants_augmented_log_novel = variants_augmented_log.difference(variants_scarce_log)
        variants_augmented_log_valid = variants_augmented_log.intersection(variants_full_event_log)

        variants_augmented_log_novel_and_valid = variants_augmented_log_novel.intersection(variants_full_event_log)

        variants_augmented_log_invalid = variants_augmented_log.difference(variants_full_event_log)
        variants_augmented_log_novel_and_invalid = variants_augmented_log_invalid.difference(variants_scarce_log)

        recall_scarce = TraceVariantsGain._recall(n_valid_variants=len(variants_scarce_log_valid),
                                            n_total_valid_variants=len(variants_full_event_log))
        recall_augmented = TraceVariantsGain._recall(
            n_valid_variants=len(variants_augmented_log_valid),
            n_total_valid_variants=len(variants_full_event_log))

        precision_scarce = TraceVariantsGain._precision(
            n_valid_variants=len(variants_scarce_log_valid),
            n_total_variants=len(variants_scarce_log))
        precision_augmented = TraceVariantsGain._precision(
            n_valid_variants=len(variants_augmented_log_novel_and_valid),
            n_total_variants=len(variants_augmented_log_novel))

        f1_scarce = TraceVariantsGain._calculate_f1_score(
            precision=len(variants_scarce_log_valid) / len(variants_scarce_log),
            recall=len(variants_scarce_log_valid) / len(variants_full_event_log))
        f1_augmented = TraceVariantsGain._calculate_f1_score(
            precision=len(variants_augmented_log_valid) / len(variants_augmented_log),
            recall=len(variants_augmented_log_valid) / len(variants_full_event_log))

        return {
            'scarce': {
                'recall': recall_scarce,
                'precision': precision_scarce,
                'f1score': f1_scarce

            },
            'augmented': {
                'recall_gain': recall_augmented - recall_scarce,
                'precision_gain': precision_augmented - precision_scarce,
                'f1score_gain': f1_augmented - f1_scarce

            }
        }

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'TraceRecall'
