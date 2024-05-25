import typing
import pandas as pd
import numpy as np

from metrics.data_metric import BaseDataMetric


class PrefixSuffixGainMetric(BaseDataMetric):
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
    def _get_all_prefixes_and_suffixes_of_trace(trace: typing.List[str]) -> typing.Tuple[
        typing.Set[typing.Tuple[str]], typing.Set[typing.Tuple[str]]]:
        def get_prefixes(string):
            return [string[:i] for i in range(1, len(string))]

        def get_suffixes(string):
            return [string[i:] for i in range(1, len(string))]

        unique_prefixes = set(tuple(event) for event in get_prefixes(trace))
        unique_suffixes = set(tuple(event) for event in get_suffixes(trace))
        return unique_prefixes, unique_suffixes

    @staticmethod
    def _get_all_prefixes_and_suffixes_of_log(event_log: pd.DataFrame) -> typing.Tuple[
        typing.Set[typing.Tuple[str]], typing.Set[typing.Tuple[str]]]:
        all_prefixes = []
        all_suffixes = []
        for case_id, trace in event_log.groupby('case:concept:name'):
            trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
            prefixes, suffixes = PrefixSuffixGainMetric._get_all_prefixes_and_suffixes_of_trace(trace_as_list)
            all_prefixes.extend(prefixes)
            all_suffixes.extend(suffixes)

        return set(all_prefixes), set(all_suffixes)

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> typing.Dict[str, typing.Any]:
        # All known and valid prefixes and suffixes
        prefixes_full_event_log, suffixes_full_event_log = PrefixSuffixGainMetric._get_all_prefixes_and_suffixes_of_log(full_event_log)

        # Extract prefixes and suffixes contained in the scarce log
        prefixes_scarce_event_log, suffixes_scarce_event_log = PrefixSuffixGainMetric._get_all_prefixes_and_suffixes_of_log(scarce_event_log)
        prefixes_scarce_event_log_valid = prefixes_scarce_event_log.intersection(prefixes_full_event_log)
        suffixes_scarce_event_log_valid = suffixes_scarce_event_log.intersection(suffixes_full_event_log)

        # Extract prefixes and suffixes contained in the augmented log
        prefixes_augmented_event_log, suffixes_augmented_event_log = PrefixSuffixGainMetric._get_all_prefixes_and_suffixes_of_log(augmented_event_log)

        # Extract prefixes and suffixes that are novel, i.e., not already contained in the scarce log, regardless of
        # their validity
        prefixes_augmented_event_log_novel = prefixes_augmented_event_log.difference(prefixes_scarce_event_log)
        suffixes_augmented_event_log_novel = suffixes_augmented_event_log.difference(suffixes_scarce_event_log)

        prefixes_augmented_event_log_valid = prefixes_augmented_event_log.intersection(prefixes_full_event_log)
        suffixes_augmented_event_log_valid = suffixes_augmented_event_log.intersection(suffixes_full_event_log)

        prefixes_augmented_event_log_novel_and_valid = prefixes_augmented_event_log_novel.intersection(prefixes_full_event_log)
        suffixes_augmented_event_log_novel_and_valid = suffixes_augmented_event_log_novel.intersection(suffixes_full_event_log)

        prefixes_augmented_event_log_invalid = prefixes_augmented_event_log.difference(prefixes_full_event_log)
        suffixes_augmented_event_log_invalid = suffixes_augmented_event_log.difference(suffixes_full_event_log)

        # Prefix and Suffix of Scarce
        prefix_recall_scarce = PrefixSuffixGainMetric._recall(
            n_valid_variants=len(prefixes_scarce_event_log_valid),
            n_total_valid_variants=len(prefixes_full_event_log))

        suffix_recall_scarce = PrefixSuffixGainMetric._recall(
            n_valid_variants=len(suffixes_scarce_event_log_valid),
            n_total_valid_variants=len(suffixes_full_event_log))

        prefix_precision_scarce = PrefixSuffixGainMetric._precision(
            n_valid_variants=len(prefixes_scarce_event_log_valid),
            n_total_variants=len(prefixes_scarce_event_log))

        suffix_precision_scarce = PrefixSuffixGainMetric._precision(
            n_valid_variants=len(suffixes_scarce_event_log_valid),
            n_total_variants=len(suffixes_scarce_event_log))

        prefix_f1_scarce = PrefixSuffixGainMetric._calculate_f1_score(precision=prefix_precision_scarce,
                                                                  recall=prefix_recall_scarce)
        suffix_f1_scarce = PrefixSuffixGainMetric._calculate_f1_score(precision=suffix_precision_scarce,
                                                                  recall=suffix_recall_scarce)
        # Prefix and Suffix of Augmented
        prefix_recall_augmented = PrefixSuffixGainMetric._recall(
            n_valid_variants=len(prefixes_augmented_event_log_valid),
            n_total_valid_variants=len(prefixes_full_event_log))

        suffix_recall_augmented = PrefixSuffixGainMetric._recall(
            n_valid_variants=len(suffixes_augmented_event_log_valid),
            n_total_valid_variants=len(suffixes_full_event_log))

        prefix_precision_augmented = PrefixSuffixGainMetric._precision(
            n_valid_variants=len(prefixes_augmented_event_log_valid),
            n_total_variants=len(prefixes_augmented_event_log))

        suffix_precision_augmented = PrefixSuffixGainMetric._precision(
            n_valid_variants=len(suffixes_augmented_event_log_valid),
            n_total_variants=len(suffixes_augmented_event_log))

        prefix_f1_augmented = PrefixSuffixGainMetric._calculate_f1_score(precision=prefix_precision_augmented,
                                                                     recall=prefix_recall_augmented)
        suffix_f1_augmented = PrefixSuffixGainMetric._calculate_f1_score(precision=suffix_precision_augmented,
                                                                     recall=suffix_recall_augmented)

        return {
            'scarce': {
                'prefix_recall': prefix_recall_scarce,
                'prefix_precision': prefix_precision_scarce,
                'prefix_f1_score': prefix_f1_scarce,
                'suffix_recall': suffix_recall_scarce,
                'suffix_precision': suffix_precision_scarce,
                'suffix_f1_score': suffix_f1_scarce
            },
            'augmented': {
                'prefix_recall_gain': prefix_recall_augmented - prefix_recall_scarce,
                'prefix_precision_gain': prefix_precision_augmented - prefix_precision_scarce,
                'prefix_f1_score_gain': prefix_f1_augmented - prefix_f1_scarce,
                'suffix_recall_gain': suffix_recall_augmented - suffix_recall_scarce,
                'suffix_precision_gain': suffix_precision_augmented - suffix_precision_scarce,
                'suffix_f1_score_gain': suffix_f1_augmented - suffix_f1_scarce
            }
        }

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'PrefixSuffixGainMetric'
