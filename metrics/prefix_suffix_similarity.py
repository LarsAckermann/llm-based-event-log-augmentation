import typing
import pandas as pd
import numpy as np

from metrics.data_metric import BaseDataMetric


class PrefixSuffixMetric(BaseDataMetric):

    @staticmethod
    def _remove_duplicates(variants: typing.List[typing.List[str]]) -> typing.List[typing.List[str]]:
        seen = set()
        unique_list_of_lists = []

        for sublist in variants:
            sublist_tuple = tuple(sublist)
            if sublist_tuple not in seen:
                seen.add(sublist_tuple)
                unique_list_of_lists.append(sublist)

        return unique_list_of_lists

    @staticmethod
    def _get_all_prefixes_and_suffixes_of_trace(trace: typing.List[str]) -> typing.Tuple[
        typing.List[typing.List[str]], typing.List[typing.List[str]]]:
        def get_prefixes(string):
            return [string[:i] for i in range(1, len(string))]

        def get_suffixes(string):
            return [string[i:] for i in range(1, len(string))]

        return get_prefixes(trace), get_suffixes(trace)

    @staticmethod
    def _get_all_prefixes_and_suffixes_of_log(event_log: pd.DataFrame) -> typing.Tuple[
        typing.List[typing.List[str]], typing.List[typing.List[str]]]:
        all_prefixes = []
        all_suffixes = []
        for case_id, trace in event_log.groupby('case:concept:name'):
            trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
            prefixes, suffixes = PrefixSuffixMetric._get_all_prefixes_and_suffixes_of_trace(trace_as_list)
            all_prefixes.extend(prefixes)
            all_suffixes.extend(suffixes)

        return PrefixSuffixMetric._remove_duplicates(all_prefixes), PrefixSuffixMetric._remove_duplicates(all_suffixes)

    @staticmethod
    def _calculate_score(event_log: pd.DataFrame, all_prefixes: typing.List[typing.List[str]],
                        all_suffixes: typing.List[typing.List[str]]):

        trace_prefix_scores = []
        trace_suffix_scores = []
        for case_id, trace in event_log.groupby('case:concept:name'):
            trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
            prefixes_trace, suffixes_trace = PrefixSuffixMetric._get_all_prefixes_and_suffixes_of_trace(trace_as_list)

            prefix_scores = []
            for prefix in prefixes_trace:
                if prefix in all_prefixes:
                    prefix_scores.append(1)
                else:
                    prefix_scores.append(0)

            suffix_scores = []
            for suffix in suffixes_trace:
                if suffix not in all_suffixes:
                    suffix_scores.append(0)
                else:
                    suffix_scores.append(1)

            trace_prefix_scores.append(np.sum(prefix_scores) / len(prefix_scores))
            trace_suffix_scores.append(np.sum(suffix_scores) / len(suffix_scores))

        return np.mean(trace_prefix_scores), np.mean(trace_suffix_scores)

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> typing.Dict[str, typing.Any]:
        prefixes_full_event_log, suffixes_full_event_log = PrefixSuffixMetric._get_all_prefixes_and_suffixes_of_log(full_event_log)

        prefix_score_scarce, suffix_score_scarce = PrefixSuffixMetric._calculate_score(
            event_log=scarce_event_log,
            all_prefixes=prefixes_full_event_log,
            all_suffixes=suffixes_full_event_log)

        prefix_score_augmented, suffix_score_augmented = PrefixSuffixMetric._calculate_score(
            event_log=augmented_event_log,
            all_prefixes=prefixes_full_event_log,
            all_suffixes=suffixes_full_event_log)

        return {
            'scarce': {
                'prefix_accuracy': prefix_score_scarce,
                'suffix_accuracy': suffix_score_scarce

            },
            'augmented': {
                'prefix_accuracy': prefix_score_augmented,
                'suffix_accuracy': suffix_score_augmented

            }
        }

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'PrefixSuffixMetric'
