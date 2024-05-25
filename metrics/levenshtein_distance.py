import typing
import numpy as np
import pandas as pd

from utils import event_log_utils
from metrics.data.data_metric import BaseDataMetric


class StringList:
    """
    Resembles the list of activities of an event log case.
    Each activity is encoded by its string name.
    e. g. ['activity A', 'activity B']

    Alternatively a string itself can be represented using this class:
    e. g. 'test' which is stored as ['t', 'e', 's', 't']
    This is used for simple unit testing for damerau levenstein distance
    calculation isntead

    The index method of this list like representation begins with 1:
    [1] will yield first object
    [2] will yield second object
    ...
    [n] will yield n-th object

    Examples to understand usage of this class:
    StringList(('a', 'b'))[1] == 'a'
    StringList('ab')[1] == 'a'
    StringList(('a', 'b'))[2] == 'b'
    StringList('ab')[2] == 'b'
    """

    def __init__(self, input_element: typing.Union[typing.Tuple[str], str]):
        """
        Args:
        data: tuple of strings (e. g. ('A', 'B'))
              or a single string (e. g. 'AB')
        """

        self.data = input_element

    def __getitem__(self, index: int) -> str:
        """
        Get index-th array element.
        """

        return self.data[index - 1]

    def __len__(self) -> int:
        """
        Get number of elements.
        """

        return len(self.data)


class LevenstheinSimilarityMetric(BaseDataMetric):

    @staticmethod
    def _encode_activities(event_log: pd.DataFrame) -> typing.Dict[str, str]:
        return {activity: chr(i) for i, activity in enumerate(event_log['concept:name'].unique())}

    @staticmethod
    def _encode_trace(trace: typing.List[str], encoding: typing.Dict[str, str]) -> str:
        encoded_trace = ''
        for event in trace:
            encoded_trace = encoded_trace + encoding[event]

        return encoded_trace

    @staticmethod
    def _calculate_similarity_metric(reference_traces: typing.List[str], trace: str) -> float:
        values = []
        for reference_trace in reference_traces:
            values.append(LevenstheinSimilarityMetric._damerau_levenshtein_distance(
                reference_trace, trace) / max(len(reference_trace), len(trace)))
        return np.min(values)

    @staticmethod
    def _damerau_levenshtein_distance(str_a: typing.Union[typing.Tuple[str], str],
                                      str_b: typing.Union[typing.Tuple[str], str]) -> np.int32:
        """
        Calculate unrestricted Damerau-Levenshtein distance according to
        algorithm 2 in addendum D.3 in
        "Indexing Methods for Approximate Dictionary Searching: Comparative
        Analysis", Leonid Boytsov,
        ACM Journal of Experimental Algorithmics, Vol. 16, No. 1, Article 1

        Args:
        str_a: first string
        str_b: second string

        Returns:
        Damerau-Levenshtein distance value
        """

        a = StringList(str_a)
        b = StringList(str_b)

        # Create cost matrix
        cost_matrix = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
        cost_matrix[:, 0] = np.arange(len(a) + 1)  # a longer than b penalty
        cost_matrix[0, :] = np.arange(len(b) + 1)  # b longer than a penalty

        unique_elements = set(a.data) | set(b.data)
        cp = {el: 0 for el in unique_elements}

        for i in range(1, len(a) + 1):
            cs = 0
            for j in range(1, len(b) + 1):
                if a[i] == b[j]:
                    cost = 0
                else:
                    cost = 1

                values = [cost_matrix[i - 1, j] + 1,  # deletion
                          cost_matrix[i, j - 1] + 1,  # instertion
                          cost_matrix[i - 1, j - 1] + cost]  # match / mismatch

                if i > 1 and j > 1 and a[i] == b[j - 1] and b[j] == a[i - 1]:
                    # transposition
                    values.append(cost_matrix[i - 2, j - 2] + cost)

                i_ = cp[b[j]]
                j_ = cs
                if i_ > 0 and j_ > 0:
                    values.append(cost_matrix[i_ - 1, j_ - 1] +
                                  (i - i_) + (j - j_) - 1)

                if a[i] == b[j]:
                    cs = j

                cp[a[i]] = i
                cost_matrix[i, j] = min(values)

        return cost_matrix[-1, -1]

    @staticmethod
    def calculate(full_event_log: pd.DataFrame, scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> typing.Dict[str, typing.Any]:
        encoded_activities = LevenstheinSimilarityMetric._encode_activities(full_event_log)
        reference_traces = []
        for variant in event_log_utils.get_variants_as_list(full_event_log):
            reference_traces.append(LevenstheinSimilarityMetric._encode_trace(variant, encoded_activities))

        # Calculate similarity for each trace in the augmented log
        sim_values_scarce = []
        for case_id, trace in scarce_event_log.groupby('case:concept:name'):
            trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
            encoded_trace = LevenstheinSimilarityMetric._encode_trace(trace_as_list, encoded_activities)
            sim = LevenstheinSimilarityMetric._calculate_similarity_metric(
                reference_traces=reference_traces,
                trace=encoded_trace)
            sim_values_scarce.append(sim)

        total_similarity_scarce = np.mean(sim_values_scarce)

        sim_values_aug = []
        for case_id, trace in augmented_event_log.groupby('case:concept:name'):
            trace_as_list = [event['concept:name'] for _, event in trace.iterrows()]
            encoded_trace = LevenstheinSimilarityMetric._encode_trace(trace_as_list, encoded_activities)
            sim = LevenstheinSimilarityMetric._calculate_similarity_metric(
                reference_traces=reference_traces,
                trace=encoded_trace)
            sim_values_aug.append(sim)

        total_similarity_aug = np.mean(sim_values_aug)

        return {
            'scarce': {
                'levenshtein': total_similarity_scarce,

            },
            'augmented': {
                'levenshtein': total_similarity_aug,

            }
        }

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'LevenstheinSimilarityMetric'

