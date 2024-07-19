import pandas as pd

from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics import utils


class SuffixF1Score(AbstractDataMetric):
    @staticmethod
    def _calculate_f1_score(precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        else:
            return 2 * ((precision * recall) / (precision + recall))

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        suffix_recall = SuffixRecall.calculate(full_event_log=full_event_log,
                                               event_log=event_log)

        suffix_precision = SuffixPrecision.calculate(full_event_log=full_event_log,
                                                     event_log=event_log)

        suffix_f1 = SuffixF1Score._calculate_f1_score(precision=suffix_precision,
                                                      recall=suffix_recall)

        return suffix_f1

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Suffix F1 Score'


class SuffixPrecision(AbstractDataMetric):
    @staticmethod
    def _precision(n_valid_suffixes: int, n_total_suffixes: int) -> float:
        if n_total_suffixes > 0:
            return n_valid_suffixes / n_total_suffixes
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known and valid suffixes
        suffixes_full_event_log = utils.get_suffixes_of_event_log(full_event_log)

        # Extract suffixes contained in the event log
        suffixes_event_log = utils.get_suffixes_of_event_log(event_log)

        # Determine valid suffixes
        suffixes_event_log_valid = suffixes_event_log.intersection(suffixes_full_event_log)

        # Suffix Precision
        suffix_precision = SuffixPrecision._precision(
            n_valid_suffixes=len(suffixes_event_log_valid),
            n_total_suffixes=len(suffixes_event_log))

        return suffix_precision

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Suffix Precision'


class SuffixRecall(AbstractDataMetric):
    @staticmethod
    def _recall(n_valid_suffixes: int, n_total_valid_suffixes: int) -> float:
        if n_total_valid_suffixes > 0:
            return n_valid_suffixes / n_total_valid_suffixes
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known and valid suffixes
        suffixes_full_event_log = utils.get_suffixes_of_event_log(full_event_log)

        # Extract suffixes contained in the event log
        suffixes_event_log = utils.get_suffixes_of_event_log(event_log)

        # Determine valid suffixes
        suffixes_event_log_valid = suffixes_event_log.intersection(suffixes_full_event_log)

        # Suffix Recall
        suffix_recall = SuffixRecall._recall(
            n_valid_suffixes=len(suffixes_event_log_valid),
            n_total_valid_suffixes=len(suffixes_full_event_log))

        return suffix_recall

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Suffix Recall'
