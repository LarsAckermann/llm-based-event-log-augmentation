import pandas as pd

from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics import utils


class PrefixF1Score(AbstractDataMetric):
    @staticmethod
    def _calculate_f1_score(precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        else:
            return 2 * ((precision * recall) / (precision + recall))

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        prefix_recall = PrefixRecall.calculate(full_event_log=full_event_log,
                                               event_log=event_log)

        prefix_precision = PrefixPrecision.calculate(full_event_log=full_event_log,
                                                     event_log=event_log)

        prefix_f1 = PrefixF1Score._calculate_f1_score(precision=prefix_precision,
                                                      recall=prefix_recall)

        return prefix_f1

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Prefix F1 Score'


class PrefixPrecision(AbstractDataMetric):
    @staticmethod
    def _precision(n_valid_prefixes: int, n_total_prefixes: int) -> float:
        if n_total_prefixes > 0:
            return n_valid_prefixes / n_total_prefixes
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known and valid prefixes
        prefixes_full_event_log = utils.get_prefixes_of_event_log(full_event_log)

        # Extract prefixes contained in the event log
        prefixes_event_log = utils.get_prefixes_of_event_log(event_log)

        # Determine valid prefixes
        prefixes_event_log_valid = prefixes_event_log.intersection(prefixes_full_event_log)

        # Prefix Precision
        prefix_precision = PrefixPrecision._precision(
            n_valid_prefixes=len(prefixes_event_log_valid),
            n_total_prefixes=len(prefixes_event_log))

        return prefix_precision

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Prefix Precision'


class PrefixRecall(AbstractDataMetric):
    @staticmethod
    def _recall(n_valid_prefixes: int, n_total_valid_prefixes: int) -> float:
        if n_total_valid_prefixes > 0:
            return n_valid_prefixes / n_total_valid_prefixes
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known and valid prefixes
        prefixes_full_event_log = utils.get_prefixes_of_event_log(full_event_log)

        # Extract prefixes contained in the event log
        prefixes_event_log = utils.get_prefixes_of_event_log(event_log)

        # Determine valid prefixes
        prefixes_event_log_valid = prefixes_event_log.intersection(prefixes_full_event_log)

        # Prefix Recall
        prefix_recall = PrefixRecall._recall(
            n_valid_prefixes=len(prefixes_event_log_valid),
            n_total_valid_prefixes=len(prefixes_full_event_log))

        return prefix_recall

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Prefix Recall'
