import pandas as pd
from metrics.data.data_metric import AbstractDataMetric
from utils import event_log_utils


class TraceVariantRecall(AbstractDataMetric):
    @staticmethod
    def _recall(n_valid_variants: int, n_total_valid_variants: int) -> float:
        if n_total_valid_variants > 0:
            return n_valid_variants / n_total_valid_variants
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known trace variants about the process
        variants_full_event_log = event_log_utils.get_variants(full_event_log)

        variants_event_log = event_log_utils.get_variants(event_log)

        # Extract trace variants novel trace variants
        variants_event_log_valid = variants_event_log.intersection(variants_full_event_log)

        trace_variant_recall = TraceVariantRecall._recall(
            n_valid_variants=len(variants_event_log_valid),
            n_total_valid_variants=len(variants_full_event_log))

        return trace_variant_recall

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Trace Variant Recall'
