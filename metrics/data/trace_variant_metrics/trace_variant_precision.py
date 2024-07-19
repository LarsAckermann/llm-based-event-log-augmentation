import pandas as pd
from metrics.data.data_metric import AbstractDataMetric
from utils import event_log_utils


class TraceVariantPrecision(AbstractDataMetric):
    @staticmethod
    def _precision(n_valid_variants: int, n_total_variants: int) -> float:
        if n_total_variants > 0:
            return n_valid_variants / n_total_variants
        return 0.0

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        # All known trace variants about the process
        variants_full_event_log = event_log_utils.get_variants(full_event_log)

        # Trace variants that should be found to compensate the lack of data
        variants_event_log = event_log_utils.get_variants(event_log)

        # Extract trace variants novel trace variants
        variants_event_log_valid = variants_event_log.intersection(variants_full_event_log)

        trace_variant_precision = TraceVariantPrecision._precision(
            n_valid_variants=len(variants_event_log_valid),
            n_total_variants=len(variants_event_log))

        return trace_variant_precision

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Trace Variant Precision'
