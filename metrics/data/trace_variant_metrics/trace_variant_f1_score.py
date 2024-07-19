import pandas as pd
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.trace_variant_metrics.trace_variant_precision import TraceVariantPrecision
from metrics.data.trace_variant_metrics.trace_variant_recall import TraceVariantRecall


class TraceVariantF1Score(AbstractDataMetric):
    @staticmethod
    def _calculate_f1_score(precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        else:
            return 2 * ((precision * recall) / (precision + recall))

    @staticmethod
    def calculate(full_event_log: pd.DataFrame,
                  event_log: pd.DataFrame) -> float:
        trace_variant_recall = TraceVariantRecall.calculate(full_event_log=full_event_log,
                                                            event_log=event_log)

        trace_variant_precision = TraceVariantPrecision.calculate(full_event_log=full_event_log,
                                                                  event_log=event_log)

        trace_variant_f1 = TraceVariantF1Score._calculate_f1_score(
            precision=trace_variant_precision,
            recall=trace_variant_recall)

        return trace_variant_f1

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return 'Trace Variant F1 Score'
