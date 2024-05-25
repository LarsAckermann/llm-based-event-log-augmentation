from metrics.data.data_metric import AbstractDataMetric


class GainMetric:

    def __init__(self, metric: AbstractDataMetric):
        self._metric = metric

    def calculate(self, new: float, before: float) -> float:
        return new - before

    def get_name(self) -> str:
        """
        Get the name of the metric in readable form.

        Returns:
            str: The name of the metric.
        """
        return f'{self._metric.get_name()} Gain'
