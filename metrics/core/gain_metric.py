import typing

from metrics.data.abstract_metric import AbstractMetric


class GainMetric(AbstractMetric):

    def __init__(self, metric: typing.Type[AbstractMetric]):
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
