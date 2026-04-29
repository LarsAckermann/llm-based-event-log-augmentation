from abc import ABC, abstractmethod


class AbstractMetric(ABC):
    """
    Abstract base class for a metric.
    """

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        pass
