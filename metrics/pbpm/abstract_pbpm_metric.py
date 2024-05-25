import pandas as pd
from abc import abstractmethod

from metrics.data.abstract_metric import AbstractMetric


class AbstractPBPMMetric(AbstractMetric):
    """
    Abstract base class for predictive business process monitoring.
    """

    @staticmethod
    @abstractmethod
    def calculate(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> float:
        """
        Calculate the metric based on the provided ground truth file and the predictions

        Parameters:
            ground_truths (pd.DataFrame): The ground truth data with the correct predictions.
            predictions (pd.DataFrame): The predictions made by a prediction model.

        Returns:
            float: The calculated metric.
        """
        pass
