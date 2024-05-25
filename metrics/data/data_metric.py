import numpy as np
import pandas as pd
import pm4py
import typing
from abc import ABC, abstractmethod


class BaseDataMetric(ABC):
    """
    Abstract base class for data metrics.
    """

    @staticmethod
    @abstractmethod
    def calculate(full_event_log: pd.DataFrame, scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> float:
        """
        Calculate the metric based on the provided event logs.

        Parameters:
            full_event_log (pd.DataFrame): The full event log.
            scarce_event_log (pd.DataFrame): The scarce event log.
            augmented_event_log (pd.DataFrame): The augmented event log.

        Returns:
            float: The calculated metric.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        pass



