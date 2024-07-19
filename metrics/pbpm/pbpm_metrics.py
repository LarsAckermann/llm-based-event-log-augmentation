import pandas as pd
import typing
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.utils import create_evaluation_df
from sklearn import metrics

TRUE_LABEL_COLUMN = 'true'
PREDICTED_COLUMN = 'pred'


class PBPMF1Score(AbstractPBPMMetric):
    @staticmethod
    def _calculate_f1_score(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
        assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                           f'and {len(y_pred)}'
        assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                          f'but was {average}'
        return metrics.f1_score(y_true, y_pred, average=average, zero_division=0)

    @staticmethod
    def calculate(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> float:
        result_df = create_evaluation_df(ground_truths=ground_truths, predictions=predictions)
        return PBPMF1Score._calculate_f1_score(y_true=result_df[TRUE_LABEL_COLUMN].values,
                                               y_pred=result_df[PREDICTED_COLUMN].values,
                                               average='macro')

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'F1 Score'


class PBPMPrecision(AbstractPBPMMetric):
    @staticmethod
    def _calculate_precision(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
        assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                           f'and {len(y_pred)}'
        assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                          f'but was {average}'
        return metrics.precision_score(y_true, y_pred, average=average, zero_division=0)

    @staticmethod
    def calculate(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> float:
        result_df = create_evaluation_df(ground_truths=ground_truths, predictions=predictions)

        return PBPMPrecision._calculate_precision(y_true=result_df[TRUE_LABEL_COLUMN].values,
                                                  y_pred=result_df[PREDICTED_COLUMN].values,
                                                  average='macro')

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'Precision'


class PBPMAccuracy(AbstractPBPMMetric):
    @staticmethod
    def _calculate_accuracy(y_true: typing.List[str], y_pred: typing.List[str]) -> float:
        assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                           f'and {len(y_pred)}'
        n_correct_predictions = 0
        for label, prediction in zip(y_true, y_pred):
            if label == prediction:
                n_correct_predictions += 1
        return n_correct_predictions / len(y_true)

    @staticmethod
    def calculate(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> float:
        result_df = create_evaluation_df(ground_truths=ground_truths, predictions=predictions)
        return PBPMAccuracy._calculate_accuracy(y_true=result_df[TRUE_LABEL_COLUMN].values,
                                                y_pred=result_df[PREDICTED_COLUMN].values)

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'Accuracy'


class PBPMRecall(AbstractPBPMMetric):
    @staticmethod
    def _calculate_recall(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
        assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                           f'and {len(y_pred)}'
        assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                          f'but was {average}'
        return metrics.recall_score(y_true, y_pred, average=average, zero_division=0)

    @staticmethod
    def calculate(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> float:
        result_df = create_evaluation_df(ground_truths=ground_truths, predictions=predictions)
        return PBPMRecall._calculate_recall(y_true=result_df[TRUE_LABEL_COLUMN].values,
                                            y_pred=result_df[PREDICTED_COLUMN].values,
                                            average='macro')

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'Recall'
