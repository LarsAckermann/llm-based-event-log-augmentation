import typing
import pandas as pd

from enum import Enum
from sklearn import metrics


class PredictionTask(Enum):
    NEXT_ACTIVITY = 'pred_next_act'
    NEXT_ROLE = 'pred_next_role'
    NEXT_TIME = 'pred_next_time'
    SUFFIX = 'pred_suffix'
    REMAINING_TIME = 'pred_remaining_time'


ID_COLUMN = 'id'
TRUE_LABEL_COLUMN = 'true'
PREDICTED_COLUMN = 'pred'
PREFIX_LENGTH_COLUMN = 'prefix_length'


def create_evaluation_df(labeled_file: str, prediction_file: str) -> pd.DataFrame:
    labels_df = pd.read_csv(labeled_file, sep='\t')
    predictions_df = pd.read_csv(prediction_file, sep='\t')

    labels_df = labels_df[[ID_COLUMN, PredictionTask.NEXT_ACTIVITY.value]]
    labels_df.columns = [ID_COLUMN, TRUE_LABEL_COLUMN]

    predictions_df = predictions_df[[ID_COLUMN, PredictionTask.NEXT_ACTIVITY.value]]
    predictions_df.columns = [ID_COLUMN, PREDICTED_COLUMN]

    return predictions_df.merge(labels_df, how='inner', on=ID_COLUMN)


def calculate_accuracy(y_true: typing.List[str], y_pred: typing.List[str]) -> float:
    assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                       f'and {len(y_pred)}'
    n_correct_predictions = 0
    for label, prediction in zip(y_true, y_pred):
        if label == prediction:
            n_correct_predictions += 1
    return n_correct_predictions / len(y_true)


def calculate_recall(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
    assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                       f'and {len(y_pred)}'
    assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                      f'but was {average}'
    return metrics.recall_score(y_true, y_pred, average=average, zero_division=0)


def calculate_precision(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
    assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                       f'and {len(y_pred)}'
    assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                      f'but was {average}'
    return metrics.precision_score(y_true, y_pred, average=average, zero_division=0)


def calculate_f1_score(y_true: typing.List[str], y_pred: typing.List[str], average: str = 'macro') -> float:
    assert len(y_true) == len(y_pred), f'y_true and y_pred must be of same length, but were {len(y_true)} ' \
                                       f'and {len(y_pred)}'
    assert average in ['micro', 'macro', 'weighted'], f'Average can only take the values micro, macro or weighted, ' \
                                                      f'but was {average}'
    return metrics.f1_score(y_true, y_pred, average=average, zero_division=0)


def evaluate(labeled_file: str, prediction_file: str, metrics=None):
    if metrics is None:
        metrics = ['Accuracy', 'F1Score', 'Recall', 'Precision']

    result_df = create_evaluation_df(labeled_file=labeled_file, prediction_file=prediction_file)

    scores = {}
    if 'Accuracy' in metrics:
        scores['accuracy'] = calculate_accuracy(result_df[TRUE_LABEL_COLUMN].values, result_df[PREDICTED_COLUMN].values)
    if 'F1Score' in metrics:
        scores['f1-score-macro'] = calculate_f1_score(result_df[TRUE_LABEL_COLUMN].values, result_df[PREDICTED_COLUMN].values,
                                                      average='macro')
    if 'Recall' in metrics:
        scores['recall-macro'] = calculate_recall(result_df[TRUE_LABEL_COLUMN].values, result_df[PREDICTED_COLUMN].values,
                                                  average='macro')
    if 'Precision' in metrics:
        scores['precision-macro'] = calculate_precision(result_df[TRUE_LABEL_COLUMN].values, result_df[PREDICTED_COLUMN].values,
                                                        average='macro')

    return scores