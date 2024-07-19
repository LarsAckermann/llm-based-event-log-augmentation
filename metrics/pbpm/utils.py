import pandas as pd
from enum import Enum


# TODO May move to own file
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


def create_evaluation_df(ground_truths: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    labels_df = ground_truths[[ID_COLUMN, PredictionTask.NEXT_ACTIVITY.value]]
    labels_df.columns = [ID_COLUMN, TRUE_LABEL_COLUMN]

    predictions_df = predictions[[ID_COLUMN, PredictionTask.NEXT_ACTIVITY.value]]
    predictions_df.columns = [ID_COLUMN, PREDICTED_COLUMN]

    return predictions_df.merge(labels_df, how='inner', on=ID_COLUMN)
