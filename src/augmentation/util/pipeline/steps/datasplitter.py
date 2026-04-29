import pandas as pd

from ..contracts import PipelineContext, Step


class DataSplitter(Step):
    requires = {
        "field:event_log",
        "col:event_log:case:concept:name",
        "col:event_log:time:timestamp",
    }
    produces = {"field:split_data"}

    def __init__(
        self,
        training_size: float = 0.8,
        case_id_col: str = "case:concept:name",
        timestamp_col: str = "time:timestamp",
    ):
        if not 0 < training_size < 1:
            raise ValueError("training_size must be between 0 and 1.")
        self.training_size = training_size
        self.case_id_col = case_id_col
        self.timestamp_col = timestamp_col

    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)

        event_log = context.event_log.copy()
        event_log[self.timestamp_col] = pd.to_datetime(event_log[self.timestamp_col])

        # Time-based split by trace start to avoid splitting the same case across train/test.
        case_starts = (
            event_log.groupby(self.case_id_col, as_index=False)[self.timestamp_col]
            .min()
            .sort_values(self.timestamp_col)
        )
        split_index = int(len(case_starts) * self.training_size)
        train_case_ids = set(case_starts.iloc[:split_index][self.case_id_col])

        context.split_data = {
            "train": event_log[event_log[self.case_id_col].isin(train_case_ids)].copy(),
            "test": event_log[~event_log[self.case_id_col].isin(train_case_ids)].copy(),
        }
        return context