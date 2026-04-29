import pandas as pd
from ..contracts import PipelineContext, Step


class EventPreprocessor(Step):
    requires = {
        "field:event_log",
        "col:event_log:case:concept:name",
        "col:event_log:concept:name",
        "col:event_log:time:timestamp",
    }
    produces = {"field:event_log"}

    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)
        event_data_subset = context.event_log[
            ['case:concept:name', 'concept:name', 'time:timestamp']
        ].copy()
        event_data_subset['time:timestamp'] = pd.to_datetime(
            event_data_subset['time:timestamp'],
            format='%Y-%m-%d %H:%M:%S'
        )
        context.event_log = event_data_subset
        return context