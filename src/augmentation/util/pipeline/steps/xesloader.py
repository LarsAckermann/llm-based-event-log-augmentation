import pm4py
import os

from ..contracts import PipelineContext, Step


class XESLoader(Step):
    requires = set()
    produces = {"field:event_log"}

    def __init__(self, file_path):
        self.file_path = file_path

    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)
        file_path = self.file_path
        if len(file_path) == 0 or os.path.exists(file_path) is not True:
            raise NotImplementedError(f'Invalid filepath: {file_path}')
        context.event_log = pm4py.read_xes(file_path)
        return context
