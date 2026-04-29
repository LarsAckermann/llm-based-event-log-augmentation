import os

import pm4py

from ..contracts import PipelineContext, Step


class XESWriter(Step):
    requires = {"field:augmented_data"}
    produces = {"field:output_path"}

    def __init__(self, output_path: str | None = None):
        self.output_path = output_path

    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)
        if self.output_path:
            output_dir = os.path.dirname(self.output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            pm4py.write_xes(context.augmented_data, self.output_path)
        context.output_path = self.output_path
        return context