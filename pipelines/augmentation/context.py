import typing

import pandas as pd

from persistence.loader import Loader
from pipelines.augmentation.abstract_context import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep
from splitting.split import ScalingSubSplitter, Splitter

CONTEXTMODIFYING_STEPS = [
    Loader,
    ScalingSubSplitter,
    Splitter
]


class PipelineContext(AbstractPipelineContext):
    _context_storage: typing.Dict

    def __init__(self):
        self._context_storage = dict()
        super().__init__()

    def save_pipeline_result(self, step: typing.Any, result: typing.Any):
        assert step.__class__ not in self._context_storage, """In the current implementation the context can only 
        handle one result per pipeline Step class and the class name must be unique!"""
        if PipelineContext._is_relevant(step.__class__):
            self._context_storage[step.__class__] = result

    def get_full_event_log(self) -> pd.DataFrame:
        return self._check_context_validity_and_retrieve(step_class=Loader, expected_result_type=pd.DataFrame,
                                                         message_if_context_entry_is_missing="""It seems you have missed 
                                                         to integrate a loading step in the pipeline that loads the 
                                                         complete event log!""")

    def get_unaugmented_scarce_data(self) -> pd.DataFrame:
        # TODO: Check if ScalingSubSplitter is used. If yes, use the result of this splitter, otherwise use the result of the Split step.
        return self._check_context_validity_and_retrieve(step_class=Splitter,
                                                         expected_result_type=pd.DataFrame,
                                                         message_if_context_entry_is_missing="""It seems you have missed 
                                                               to integrate a Splitter step in the pipeline that 
                                                               basically samples from the training split!""")

        # return self._check_context_validity_and_retrieve(step_class=ScalingSubSplitter, expected_result_type=pd.DataFrame,
        #                                                  message_if_context_entry_is_missing="""It seems you have missed
        #                                                  to integrate a ScalingSubSplitter step in the pipeline that
        #                                                  basically samples from the training split!""")


    def _check_context_validity_and_retrieve(self, step_class: typing.Type[BasePipelineStep],
                                             expected_result_type: typing.Type,
                                             message_if_context_entry_is_missing: str = None):
        assert step_class in self._context_storage, message_if_context_entry_is_missing
        assert type(self._context_storage[step_class]) is expected_result_type
        return self._context_storage[step_class]

    @staticmethod
    def _is_relevant(step_class: typing.Type[BasePipelineStep]):
        return step_class in CONTEXTMODIFYING_STEPS
