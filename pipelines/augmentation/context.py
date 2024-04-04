import typing

import pandas as pd

from persistence.loader import Loader
from pipelines.augmentation.step import BasePipelineStep

CONTEXTMODIFYING_STEPS = [
    Loader,
]


class PipelineContext:
    _context_storage: typing.Dict

    def __init__(self):
        self._context_storage = dict()
        super().__init__()

    def save_pipeline_result(self, step: BasePipelineStep, result: typing.Any):
        assert step.__class__ not in self._context_storage, """In the current implementation the context can only 
        handle one result per pipeline Step class and the class name must be unique!"""
        if PipelineContext._is_relevant(step.__class__):
            self._context_storage[step.__class__] = result

    def get_full_event_log(self) -> pd.DataFrame:
        self._check_context_validity(step_class=Loader, expected_result_type=pd.DataFrame,
                                     message_if_context_entry_is_missing="""It seems you have missed to integrate a 
                                     loading step in the pipeline that loads the complete event log!""")
        return self._context_storage[Loader]

    def get_unaugmented_scarce_data(self) -> pd.DataFrame:
        pass

    def _check_context_validity(self, step_class: typing.Type[BasePipelineStep], expected_result_type: typing.Type,
                                message_if_context_entry_is_missing: str = None):
        assert step_class in self._context_storage, message_if_context_entry_is_missing
        assert type(self._context_storage[step_class]) is expected_result_type

    @staticmethod
    def _is_relevant(step_class: typing.Type[BasePipelineStep]):
        return step_class in CONTEXTMODIFYING_STEPS
