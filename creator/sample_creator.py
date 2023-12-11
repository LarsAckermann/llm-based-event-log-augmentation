from abc import ABC
from pm4py.objects.log.obj import EventLog, Trace

import typing


class TestSampleCreator(ABC):
    def create_samples(self, event_log: EventLog) -> typing.Tuple[EventLog, EventLog]:
        raise NotImplementedError()


class PrefixCreator(TestSampleCreator):
    def __init__(self, min_prefix_length: int):
        super().__init__()
        self.min_prefix_length = min_prefix_length

    def create_samples(self, event_log: EventLog) -> typing.Tuple[EventLog, EventLog]:
        """
        Create prefix and suffix samples from the given event log

        :param event_log: Input event log.
        :return: Tuple of prefix and suffix event logs.
        """
        prefix_log = EventLog()
        suffix_log = EventLog()

        for i, trace in enumerate(event_log):
            if len(trace) >= self.min_prefix_length:
                for j in range(self.min_prefix_length, len(trace)):
                    prefix_trace = Trace(trace[:j], attributes=self.create_trace_attributes(i, j))
                    suffix_trace = Trace(trace[j:], attributes=self.create_trace_attributes(i, j))

                    prefix_log.append(prefix_trace)
                    suffix_log.append(suffix_trace)

        return prefix_log, suffix_log

    @staticmethod
    def create_trace_attributes(case_index: int, prefix_length: int) -> dict:
        """
        Create trace attributes for a prefix or suffix trace.

        :param case_index: Index of the case.
        :param prefix_length: Index of the position.
        :return: Dictionary of trace attributes.
        """
        return {
            'concept:name': f'Case_{case_index}_{prefix_length}',
            'creator': PrefixCreator.get_name()
        }

    @staticmethod
    def get_name() -> str:
        return "PrefixCreator"
