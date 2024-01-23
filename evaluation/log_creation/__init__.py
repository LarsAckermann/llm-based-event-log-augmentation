import abc
from pm4py.objects.log.obj import EventLog
from evaluation.log_creation.context import ProcessInformation


class AbstractProcessor(abc.ABC):
    def __init__(self, event_log: EventLog, facts: ProcessInformation):
        self._event_log = event_log.__deepcopy__()
        self._role_mapping = facts.role_mapping
        self._activity_role_mapping = facts.activity_role_mapping
        self._durations = facts.activity_durations
        self._specific_timestamp_processor = facts.timestamp_correction

    def add_missing_event_attributes(self) -> EventLog:
        raise NotImplementedError()

    def remove_unnecessary_events(self) -> EventLog:
        raise NotImplementedError()

    def process_resources(self) -> EventLog:
        raise NotImplementedError()

    def process_timestamps(self) -> EventLog:
        raise NotImplementedError()

    def run(self) -> EventLog:
        raise NotImplementedError()
