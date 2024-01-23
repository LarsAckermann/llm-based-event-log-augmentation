from pm4py.objects.log.obj import EventLog

from evaluation.log_creation import AbstractProcessor, ProcessInformation


class PlgProcessor(AbstractProcessor):

    def __init__(self, event_log: EventLog, facts: ProcessInformation):
        super().__init__(event_log, facts)

    def add_missing_event_attributes(self) -> EventLog:
        raise NotImplementedError()

    def remove_unnecessary_events(self) -> EventLog:
        raise NotImplementedError()

    def process_resources(self) -> EventLog:
        raise NotImplementedError()

    def process_timestamps(self) -> EventLog:
        return self._specific_timestamp_processor(self._event_log, self._durations)

    def run(self) -> EventLog:
        return self.process_timestamps()


