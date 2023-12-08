from abc import ABC

import pandas as pd
from pm4py.objects.log.obj import EventLog, Trace
from utils import event_log_utils as elu
from datetime import timedelta
import typing
import dataclasses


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


@dataclasses.dataclass
class SampleResult:
    id: str
    pred_next_act: typing.Optional[any]
    pred_next_role: typing.Optional[any]
    pred_next_time: typing.Optional[any]
    pred_suffix: typing.Optional[typing.List[any]]
    pred_remaining_time: typing.Optional[any]


class BaseGroundTruthFileCreator(ABC):
    def create_ground_truth_file(self, prefix_log: EventLog, suffix_log: EventLog) -> pd.DataFrame:
        raise NotImplementedError()


class SimpleGroundTruthFileCreator(BaseGroundTruthFileCreator):
    SECONDS = 'seconds'
    MINUTES = 'minutes'
    HOURS = 'hours'
    DAYS = 'days'

    def __init__(self, prediction_targets: typing.List[str], time_unit: str = DAYS):
        super().__init__()
        valid_time_units = {self.SECONDS, self.MINUTES, self.HOURS, self.DAYS}
        assert time_unit in valid_time_units, f"Invalid time_unit: {time_unit}. " \
                                              f"Use {', '.join(map(repr, valid_time_units))}."

        self.prediction_targets = prediction_targets
        self.time_unit = time_unit

    def _convert_time(self, time_difference: timedelta) -> float:
        if self.time_unit == self.SECONDS:
            return time_difference.total_seconds()
        elif self.time_unit == self.MINUTES:
            return time_difference.total_seconds() / 60
        elif self.time_unit == self.HOURS:
            return time_difference.total_seconds() / 3600
        elif self.time_unit == self.DAYS:
            return time_difference.total_seconds() / 86400
        else:
            raise ValueError(f"Invalid time_unit: {self.time_unit}. "
                             f"Use {', '.join(map(repr, {self.SECONDS, self.MINUTES, self.HOURS, self.DAYS}))}.")

    def get_next_activity_result(self, suffix: Trace) -> typing.Optional[str]:
        assert len(suffix) > 0, "Suffix trace is empty"
        return suffix[0]['concept:name'] if 'next_activity' in self.prediction_targets else None

    def get_next_role_result(self, suffix: Trace) -> typing.Optional[str]:
        assert len(suffix) > 0, "Suffix trace is empty"
        try:
            return suffix[0]['org:resource'] if 'role_prediction' in self.prediction_targets else None
        except KeyError:
            return None

    def get_remaining_time_result(self, suffix: Trace, prefix: Trace) -> typing.Optional[float]:
        assert len(suffix) > 0, "Suffix trace is empty"
        assert len(prefix) > 0, "Prefix trace is empty"
        if 'remaining_time_prediction' in self.prediction_targets:
            return self._convert_time(suffix[-1]['time:timestamp'] - prefix[-1]['time:timestamp'])
        else:
            return None

    def get_next_timestamp_result(self, suffix: Trace, prefix: Trace) -> typing.Optional[float]:
        assert len(suffix) > 0, "Suffix trace is empty"
        assert len(prefix) > 0, "Prefix trace is empty"
        if 'next_timestamp_prediction' in self.prediction_targets:
            return self._convert_time(suffix[0]['time:timestamp'] - prefix[-1]['time:timestamp'])
        else:
            return None

    def get_suffix_result(self, suffix: Trace) -> typing.Optional[typing.List[str]]:
        assert len(suffix) > 0, "Suffix trace is empty"
        return [event['concept:name'] for event in suffix] if 'suffix_prediction' in self.prediction_targets else None

    def create_ground_truth_file(self, prefix_log: EventLog, suffix_log: EventLog) -> pd.DataFrame:
        pref_case_ids = elu.get_case_ids(prefix_log)
        suf_case_ids = elu.get_case_ids(suffix_log)

        assert pref_case_ids == suf_case_ids, "Mismatched case IDs between prefix and suffix logs."

        ground_truth_results = []
        for prefix_trace, suffix_trace in zip(prefix_log, suffix_log):
            assert prefix_trace.attributes['concept:name'] == suffix_trace.attributes['concept:name'], \
                f"Mismatched case ids between prefix and suffix trace (prefix: " \
                f"{prefix_trace.attributes['concept:name']}, suffix: {suffix_trace.attributes['concept:name']})."

            case_id = prefix_trace.attributes['concept:name']
            next_activity = self.get_next_activity_result(suffix_trace)
            next_role = self.get_next_role_result(suffix_trace)
            suffix = self.get_suffix_result(suffix_trace)
            remaining_time = self.get_remaining_time_result(suffix_trace, prefix_trace)
            next_time = self.get_next_timestamp_result(suffix_trace, prefix_trace)

            ground_truth_results.append(SampleResult(case_id, next_activity, next_role, next_time,
                                                     suffix, remaining_time))

        return pd.DataFrame(ground_truth_results)
