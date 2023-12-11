import pandas as pd
import dataclasses
import typing
from utils import event_log_utils as elu
from datetime import timedelta
from pm4py.objects.log.obj import EventLog, Trace
from abc import ABC
from enum import Enum


@dataclasses.dataclass
class SampleResult:
    id: str
    pred_next_act: typing.Optional[any]
    pred_next_role: typing.Optional[any]
    pred_next_time: typing.Optional[any]
    pred_suffix: typing.Optional[typing.List[any]]
    pred_remaining_time: typing.Optional[any]


class PredictionTask(Enum):
    ROLE_PREDICTION = 'role_prediction'
    NEXT_ACTIVITY_PREDICTION = 'next_activity'
    SUFFIX_PREDICTION = 'suffix_prediction'
    NEXT_TIMESTAMP_PREDICTION = 'next_timestamp_prediction'
    REMAINING_TIME_PREDICTION = 'remaining_time_prediction'


class TimeUnit(Enum):
    SECONDS = 'seconds'
    MINUTES = 'minutes'
    HOURS = 'hours'
    DAYS = 'days'


class BaseGroundTruthFileCreator(ABC):
    def create_ground_truth_file(self, prefix_log: EventLog, suffix_log: EventLog) -> pd.DataFrame:
        raise NotImplementedError()


class SimpleGroundTruthFileCreator(BaseGroundTruthFileCreator):

    def __init__(self, prediction_targets: typing.List[PredictionTask], time_unit: TimeUnit = TimeUnit.DAYS):
        super().__init__()
        valid_time_units = {TimeUnit.SECONDS, TimeUnit.MINUTES, TimeUnit.HOURS, TimeUnit.DAYS}
        assert time_unit in valid_time_units, f"Invalid time_unit: {time_unit}. " \
                                              f"Use {', '.join(map(repr, valid_time_units))}."

        self.prediction_targets = prediction_targets
        self.time_unit = time_unit

    def _convert_time(self, time_difference: timedelta) -> float:
        if self.time_unit == TimeUnit.SECONDS:
            return time_difference.total_seconds()
        elif self.time_unit == TimeUnit.MINUTES:
            return time_difference.total_seconds() / 60
        elif self.time_unit == TimeUnit.HOURS:
            return time_difference.total_seconds() / 3600
        elif self.time_unit == TimeUnit.DAYS:
            return time_difference.total_seconds() / 86400
        else:
            raise ValueError(f"Invalid time_unit: {self.time_unit}. "
                             f"Use {', '.join(map(repr, {TimeUnit.SECONDS, TimeUnit.MINUTES, TimeUnit.HOURS, TimeUnit.DAYS}))}.")

    def get_next_activity_result(self, suffix: Trace) -> typing.Optional[str]:
        assert len(suffix) > 0, "Suffix trace is empty"
        return suffix[0]['concept:name'] if PredictionTask.NEXT_ACTIVITY_PREDICTION in self.prediction_targets else None

    def get_next_role_result(self, suffix: Trace) -> typing.Optional[str]:
        assert len(suffix) > 0, "Suffix trace is empty"
        try:
            return suffix[0]['org:resource'] if PredictionTask.ROLE_PREDICTION in self.prediction_targets else None
        except KeyError:
            return None

    def get_remaining_time_result(self, suffix: Trace, prefix: Trace) -> typing.Optional[float]:
        assert len(suffix) > 0, "Suffix trace is empty"
        assert len(prefix) > 0, "Prefix trace is empty"
        if PredictionTask.REMAINING_TIME_PREDICTION in self.prediction_targets:
            return self._convert_time(suffix[-1]['time:timestamp'] - prefix[-1]['time:timestamp'])
        else:
            return None

    def get_next_timestamp_result(self, suffix: Trace, prefix: Trace) -> typing.Optional[float]:
        assert len(suffix) > 0, "Suffix trace is empty"
        assert len(prefix) > 0, "Prefix trace is empty"
        if PredictionTask.NEXT_TIMESTAMP_PREDICTION in self.prediction_targets:
            return self._convert_time(suffix[0]['time:timestamp'] - prefix[-1]['time:timestamp'])
        else:
            return None

    def get_suffix_result(self, suffix: Trace) -> typing.Optional[typing.List[str]]:
        assert len(suffix) > 0, "Suffix trace is empty"
        return [event['concept:name'] for event in suffix] if PredictionTask.SUFFIX_PREDICTION in self.prediction_targets else None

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
