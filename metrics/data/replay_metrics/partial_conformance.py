import typing
import pandas as pd
import numpy as np
import pm4py

from metrics.data.data_metric import BaseDataMetric


class DfgDataMetric(BaseDataMetric):
    """
    Data metric based on Directly-Follows Graph (DFG).
    """

    @staticmethod
    def _get_options(dfg: typing.List[typing.Tuple[str, str]], activity: str) -> typing.List[str]:
        """
        Get the valid next activities for a given activity in the DFG.

        Parameters:
            dfg (List[Tuple[str, str]]): The directly-follows graph.
            activity (str): The current activity.

        Returns:
            List[str]: List of valid next activities.
        """
        return [edge[1] for edge in dfg if edge[0] == activity]

    @staticmethod
    def _replay_trace_on_dfg(dfg: typing.List[typing.Tuple[str, str]], trace: typing.List[str]) -> float:
        """
        Replay a trace on the DFG and calculate a score.

        Parameters:
            dfg (List[Tuple[str, str]]): The directly-follows graph.
            trace (List[str]): The trace to be replayed.

        Returns:
            float: The score for the trace.
        """
        viable_options = []
        score = 0
        for i, event in enumerate(trace):
            if i == 0:
                viable_options = DfgDataMetric._get_options(dfg=dfg, activity=event)
            else:
                if event in viable_options:
                    viable_options = DfgDataMetric._get_options(dfg=dfg, activity=event)
                else:
                    score += 1
                    viable_options = []
        return score

    @staticmethod
    def calculate(full_event_log: pd.DataFrame, scarce_event_log: pd.DataFrame,
                  augmented_event_log: pd.DataFrame) -> typing.Dict[str, typing.Any]:
        """
        Calculate the DFG-based metric for the augmented event log.

        Parameters:
            full_event_log (pd.DataFrame): The full event log.
            scarce_event_log (pd.DataFrame): The scarce event log.
            augmented_event_log (pd.DataFrame): The augmented event log.

        Returns:
            float: The average score for the augmented event log.
        """
        dfg_full, start_activities_full, end_activities_full = pm4py.discover_dfg(full_event_log)

        scores_scarce_log = []
        for case_id, trace in scarce_event_log.groupby('case:concept:name'):
            trace_as_list = trace['concept:name'].tolist()
            scores_scarce_log.append(DfgDataMetric._replay_trace_on_dfg([edge for edge in dfg_full.keys()],
                                                                        trace_as_list))

        scores_augmented_log = []
        for case_id, trace in augmented_event_log.groupby('case:concept:name'):
            trace_as_list = trace['concept:name'].tolist()
            scores_augmented_log.append(DfgDataMetric._replay_trace_on_dfg([edge for edge in dfg_full.keys()],
                                                                           trace_as_list))

        return {
            'scarce': {
                'mean_error': np.mean(scores_scarce_log)
            },
            'augmented': {
                'mean_error': np.mean(scores_augmented_log),
            }
        }

    @staticmethod
    def get_name() -> str:
        """
        Get the name of the metric.

        Returns:
            str: The name of the metric.
        """
        return 'DfgDataMetric'

