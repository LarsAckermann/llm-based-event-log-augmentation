import typing

import pandas as pd
import pm4py
import os
from metrics.data.data_metric import AbstractDataMetric


def get_scarcity_performance_for_event_log(output_event_log_dir: str,
                                           data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    full_event_log = pm4py.read_xes(os.path.join(output_event_log_dir, 'full_event_log.xes'))
    scarce_event_log = pm4py.read_xes(os.path.join(output_event_log_dir, 'scarce_event_log.xes'))

    lines = []
    for metric in data_metrics:
        lines.append([metric.get_name(), metric.calculate(full_event_log=full_event_log, event_log=scarce_event_log)])
    return pd.DataFrame(lines, columns=['metric', 'value'])


def get_scarcity_scores(data_df: pd.DataFrame) -> typing.Dict[str, typing.Dict[str, float]]:
    aggregated_metrics = {
        'mean': data_df.groupby(['event_log', 'metric'])['value'].mean(),
        'max': data_df.groupby(['event_log', 'metric'])['value'].max(),
        'min': data_df.groupby(['event_log', 'metric'])['value'].min(),
        'std': data_df.groupby(['event_log', 'metric'])['value'].std()
    }

    # Initialize the final nested dictionary
    result = {}

    # Populate the dictionary in the required format
    for stat_name, stat_dict in aggregated_metrics.items():
        for (event_log, metric), value in stat_dict.items():
            if event_log not in result:
                result[event_log] = {}
            if metric not in result[event_log]:
                result[event_log][metric] = {}
            result[event_log][metric][stat_name] = value

    return result

def get_scarcity_performance(output_dir: str, event_logs: typing.List[str],
                             data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    results = []
    for event_log in event_logs:
        results_df = get_scarcity_performance_for_event_log(output_event_log_dir=os.path.join(output_dir, event_log),
                                                            data_metrics=data_metrics)
        results_df['event_log'] = event_log
        results.append(results_df)
    return pd.concat(results, ignore_index=True)
