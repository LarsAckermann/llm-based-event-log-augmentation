import typing
import os
import pm4py
import pandas as pd
import re
from metrics.data.data_metric import AbstractDataMetric


def extract_hyperparameters_eda(input_string: str) -> typing.Dict[str, typing.Union[float, int]]:
    # Regular expression pattern with named groups to match the desired values
    pattern = r'_(?P<training_size>\d+\.\d+)_eda_aug_(?P<augmentation_factor>\d+\.\d+)_(?P<repetition>\d+)$'

    match = re.search(pattern, input_string)
    if match:
        parameters = match.groupdict()
        # Convert the extracted values to the appropriate types
        parameters['training_size'] = float(parameters['training_size'])
        parameters['augmentation_factor'] = float(parameters['augmentation_factor'])
        parameters['repetition'] = int(parameters['repetition'])
        return parameters
    else:
        raise ValueError(f"Input string does not match the expected format (was {input_string}).")


def collect_eda_performance_for_event_log(output_event_log_dir: str, event_log: str,
                                          data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    full_event_log = pm4py.read_xes(os.path.join(output_event_log_dir, 'full_event_log.xes'))

    lines = []
    runs = [d for d in os.listdir(output_event_log_dir)
            if os.path.isdir(os.path.join(output_event_log_dir, d))]
    if '.jobs' in runs:
        runs.remove('.jobs')

    for run in runs:
        run_dir = os.path.join(output_event_log_dir, run)
        repetitions = os.listdir(run_dir)

        for repetition in repetitions:
            repetition_dir = os.path.join(run_dir, repetition)
            files = [d for d in os.listdir(repetition_dir) if d.startswith('train_aug')]

            if len(files) == 1:
                augmented_event_log = pm4py.read_xes(os.path.join(repetition_dir, files[0]))

                parameters = extract_hyperparameters_eda(repetition)

                for metric in data_metrics:
                    value = metric.calculate(full_event_log=full_event_log,
                                             event_log=augmented_event_log)
                    lines.append([event_log, parameters['training_size'], run, parameters['repetition'],
                                  parameters['augmentation_factor'],
                                  metric.get_name(), value])
            else:
                print(f'WARNING: No training file in {repetitions}')

    return pd.DataFrame(lines, columns=['event_log', 'training_size', 'run', 'repetition', 'augmentation_factor',
                                        'metric', 'value'])


def collect_eda_performance(output_dir: str, event_logs: typing.List[str],
                            data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    results = []
    for event_log in event_logs:
        results.append(
            collect_eda_performance_for_event_log(output_event_log_dir=os.path.join(output_dir, event_log),
                                                  event_log=event_log,
                                                  data_metrics=data_metrics))
    return pd.concat(results, ignore_index=True)


def get_baseline_values(data_df: pd.DataFrame):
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


def get_eda_performance(output_dir: str, event_logs: typing.List[str],
                        data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    data_df = collect_eda_performance(output_dir=output_dir, event_logs=event_logs, data_metrics=data_metrics)

    return data_df
