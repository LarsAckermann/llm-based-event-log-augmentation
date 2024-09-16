import typing
import pandas as pd
import os
import pm4py
import re
from metrics.data.data_metric import AbstractDataMetric


def extract_hyperparameters(input_string: str) -> typing.Dict[str, typing.Union[float, bool]]:
    # Regular expression pattern to match the required parameters
    pattern = r'train_(?P<training_size>[\d.]+)_aug_(?P<augmentation_factor>[\d.]+)_temp_(?P<temperature>[' \
              r'\d.eE+-]+)_hist_(?P<history>(yes|no))'

    # Search the input string for the pattern
    match = re.search(pattern, input_string)

    if match:
        # Extract the matched groups into a dictionary
        parameters = match.groupdict()

        # Convert the extracted string values to appropriate data types
        parameters['training_size'] = float(parameters['training_size'])
        parameters['augmentation_factor'] = float(parameters['augmentation_factor'])
        parameters['temperature'] = float(parameters['temperature'])
        parameters['history'] = parameters['history'] == 'yes'

        return parameters
    else:
        raise ValueError(f"Input string does not match the expected format (was {input_string}).")


def collect_llm_performance_for_event_log_and_llm(output_event_log_dir: str, llm: str,
                                                  data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    full_event_log = pm4py.read_xes(os.path.join(output_event_log_dir, 'full_event_log.xes'))

    output_llm_dir = os.path.join(output_event_log_dir, 'llm', llm)

    hpo_runs = os.listdir(output_llm_dir)
    if '.jobs' in hpo_runs:
        hpo_runs.remove('.jobs')

    lines = []
    for run in hpo_runs:
        hpo_run_dir = os.path.join(output_llm_dir, run)
        trials = [d for d in os.listdir(hpo_run_dir)
                  if os.path.isdir(os.path.join(hpo_run_dir, d))]

        for trial in trials:
            trial_dir = os.path.join(hpo_run_dir, trial)

            files = [d for d in os.listdir(trial_dir) if d.startswith('train_aug')]

            if len(files) == 1:
                try:
                    augmented_event_log = pm4py.read_xes(os.path.join(trial_dir, files[0]))

                    parameters = extract_hyperparameters(trial)

                    for metric in data_metrics:
                        value = metric.calculate(full_event_log=full_event_log,
                                                 event_log=augmented_event_log)
                        lines.append([llm, trial, parameters['training_size'], parameters['augmentation_factor'],
                                      parameters['temperature'], parameters['history'], metric.get_name(), value])
                except:
                    print(f'Cannot read file {files[0]} in {trial}')
            else:
                print(f'WARNING: No training file in {trial}')

    return pd.DataFrame(lines,
                        columns=['llm', 'trial', 'training_size', 'augmentation_factor', 'temperature', 'history',
                                 'metric', 'value'])


def collect_llm_performance_for_event_log(output_event_log_dir: str, event_log: str,
                                          llms: typing.List[str],
                                          data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    results = []
    for llm in llms:
        results_df = collect_llm_performance_for_event_log_and_llm(output_event_log_dir=output_event_log_dir,
                                                                   llm=llm, data_metrics=data_metrics)
        results_df['event_log'] = event_log
        results.append(results_df)

    return pd.concat(results, ignore_index=True)


def collect_llm_performance(output_dir: str, event_logs: typing.List[str], llms: typing.List[str],
                            data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    results = []
    for event_log in event_logs:
        results.append(collect_llm_performance_for_event_log(output_event_log_dir=os.path.join(output_dir, event_log),
                                                             event_log=event_log,
                                                             llms=llms,
                                                             data_metrics=data_metrics))
    return pd.concat(results, ignore_index=True)


def get_llm_scores(data_df: pd.DataFrame):
    aggregated_metrics = {
        'mean': data_df.groupby(['event_log', 'llm', 'metric'])['value'].mean(),
        'max': data_df.groupby(['event_log', 'llm', 'metric'])['value'].max(),
        'min': data_df.groupby(['event_log', 'llm', 'metric'])['value'].min(),
        'std': data_df.groupby(['event_log', 'llm', 'metric'])['value'].std()
    }

    # Initialize the final nested dictionary
    result = {}

    # Populate the dictionary in the required format
    for stat_name, stat_dict in aggregated_metrics.items():
        for (event_log, llm, metric), value in stat_dict.items():
            if event_log not in result:
                result[event_log] = {}
            if llm not in result[event_log]:
                result[event_log][llm] = {}
            if metric not in result[event_log][llm]:
                result[event_log][llm][metric] = {}
            result[event_log][llm][metric][stat_name] = value

    return result


def get_llm_performance(output_dir: str, event_logs: typing.List[str], llms: typing.List[str],
                        data_metrics: typing.List[AbstractDataMetric]) -> pd.DataFrame:
    data_df = collect_llm_performance(output_dir=output_dir, event_logs=event_logs, llms=llms,
                                      data_metrics=data_metrics)

    return data_df
