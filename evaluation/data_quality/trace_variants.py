import math
import typing

import pandas as pd
import pm4py
import datetime
import seaborn as sns
import matplotlib.pyplot as plt

from utils import event_log_utils


def get_starting_times(event_log: pd.DataFrame):
    event_log_df = event_log.copy()
    event_log_df = event_log_df.sort_values(by=['time:timestamp'])
    event_log_df = event_log_df.groupby('case:concept:name', sort=False)

    starting_times = []
    for case_id, df_group in event_log_df:
        starting_times.append((case_id, df_group.iloc[0]['time:timestamp']))

    df = pd.DataFrame(starting_times, columns=['case:concept:name', 'starting_time'])
    return df


def get_time_window(event_log: pd.DataFrame):
    """
    Get the time window (earliest and latest timestamps) from an event log DataFrame.

    Parameters:
    - event_log (pd.DataFrame): DataFrame representing the event log.

    Returns:
    - Tuple: Tuple containing earliest and latest timestamps.
    """
    assert 'starting_time' in event_log.columns, "Column 'starting_time' not found in the event log."

    event_log = event_log.sort_values(by=['starting_time'])
    earliest_timestamp = event_log.iloc[0]['starting_time']
    latest_timestamp = event_log.iloc[-1]['starting_time']

    return earliest_timestamp, latest_timestamp


def set_subplot_title_and_labels(ax, title: str, y_label: str, x_label: str):
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)


def calculate_interval_duration(first, last, resolution: int = 20):
    difference = last - first
    difference_in_seconds = difference.total_seconds()
    return int(difference_in_seconds / resolution)


def get_development_frequency(event_log: pd.DataFrame, resolution: int = 20):
    starting_times_df = get_starting_times(event_log)
    first_time, last_time = get_time_window(starting_times_df)

    interval_duration = calculate_interval_duration(first_time, last_time, resolution)

    cases_per_interval = []
    current_time = first_time
    time_points = []
    for i in range(0, resolution):
        time_points.append(current_time)

        if i == resolution - 1:
            end_interval = last_time
        else:
            end_interval = current_time + datetime.timedelta(seconds=interval_duration)

        df = starting_times_df[(starting_times_df['starting_time'] >= current_time) & (starting_times_df['starting_time'] < end_interval)]
        cases_per_interval.append(len(df['case:concept:name'].to_list()))
        current_time = end_interval

    time_points.append(last_time)

    return cases_per_interval, time_points


def get_development_trace_variants(event_log: pd.DataFrame, resolution: int = 20):
    starting_times_df = get_starting_times(event_log)
    first_time, last_time = get_time_window(starting_times_df)

    interval_duration = calculate_interval_duration(first_time, last_time, resolution)

    time_points = []
    counts = []
    current_time = first_time
    for i in range(0, resolution):
        time_points.append(current_time)

        if i == resolution - 1:
            end_interval = last_time
        else:
            end_interval = current_time + datetime.timedelta(seconds=interval_duration)

        df = starting_times_df[(starting_times_df['starting_time'] >= first_time) & (starting_times_df['starting_time'] < end_interval)]
        cases = df['case:concept:name'].to_list()
        df = event_log_utils.filter_by_cases(event_log, cases)

        variants = event_log_utils.get_variants(df)
        counts.append(len(variants))
        current_time = end_interval

    time_points.append(last_time)

    return counts, time_points


def plot_frequency(event_logs: typing.List[str], titles: typing.List[str], n_cols: int = 3, resolution: int = 20):
    """
    Plot development frequency based on event logs.

    Parameters:
    - event_logs (List[str]): List of file paths to event logs.
    - titles (List[str]): List of titles for subplots.
    - n_cols (int, optional): Number of columns in the subplot grid. Defaults to 3.
    """
    assert len(event_logs) == len(titles), 'Must be of the same length'
    sns.set_theme()
    n_rows = math.ceil(len(event_logs) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.2, 10))

    for i, file in enumerate(event_logs):
        event_log = pm4py.read_xes(file)
        counts, timepoints = get_development_frequency(event_log, resolution=resolution)
        plot_df = create_plot_df(timepoints, counts, column_names=['Time', 'Frequency'])

        ax = get_subplot_axes(axes, n_rows, n_cols, i)
        set_subplot_title_and_labels(ax, titles[i], 'Number of started Cases', 'Time')
        g = sns.barplot(data=plot_df, x='Time', y='Frequency', ax=ax, color='#4c72b0', saturation=0.7)
        ax.tick_params(labelrotation=90)

    plt.tight_layout()
    plt.show()


def plot_development(event_logs: typing.List[str], titles: typing.List[str], n_cols: int = 3, resolution: int = 20):
    """
    Plot development trace variants based on event logs.

    Parameters:
    - event_logs (List[str]): List of file paths to event logs.
    - titles (List[str]): List of titles for subplots.
    - n_cols (int, optional): Number of columns in the subplot grid. Defaults to 3.
    """
    assert len(event_logs) == len(titles), 'Must be of the same length'
    sns.set_theme()
    n_rows = math.ceil(len(event_logs) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.2, 10))

    for i, file in enumerate(event_logs):
        event_log = pm4py.read_xes(file)
        counts, timepoints = get_development_trace_variants(event_log, resolution=resolution)
        plot_df = create_plot_df(timepoints, counts, column_names=['Time', 'Count'])

        ax = get_subplot_axes(axes, n_rows, n_cols, i)
        set_subplot_title_and_labels(ax, titles[i], 'Number of trace variants', 'Time')
        g = sns.barplot(data=plot_df, x='Time', y='Count', ax=ax, color='#4c72b0', saturation=0.7)
        ax.tick_params(labelrotation=90)

    plt.tight_layout()
    plt.show()


def create_plot_df(timepoints, counts, column_names):
    plot = [[time.strftime("%d/%m/%Y"), count] for time, count in zip(timepoints[:-1], counts)]
    return pd.DataFrame(plot, columns=column_names)


def create_combined_plot_df(timepoints, counts, frequencies):
    plot = [[time.strftime("%d/%m/%Y"), count, frequency] for time, count, frequency in zip(timepoints[:-1], counts,
                                                                                            frequencies)]
    return pd.DataFrame(plot, columns=['Time', 'Count', 'Frequency'])


def get_subplot_axes(axes, n_rows, n_cols, index):
    return axes[index] if n_rows == 1 else axes[index % n_rows][index % n_cols]


def plot_combined(event_logs: typing.List[str], titles: typing.List[str], n_cols: int = 3, resolution: int = 20):
    """
    Plot combined development trace variants and started cases based on event logs.

    Parameters:
    - event_logs (List[str]): List of file paths to event logs.
    - titles (List[str]): List of titles for subplots.
    - n_cols (int, optional): Number of columns in the subplot grid. Defaults to 3.
    """
    assert len(event_logs) == len(titles), 'Must be of the same length'
    sns.set_theme()
    n_rows = math.ceil(len(event_logs) / n_cols)
    plt.figure()
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.2, 10))

    legend_entries = []
    for i, file in enumerate(event_logs):
        event_log = pm4py.read_xes(file)
        counts, timepoints = get_development_trace_variants(event_log, resolution=resolution)
        frequencies, _ = get_development_frequency(event_log, resolution=resolution)
        plot_df = create_combined_plot_df(timepoints, counts, frequencies)

        ax = get_subplot_axes(axes, n_rows, n_cols, i)
        ax.set_title(titles[i], fontsize=18, fontweight='bold')
        ax.set_ylabel('Number of trace variants', fontsize=14)
        ax.set_xlabel('Time', fontsize=14)

        g = sns.barplot(data=plot_df, x='Time', y='Count', ax=ax, width=1.0, color='#4c72b0', label='Trace Variants',
                        bottom=0)
        g.set_ylabel('Number of trace variants', fontsize=14)
        g.set_xlabel('Time', fontsize=14)
        ax2 = ax.twinx()

        l = sns.lineplot(data=plot_df, x='Time', y='Frequency', ax=ax2, color='red', linewidth=2.0,
                         label='Started Cases')
        l.set_ylabel('Started cases', fontsize=14)
        ax.tick_params(labelrotation=90)
        ax2.set_ylim(bottom=0)

        # Combine legends from both plots
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()

        legend_entries.extend(zip(handles1, labels1))
        legend_entries.extend(zip(handles2, labels2))

        ax2.get_legend().remove()

    # Combine legends from all subplots
    final_entries = set(legend_entries)
    final_handles = []
    final_labels = []
    for entry in final_entries:
        if entry[1] not in final_labels:
            final_handles.append(entry[0])
            final_labels.append(entry[1])

    fig.legend(final_handles, final_labels, loc='lower center', bbox_to_anchor=(0.5, 0), ncol=2)

    plt.tight_layout()
    plt.show()



event_log_paths = [
r'D:/Workspace/llm-based-event-log-augmentation/data/real/BPI_Challenge_2012.xes',
r'D:/Workspace/llm-based-event-log-augmentation/data/real/BPI_Challenge_2013_closed_problems.xes',
r'D:/Workspace/llm-based-event-log-augmentation/data/real/BPI_Challenge_2013_incidents.xes',
r'D:/Workspace/llm-based-event-log-augmentation/data/real/BPIC15_1.xes',
r'D:/Workspace/llm-based-event-log-augmentation/data/real/preprocessed.xes',
r'D:/Workspace/llm-based-event-log-augmentation/data/real/preprocessed.xes',
]
event_log_names = [
    'BPIC12',
    'BPIC13c',
    'BPIC13i',
    'BPIC15_1',
    'Helpdesk',
    'Sepsis'
]

plot_development(event_log_paths, event_log_names, resolution=20)
plot_frequency(event_log_paths, event_log_names, resolution=20)
plot_combined(event_log_paths, event_log_names, resolution=20)







