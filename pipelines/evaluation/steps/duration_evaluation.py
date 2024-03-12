import typing

import pandas as pd
import seaborn as sns
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
import matplotlib.pyplot as plt


class DurationEvaluation(BaseEvaluationPipelineStep):

    def run(self, original_event_log: pd.DataFrame,
            augmented_event_logs: typing.List[pd.DataFrame],
            augmentation_factors: typing.List[str]):

        assert len(augmented_event_logs) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(augmented_event_logs)} and {len(augmentation_factors)}'

        plot_df = self.create_plot_df(original_event_log, augmented_event_logs, augmentation_factors)
        plot_df.rename(columns={'aug_factor': 'Aug. Factor'}, inplace=True)

        sns.set_theme()
        self.plot_histogram(plot_df)
        self.plot_violin(plot_df)

    @staticmethod
    def plot_histogram(plot_df: pd.DataFrame):
        ax = sns.histplot(plot_df, hue='Aug. Factor', x='duration', fill=True, kde=True)
        ax.set_xlabel('Duration in days')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_violin(plot_df: pd.DataFrame):
        ax = sns.violinplot(plot_df, x='Aug. Factor', y='duration', inner='quart', showextrema=True, palette=['b'])
        ax.set_xlabel('Augmentation Factor')
        ax.set_xlabel('Duration in days')
        plt.tight_layout()
        plt.show()

    def create_plot_df(self, original_event_log: pd.DataFrame,
                       augmented_event_logs: typing.List[pd.DataFrame],
                       augmentation_factors: typing.List[str]) -> pd.DataFrame:
        durations = []
        original_log_trace_durations = self.calculate_trace_durations(original_event_log)
        original_log_trace_durations['aug_factor'] = 1.0
        durations.append(original_log_trace_durations)

        for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
            augmented_log_trace_durations = self.calculate_trace_durations(event_log)
            augmented_log_trace_durations['aug_factor'] = int(aug_factor) / 10
            durations.append(augmented_log_trace_durations)

        return pd.concat(durations)

    @staticmethod
    def calculate_trace_durations(event_log: pd.DataFrame):
        event_log['time:timestamp'] = pd.to_datetime(event_log['time:timestamp'])

        duration_series = event_log.groupby('case:concept:name')['time:timestamp'].apply(lambda x: (x.max() - x.min()).total_seconds() / (3600*24))

        result_df = pd.DataFrame(duration_series).reset_index()
        result_df.columns = ['case:concept:name', 'duration']

        return result_df

    @staticmethod
    def get_name(self) -> str:
        return 'TimeFeatureEvaluation'
