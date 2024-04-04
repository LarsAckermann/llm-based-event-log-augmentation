import typing
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


class DurationEvaluation(BaseEvaluationPipelineStep):

    def __init__(self, event_log_full: pd.DataFrame,
                 train_scarcity: pd.DataFrame,
                 train_aug: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str]):
        assert len(train_aug) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(train_aug)} and {len(augmentation_factors)}'

        self.event_log_full = event_log_full
        self.train_scarcity = train_scarcity
        self.train_aug = train_aug
        self.augmentation_factors = augmentation_factors

        # Results
        self.histogram = None
        self.violin = None

    def run(self):
        plot_df = self.create_plot_df(self.train_scarcity, self.train_aug, self.augmentation_factors)
        plot_df.rename(columns={'aug_factor': 'Aug. Factor'}, inplace=True)

        sns.set_theme()
        self.plot_histogram(plot_df)
        self.plot_violin(plot_df)

    def print_to_console(self):
        report = '\n########################################\n DURATION EVALUATION ' \
                 '\n########################################\n'
        report = report + 'No console output available. Please have a look into the generated plots.'
        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        visualizer.export(self.histogram, result_dir, 'directly_follow_duration_evaluation_histogram')
        visualizer.export(self.violin, result_dir, 'directly_follow_duration_evaluation_violin')

    def plot_histogram(self, plot_df: pd.DataFrame):
        self.histogram = sns.histplot(plot_df, hue='Aug. Factor', x='duration', fill=True, kde=True)
        self.histogram.set_xlabel('Duration in days')
        plt.tight_layout()

    def plot_violin(self, plot_df: pd.DataFrame):
        self.violin = sns.violinplot(plot_df, x='Aug. Factor', y='duration', inner='quart', showextrema=True, palette=['b'])
        self.violin.set_xlabel('Augmentation Factor')
        self.violin.set_xlabel('Duration in days')
        plt.tight_layout()

    def create_plot_df(self, original_event_log: pd.DataFrame,
                       augmented_event_logs: typing.List[pd.DataFrame],
                       augmentation_factors: typing.List[str]) -> pd.DataFrame:
        durations = []
        original_log_trace_durations = self.calculate_trace_durations(original_event_log)
        original_log_trace_durations['aug_factor'] = 1.0
        durations.append(original_log_trace_durations)

        for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
            augmented_log_trace_durations = self.calculate_trace_durations(event_log)
            augmented_log_trace_durations['aug_factor'] = float(aug_factor)
            durations.append(augmented_log_trace_durations)

        return pd.concat(durations)

    @staticmethod
    def calculate_trace_durations(event_log: pd.DataFrame):
        event_log['time:timestamp'] = pd.to_datetime(event_log['time:timestamp'])

        duration_series = event_log.groupby('case:concept:name')['time:timestamp'].apply(
            lambda x: (x.max() - x.min()).total_seconds() / (3600 * 24))

        result_df = pd.DataFrame(duration_series).reset_index()
        result_df.columns = ['case:concept:name', 'duration']

        return result_df

    @staticmethod
    def get_name() -> str:
        return 'TimeFeatureEvaluation'
