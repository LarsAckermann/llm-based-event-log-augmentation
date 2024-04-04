import typing
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


class DirectlyFollowDurationEvaluation(BaseEvaluationPipelineStep):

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

        self.plot = None

    def run(self, ):
        plot_df = self.create_plot_df(self.train_scarcity, self.train_aug, self.augmentation_factors)

        sns.set_theme()
        fig, axs = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(8, 12))
        data_df = plot_df[plot_df['aug_factor'] == 1.0][['relation', 'duration']]
        sns.boxplot(data=data_df, x='relation', y='duration', ax=axs[0], palette=['b'])
        axs[0].set_title('Original event log')
        for i, aug_factor in enumerate(self.augmentation_factors):
            data_df = plot_df[plot_df['aug_factor'] == float(aug_factor)][['relation', 'duration']]
            sns.boxplot(data=data_df, x='relation', y='duration', ax=axs[i + 1], palette=['b'])
            axs[i + 1].set_title(aug_factor)
        plt.xlabel('Relation')

        plt.tight_layout()
        self.plot = fig

    def print_to_console(self):
        report = '\n########################################\n DIRECTLY FOLLOW DURATION EVALUATION ' \
                 '\n########################################\n'
        report = report + 'No console output available. Please have a look into the generated plots.'
        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        visualizer.export(self.plot, result_dir, 'directly_follow_duration_evaluation')

    def create_plot_df(self, original_event_log: pd.DataFrame,
                       augmented_event_logs: typing.List[pd.DataFrame],
                       augmentation_factors: typing.List[str]) -> pd.DataFrame:
        directly_follow_durations = []
        relations_df = self.extract_directly_follow_durations(original_event_log)
        relations_df['aug_factor'] = 1.0
        directly_follow_durations.append(relations_df)

        for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
            event_log_relations_df = self.extract_directly_follow_durations(event_log)
            event_log_relations_df['aug_factor'] = float(aug_factor)
            directly_follow_durations.append(event_log_relations_df)

        return pd.concat(directly_follow_durations)

    @staticmethod
    def extract_directly_follow_durations(event_log: pd.DataFrame) -> pd.DataFrame:
        directly_follow_durations = {}
        grouped_df = event_log.groupby('case:concept:name')
        for _, trace in grouped_df:
            for i, (_, event) in enumerate(trace.iterrows()):
                current_activity = event['concept:name']
                current_timestamp = event['time:timestamp']
                if i + 1 < len(trace):
                    next_event = trace.iloc[i + 1]
                    successor_activity = next_event['concept:name']
                    successor_timestamp = next_event['time:timestamp']

                    duration = (successor_timestamp - current_timestamp).total_seconds() / (3600 * 24)

                    relation = f'{current_activity}_{successor_activity}'
                    if relation not in directly_follow_durations.keys():
                        directly_follow_durations[relation] = [duration]
                    else:
                        directly_follow_durations[relation].append(duration)

        flattened = []
        for relation in directly_follow_durations.keys():
            for duration in directly_follow_durations[relation]:
                flattened.append([relation, duration])
        return pd.DataFrame(flattened, columns=['relation', 'duration'])

    @staticmethod
    def get_name() -> str:
        return 'DirectlyFollowDurationEvaluation'
