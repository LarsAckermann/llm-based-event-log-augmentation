import typing
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json

from utils import event_log_utils
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


class EventLogCharacteristicEvaluation(BaseEvaluationPipelineStep):

    def __init__(self, event_log_full: pd.DataFrame,
                 train_scarcity: pd.DataFrame,
                 train_aug: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str]):
        assert len(train_aug) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(train_aug)} ' \
                                                                       f'and {len(augmentation_factors)}'

        self.event_log_full = event_log_full
        self.train_aug = train_aug
        self.train_scarcity = train_scarcity
        self.augmentation_factors = augmentation_factors

        # Results
        self.event_log_characteristics = {}
        self.plot = None

    def run(self):
        aug_factors = ['10']
        aug_factors.extend(self.augmentation_factors)

        event_logs = [self.train_scarcity]
        event_logs.extend(self.train_aug)

        results = {factor: {} for factor in aug_factors}
        for augmentation_factor, train_log_df in zip(aug_factors, event_logs):
            results[augmentation_factor] = self.get_event_log_characteristics(train_log_df)

        numeric_df, time_df = self.create_event_log_characteristics_data_frame(results)
        combined_df = pd.concat([numeric_df, time_df])

        self.event_log_characteristics = results
        self.create_plot(combined_df)

    def print_to_console(self):
        report = '\n########################################\n EVENT LOG CHARACTERISTIC EVALUATION ' \
                 '\n########################################\n'
        for characteristic in self.event_log_characteristics.keys():
            report = report + f'{characteristic}: {self.event_log_characteristics[characteristic]}\n'

        report = report + 'For visualization, please have a look into the generated plots.'
        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        visualizer.export(self.plot, result_dir, 'event_log_characteristics_evaluation')

        with open(os.path.join(result_dir, 'event_log_characteristics_evaluation.json'), 'w', encoding='utf8') as f:
            json.dump(self.event_log_characteristics, f)

    @staticmethod
    def get_event_log_characteristics(event_log_df: pd.DataFrame) -> typing.Dict:
        results = {'Variants': len(event_log_utils.get_variants(event_log_df)),
                   'AVG_Trace_Length': event_log_utils.df_average_trace_length(event_log_df),
                   'Min_Trace_Length': int(event_log_utils.df_min_trace_length(event_log_df)),
                   'Max_Trace_Length': int(event_log_utils.df_max_trace_length(event_log_df)),
                   'AVG_Time': event_log_utils.df_average_case_duration(event_log_df).total_seconds(),
                   'Min_Time': event_log_utils.df_minimal_case_duration(event_log_df).total_seconds(),
                   'Max_Time': event_log_utils.df_maximal_case_duration(event_log_df).total_seconds()}

        return results

    @staticmethod
    def create_event_log_characteristics_data_frame(data_dict: typing.Dict) -> typing.Tuple[pd.DataFrame, pd.DataFrame]:
        # Convert the dictionary to a DataFrame
        df = pd.DataFrame.from_dict({(i, j): data_dict[i][j]
                                     for i in data_dict.keys()
                                     for j in data_dict[i].keys()},
                                    orient='index')
        df.index = pd.MultiIndex.from_tuples(df.index)  # MultiIndex for augmentation factor and characteristic
        df = df.reset_index()
        df.columns = ['Augmentation_Factor', 'Characteristic', 'Value']

        # Since Time deltas cannot be directly plotted as y-values in seaborn,
        # we convert them to a numeric form (total seconds)
        df['Value'] = df.apply(
            lambda row: row['Value'].total_seconds() if isinstance(row['Value'], pd.Timedelta) else row['Value'],
            axis=1)

        df['Augmentation_Factor'] = df.apply(lambda row: float(row['Augmentation_Factor']), axis=1)

        # Split the data into separate DataFrames for numeric and timedelta characteristics for separate handling
        numeric_df = df[~df['Characteristic'].str.contains('Time')]
        time_df = df[df['Characteristic'].str.contains('Time')]

        # Convert the timedelta values back to a more readable format (days) for plotting
        time_df['Value'] = time_df['Value'] / (60 * 60 * 24)

        return numeric_df, time_df

    def create_plot(self, data_df: pd.DataFrame):
        sns.set_theme()

        fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(10, 5), sharex=True)
        axes = axes.flatten()

        xticks = [x for x in data_df['Augmentation_Factor'].unique()]

        # Plot each characteristic
        for i, characteristic in enumerate(data_df['Characteristic'].unique()):
            sns.lineplot(data=data_df[data_df['Characteristic'] == characteristic],
                         x='Augmentation_Factor', y='Value', ax=axes[i], marker='o')
            axes[i].set_title(characteristic.replace('_', ' '))
            max_y_value = 0
            if 'Time' in characteristic:
                axes[i].set_ylabel('Days')
                max_y_value = data_df[data_df['Characteristic'] == characteristic]['Value'].max() * 1.1
            else:
                axes[i].set_ylabel('Value')
                max_y_value = data_df[data_df['Characteristic'] == characteristic]['Value'].max() * 1.1

            axes[i].set_xlabel('Augmentation Factor')
            axes[i].set_ylim(bottom=0, top=max_y_value)
            axes[i].set_xlim(xmin=1 * 0.95, xmax=max(xticks) * 1.05)
            axes[i].set_xticks(xticks)

        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        self.plot = fig

    @staticmethod
    def get_name() -> str:
        return 'EventLogCharacteristicEvaluation'
