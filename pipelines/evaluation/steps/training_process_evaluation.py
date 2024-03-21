import typing
import pandas as pd
import seaborn as sns
import os
import json
import matplotlib.pyplot as plt

from pipelines.evaluation.steps import get_augmentation_factors, get_approaches
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


ADDITIONAL_MEASUREMENTS = 'additional_measurements.json'


class TrainingProcessEvaluation(BaseEvaluationPipelineStep):

    def __init__(self, result_dir: str):
        self.result_dir = result_dir
        self.plot = None

    def run(self):
        augmentation_factors = get_augmentation_factors(self.result_dir)
        approaches = get_approaches(self.result_dir)

        losses = {appr: {factor: [] for factor in augmentation_factors} for appr in approaches}
        for augmentation_factor in augmentation_factors:
            for approach in approaches:
                additional_measurements = os.path.join(self.result_dir, augmentation_factor, approach,
                                                       ADDITIONAL_MEASUREMENTS)

                with open(additional_measurements) as f:
                    measurements = json.load(f)

                loss_measurements = TrainingProcessEvaluation.parse_training_history_string(measurements['training_history'])
                losses[approach][augmentation_factor] = loss_measurements['loss']

        self.plot = self.plot_facet_grid_from_dicts(losses)

    def print_to_console(self):
        report = '\n########################################\n TRAINING PROCESS EVALUATION ' \
                 '\n########################################\n'
        report = report + 'No console output available. Please have a look into the generated plots.'
        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        visualizer.export(self.plot, result_dir, 'training_process_evaluation')

    @staticmethod
    def plot_facet_grid_from_dicts(data_dict: typing.Dict):
        # Initialize an empty DataFrame
        df_long = pd.DataFrame()

        # Convert the dictionary into a long format DataFrame manually
        for approach, aug_factors in data_dict.items():
            for aug_factor, history in data_dict[approach].items():
                temp = pd.DataFrame({
                    'Approach': approach,
                    'Augmentation Factor': int(aug_factor) / 10,
                    'Loss': history,
                    'Epoch': range(len(history))
                })
                df_long = pd.concat([df_long, temp], ignore_index=True)

        # Create a FacetGrid, mapping each dataset to its own line plot
        sns.set_theme()
        g = sns.FacetGrid(df_long, col='Approach', col_wrap=3, sharex=True, sharey=True, height=3)
        g.map(sns.lineplot, 'Epoch', 'Loss', 'Augmentation Factor')

        # Enhancements for readability
        g.add_legend()
        g.set_axis_labels('Epoch', 'Loss')
        g.fig.subplots_adjust(top=0.9)

        return g

    @staticmethod
    def parse_training_history_string(history: str) -> typing.Dict:
        try:
            # Using eval to parse the string into a dictionary
            parsed_dict = eval(history)
            return parsed_dict
        except SyntaxError as e:
            raise Exception(f'Error parsing {history}')

    @staticmethod
    def get_name() -> str:
        return 'TrainingProcessEvaluation'
