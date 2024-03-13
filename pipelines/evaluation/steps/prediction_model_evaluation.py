import typing
import pandas as pd
import seaborn as sns
import os
import json
import matplotlib.pyplot as plt

from evaluation import evaluation
from pipelines.evaluation.steps import get_augmentation_factors, get_approaches
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils.viz import PlotExporter


GROUND_TRUTH_FILE = 'true_result.csv'
RESULT_FILE = 'result.csv'


class PredictionModelEvaluation(BaseEvaluationPipelineStep):

    def __init__(self, result_dir: str):
        self.result_dir = result_dir
        self.plot = None
        self.scores = {}

    def run(self):
        augmentation_factors = get_augmentation_factors(self.result_dir)
        approaches = get_approaches(self.result_dir)

        for augmentation_factor in augmentation_factors:
            aug_dir = os.path.join(self.result_dir, augmentation_factor)
            scores_per_approach = {}
            for approach in approaches:
                approach_dir = os.path.join(aug_dir, approach)
                scores_per_approach[approach] = evaluation.evaluate(
                    labeled_file=os.path.join(self.result_dir, GROUND_TRUTH_FILE),
                    prediction_file=os.path.join(approach_dir, RESULT_FILE))
            self.scores[augmentation_factor] = scores_per_approach

        plot_df = self.create_plot_df(self.scores)
        self.plot = self.create_plot(plot_df)

    def print_to_console(self):
        report = '\n########################################\n PREDICTION MODEL EVALUATION ' \
                 '\n########################################\n'
        report = report + 'No full console output possible. Please have a look into the further generated plots.'
        for aug_factor in self.scores.keys():
            report = report + f'Aug. Factor {aug_factor}: \n'
            for approach in self.scores[aug_factor].keys():
                report = report + f'\t Approach {approach}: \n'
                for metric in self.scores[aug_factor][approach].keys():
                    report = report + f'\t\t {metric}: {self.scores[aug_factor][approach][metric]} \n'
        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        visualizer.export(self.plot, result_dir, 'prediction_model_evaluation')
        with open(os.path.join(result_dir, 'prediction_model_evaluation.json'), 'w', encoding='utf8') as f:
            json.dump(self.scores, f)

    @staticmethod
    def create_plot_df(scores: typing.Dict) -> pd.DataFrame:
        lines = []
        for augmentation_factor in scores.keys():
            for approach in scores[augmentation_factor].keys():
                for metric in scores[augmentation_factor][approach].keys():
                    lines.append([float(augmentation_factor) / 10, approach, metric,
                                  scores[augmentation_factor][approach][metric]])

        return pd.DataFrame(lines, columns=['augmentation_factor', 'approach', 'metric', 'score'])

    @staticmethod
    def create_plot(data_df: pd.DataFrame):
        metrics = data_df['metric'].unique()
        all_approaches = data_df['approach'].unique().tolist()

        color_palette = sns.color_palette(n_colors=len(all_approaches))
        palette = {}
        for color, approach in zip(color_palette, all_approaches):
            palette[approach] = color
        sns.set_theme()

        g = sns.FacetGrid(data_df, col='metric', col_wrap=3)
        g.map_dataframe(sns.scatterplot, x="augmentation_factor", y="score", hue="approach", palette=palette)
        g.map_dataframe(sns.lineplot, x='augmentation_factor', y='score', hue='approach', linewidth=1.0,
                        palette=palette)
        g.add_legend()
        g.set_xlabels('Augmentation Factor', fontsize=14)
        g.set_ylabels('Value', fontsize=14)
        sns.move_legend(g, "upper left", bbox_to_anchor=(.55, .45), title='Approach')

        plt.tight_layout()

        return g

    @staticmethod
    def get_name() -> str:
        return 'PredictionModelEvaluation'
