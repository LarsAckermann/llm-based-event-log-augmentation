import pandas as pd
import seaborn as sns
import os
from evaluation import evaluation

import matplotlib.pyplot as plt

from pipelines.evaluation.steps import get_augmentation_factors, get_approaches
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep

GROUND_TRUTH_FILE = 'true_result.csv'

RESULT_FILE = 'result.csv'


class PredictionModelEvaluation(BaseEvaluationPipelineStep):

    def run(self, result_dir: str):
        augmentation_factors = get_augmentation_factors(result_dir)
        approaches = get_approaches(result_dir)

        scores = {}
        for augmentation_factor in augmentation_factors:
            aug_dir = os.path.join(result_dir, augmentation_factor)
            scores_per_approach = {}
            for approach in approaches:
                approach_dir = os.path.join(aug_dir, approach)
                scores_per_approach[approach] = evaluation.evaluate(
                    labeled_file=os.path.join(result_dir, GROUND_TRUTH_FILE),
                    prediction_file=os.path.join(approach_dir, RESULT_FILE))
            scores[augmentation_factor] = scores_per_approach

        # create_plot_df
        lines = []
        for augmentation_factor in scores.keys():
            for approach in scores[augmentation_factor].keys():
                for metric in scores[augmentation_factor][approach].keys():
                    lines.append([float(augmentation_factor) / 10, approach, metric,
                                  scores[augmentation_factor][approach][metric]])

        plot_df = pd.DataFrame(lines, columns=['augmentation_factor', 'approach', 'metric', 'score'])

        metrics = plot_df['metric'].unique()
        all_approaches = plot_df['approach'].unique().tolist()

        color_palette = sns.color_palette(n_colors=len(all_approaches))
        palette = {}
        for color, approach in zip(color_palette, all_approaches):
            palette[approach] = color
        sns.set_theme()

        g = sns.FacetGrid(plot_df, col='metric', col_wrap=3)
        g.map_dataframe(sns.scatterplot, x="augmentation_factor", y="score", hue="approach", palette=palette)
        g.map_dataframe(sns.lineplot, x='augmentation_factor', y='score', hue='approach', linewidth=1.0,
                        palette=palette)
        g.add_legend()
        g.set_xlabels('Augmentation Factor', fontsize=14)
        g.set_ylabels('Value', fontsize=14)
        sns.move_legend(g, "upper left", bbox_to_anchor=(.55, .45), title='Approach')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def get_name(self) -> str:
        return 'PredictionModelEvaluation'
