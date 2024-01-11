import os
import typing
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import math

from evaluation import evaluation

COMPLETE_LOG = 'preprocessed.xes'
TEST_LOG = 'test.xes'
TRAIN_LOG = 'train.xes'
TEST_PREFIXES = 'test_pref.xes'
TEST_SUFFIXES = 'test_suf.xes'
GROUND_TRUTH_FILE = 'true_result.csv'

ADDITIONAL_MEASUREMENTS = 'additional_measurements.json'
DETAILED_NEXT_ACTIVITY_PREDICTION = 'detailed_next_activity_results.jsonl'
RESULT_FILE = 'result.csv'
SYSTEM_INFO = 'system_info.json'
TF_CONFIG_FILE = 'tf_config.json'


class EvaluationPipeline:

    def __init__(self, result_dir: str, evaluation_dir: str):
        self._result_dir = result_dir
        self._evaluation_dir = evaluation_dir

    def run(self):
        common_files = [d for d in os.listdir(self._result_dir) if os.path.isfile(os.path.join(self._result_dir, d))]
        EvaluationPipeline.check_completeness_of_common_files(common_files)

        augmentation_factors = [d for d in os.listdir(self._result_dir)
                                if os.path.isdir(os.path.join(self._result_dir, d))]

        assert self.check_completeness(augmentation_factors)

        approaches = [d for d in os.listdir(os.path.join(self._result_dir, '0'))
                      if os.path.isdir(os.path.join(self._result_dir, '0', d))]

        for augmentation_factor in augmentation_factors:
            for approach in approaches:
                EvaluationPipeline.check_completeness_of_approach_specific_files(os.path.join(self._result_dir,
                                                                                              augmentation_factor,
                                                                                              approach))

        # Black box evaluation
        scores = {}
        for augmentation_factor in augmentation_factors:
            aug_dir = os.path.join(self._result_dir, augmentation_factor)
            scores_per_approach = {}
            for approach in approaches:
                approach_dir = os.path.join(aug_dir, approach)
                scores_per_approach[approach] = evaluation.evaluate(
                    labeled_file=os.path.join(self._result_dir, GROUND_TRUTH_FILE),
                    prediction_file=os.path.join(approach_dir, RESULT_FILE))
            scores[augmentation_factor] = scores_per_approach

        # create_plot_df
        lines = []
        for augmentation_factor in scores.keys():
            for approach in scores[augmentation_factor].keys():
                for metric in scores[augmentation_factor][approach].keys():
                    lines.append([float(augmentation_factor), approach, metric, scores[augmentation_factor][approach][metric]])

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
        g.map_dataframe(sns.lineplot, x='augmentation_factor', y='score', hue='approach', linewidth=1.0, palette=palette)
        g.add_legend()
        g.set_xlabels('Augmentation Factor', fontsize=14)
        g.set_ylabels('Value', fontsize=14)
        sns.move_legend(g, "upper left", bbox_to_anchor=(.55, .45), title='Approach')

        plt.tight_layout()
        plt.show()

        # Runtime evaluation

        # Architectural evaluation

    @staticmethod
    def get_subplot_axes(axes, n_rows, n_cols, index):
        row = math.ceil(index / n_cols) - 1
        return axes[index] if n_rows == 1 else axes[row][index % n_cols]


    def check_completeness(self, augmentation_factors: typing.List[str]) -> bool:
        if len(augmentation_factors) < 2:
            print("At least two factors are required for comparison")
            return False

        # Get the list of files for each folder
        approach_lists = [set(os.listdir(os.path.join(self._result_dir, approach))) for approach in augmentation_factors]

        # Check if all file lists are the same
        return all(approach_lists[0] == approach_list for approach_list in approach_lists)

    @staticmethod
    def contains_train_string(file_names: typing.List[str]) -> bool:
        for file in file_names:
            if file.startswith('train_'):
                return True
        return False

    @staticmethod
    def check_completeness_of_common_files(common_files: typing.List[str]):
        assert COMPLETE_LOG in common_files, f'Missing {COMPLETE_LOG} file'
        assert TEST_LOG in common_files, f'Missing {TEST_LOG} file'
        assert TEST_PREFIXES in common_files, f'Missing {TEST_PREFIXES} file'
        assert TEST_SUFFIXES in common_files, f'Missing {TEST_SUFFIXES} file'
        assert GROUND_TRUTH_FILE in common_files, f'Missing {GROUND_TRUTH_FILE} file'

        assert EvaluationPipeline.contains_train_string(common_files), f'Requires at least one train_ file'

    @staticmethod
    def check_completeness_of_approach_specific_files(approach_dir: str):
        approach_files = [d for d in os.listdir(approach_dir) if os.path.isfile(os.path.join(approach_dir, d))]

        assert ADDITIONAL_MEASUREMENTS in approach_files, f'Missing {ADDITIONAL_MEASUREMENTS} file in {approach_dir}'
        #assert DETAILED_NEXT_ACTIVITY_PREDICTION in approach_files, f'Missing {DETAILED_NEXT_ACTIVITY_PREDICTION} file in {approach_dir}'
        assert RESULT_FILE in approach_files, f'Missing {RESULT_FILE} file in {approach_dir}'
        assert SYSTEM_INFO in approach_files, f'Missing {SYSTEM_INFO} file in {approach_dir}'
        assert TF_CONFIG_FILE in approach_files, f'Missing {TF_CONFIG_FILE} file in {approach_dir}'


p = EvaluationPipeline(r'D:\Workspace\llm-based-event-log-augmentation\data\small_exp', r'')
p.run()
