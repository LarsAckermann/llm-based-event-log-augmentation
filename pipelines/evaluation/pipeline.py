import json
import os
import typing

import pm4py
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import math

from evaluation import evaluation
from utils import event_log_utils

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


def get_event_log_characteristics(event_log_df: pd.DataFrame) -> typing.Dict:
    results = {}

    results['Variants'] = len(event_log_utils.get_variants(event_log_df))
    results['AVG_Trace_Length'] = event_log_utils.df_average_trace_length(event_log_df)
    results['Min_Trace_Length'] = event_log_utils.df_min_trace_length(event_log_df)
    results['Max_Trace_Length'] = event_log_utils.df_max_trace_length(event_log_df)
    results['AVG_Time'] = event_log_utils.df_average_case_duration(event_log_df)
    results['Min_Time'] = event_log_utils.df_minimal_case_duration(event_log_df)
    results['Max_Time'] = event_log_utils.df_maximal_case_duration(event_log_df)

    return results


def create_event_log_characteristics_data_frame(data_dict: typing.Dict) -> typing.Tuple[pd.DataFrame, pd.DataFrame]:
    # Convert the dictionary to a DataFrame
    df = pd.DataFrame.from_dict({(i, j): data_dict[i][j]
                                 for i in data_dict.keys()
                                 for j in data_dict[i].keys()},
                                orient='index')
    df.index = pd.MultiIndex.from_tuples(df.index)  # MultiIndex for augmentation factor and characteristic
    df = df.reset_index()
    df.columns = ['Augmentation_Factor', 'Characteristic', 'Value']

    # Since Time deltas cannot be directly plotted as y-values in seaborn, we convert them to a numeric form (total seconds)
    df['Value'] = df.apply(
        lambda row: row['Value'].total_seconds() if isinstance(row['Value'], pd.Timedelta) else row['Value'], axis=1)

    df['Augmentation_Factor'] = df.apply(lambda row: int(row['Augmentation_Factor']) / 10, axis=1)

    # Split the data into separate DataFrames for numeric and timedelta characteristics for separate handling
    numeric_df = df[~df['Characteristic'].str.contains('Time')]
    time_df = df[df['Characteristic'].str.contains('Time')]

    # Convert the timedelta values back to a more readable format (days) for plotting
    time_df['Value'] = time_df['Value'] / (60 * 60 * 24)

    return numeric_df, time_df


def plot_facet_grid_from_dicts(data_dict: typing.Dict):
    # Initialize an empty DataFrame
    df_long = pd.DataFrame()

    # Convert the dictionary into a long format DataFrame manually
    for approach, aug_factors in data_dict.items():
        for aug_factor, history in data_dict[approach].items():
            temp = pd.DataFrame({
                'Approach': approach,
                'Augmentation Factor': aug_factor,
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
    g.fig.suptitle('Training Process Stability Helpdesk')

    plt.show()


def plot_lines_from_dict(data_dict):
    # Initialize an empty DataFrame
    df_long = pd.DataFrame()

    # Convert the dictionary into a long format DataFrame manually
    for key, values in data_dict.items():
        temp_df = pd.DataFrame({
            'Label': key,
            'Value': values,
            'Index': range(len(values))
        })
        df_long = pd.concat([df_long, temp_df], ignore_index=True)

    print(df_long)

    # Plot the line plot using seaborn
    sns.lineplot(data=df_long, x='Index', y='Value', hue='Label')

    # Enhance the plot
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.title('Line Plot from Dictionary')
    plt.legend(title='Label')
    plt.tight_layout()
    plt.show()

def parse_training_history_string(history: str) -> typing.Dict:
    try:
        # Using eval to parse the string into a dictionary
        parsed_dict = eval(history)
        return parsed_dict
    except SyntaxError as e:
        raise Exception(f'Error parsing {history}')


class EvaluationPipeline:

    def __init__(self, result_dir: str, evaluation_dir: str):
        self._result_dir = result_dir
        self._evaluation_dir = evaluation_dir

    def run(self):
        common_files = [d for d in os.listdir(self._result_dir) if os.path.isfile(os.path.join(self._result_dir, d))]
        EvaluationPipeline.check_completeness_of_common_files(common_files)

        augmentation_factors = [d for d in os.listdir(self._result_dir)
                                if os.path.isdir(os.path.join(self._result_dir, d))]
        augmentation_factors.sort()

        assert self.check_completeness(augmentation_factors)

        approaches = [d for d in os.listdir(os.path.join(self._result_dir, '10'))
                      if os.path.isdir(os.path.join(self._result_dir, '10', d))]

        for augmentation_factor in augmentation_factors:
            for approach in approaches:
                EvaluationPipeline.check_completeness_of_approach_specific_files(os.path.join(self._result_dir,
                                                                                              augmentation_factor,
                                                                                              approach))

        # Event log characteristic
        results = {factor: {} for factor in augmentation_factors}
        for augmentation_factor in augmentation_factors:
            train_log_path = os.path.join(self._result_dir, f'train_{augmentation_factor}.xes')
            train_log_df = pm4py.read_xes(train_log_path)

            results[augmentation_factor] = get_event_log_characteristics(train_log_df)

        numeric_df, time_df = create_event_log_characteristics_data_frame(results)
        combined_df = pd.concat([numeric_df, time_df])

        print(numeric_df)
        xticks = [int(x) / 10 for x in augmentation_factors]
        xticks.append(1)
        # Plotting
        sns.set_theme()
        fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(10,5))
        fig.suptitle('Event Log Characteristics by Augmentation Factor')
        axes = axes.flatten()
        # Plot each characteristic
        for i, characteristic in enumerate(combined_df['Characteristic'].unique()):
            sns.lineplot(data=combined_df[combined_df['Characteristic'] == characteristic],
                         x='Augmentation_Factor', y='Value', ax=axes[i], marker='o')
            axes[i].set_title(characteristic.replace('_', ' '))
            max_y_value = 0
            if 'Time' in characteristic:
                axes[i].set_ylabel('Days')
                max_y_value = combined_df[combined_df['Characteristic'] == characteristic]['Value'].max()*1.1
            else:
                axes[i].set_ylabel('Value')
                max_y_value = combined_df[combined_df['Characteristic'] == characteristic]['Value'].max()*1.1

            axes[i].set_xlabel('Augmentation Factor')
            axes[i].set_ylim(bottom=0, top=max_y_value)
            # TODO: Replace by maximal augmentation factor
            axes[i].set_xlim(xmin=1, xmax=1.6)
            axes[i].set_xticks(xticks)

        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.show()

        exit(-1)








        # Trainings process evaluation
        losses = {appr: {factor: [] for factor in augmentation_factors} for appr in approaches}
        for augmentation_factor in augmentation_factors:
            for approach in approaches:
                additional_measurements = os.path.join(self._result_dir, augmentation_factor, approach, ADDITIONAL_MEASUREMENTS)

                with open(additional_measurements) as f:
                    measurements = json.load(f)

                loss_measurements = parse_training_history_string(measurements['training_history'])
                losses[approach][augmentation_factor] = loss_measurements['loss']


        plot_facet_grid_from_dicts(losses)


        print(losses)
        exit(-1)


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
                    lines.append([float(augmentation_factor) / 10, approach, metric, scores[augmentation_factor][approach][metric]])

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
        self.conformance_evaluation()



        # Architectural evaluation

    def conformance_evaluation(self):
        # Load complete preprocessed log
        preprocessed_log = pm4py.read_xes(os.path.join(self._result_dir, 'preprocessed.xes'))
        all_variants = event_log_utils.get_variants(preprocessed_log)
        print(f'Number of trace variants all: ', len(all_variants))


        # Already known trace variant (variants of the base)
        base_train_log = pm4py.read_xes(os.path.join(self._result_dir, 'train_0.xes'))
        base_variants = event_log_utils.get_variants(base_train_log)
        print(f'Number of trace variants in base: ', len(base_variants))


        # Tracevariants new in aug (all variants - base variants)
        aug_train_log = pm4py.read_xes(os.path.join(self._result_dir, 'train_12.xes'))
        aug_variants = event_log_utils.get_variants(aug_train_log)
        print(f'Number of trace variants in aug: ', len(aug_variants))

        novel_variants = aug_variants.difference(base_variants)


        # Intersection of tracevariant news with all (d.h. get valid new variants
        conformant_variants = novel_variants.intersection(all_variants)

        incorrect_variants = novel_variants - conformant_variants

        print('Conformant trace variants: ')
        for t in conformant_variants:
            print(t)

        print('Invalid trace variants:')
        for t in incorrect_variants:
            print(t)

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


p = EvaluationPipeline(r'D:\Workspace\llm-based-event-log-augmentation\data\Helpdesk_first_trial_gpt_4_af_1.2_split_0.05_with_refreshing\exp', r'D:\erg')
p.run()
