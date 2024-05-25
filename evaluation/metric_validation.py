import typing
import pandas as pd
import numpy as np
import os
import re
import pm4py
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from metrics.core.gain_metric import GainMetric
from metrics.data.abstract_metric import AbstractMetric
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score
#from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score

def get_augmented_files_from_directory(directory: str) -> typing.List[str]:
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    augmented_files = [f for f in files if f.startswith('train_aug')]
    return augmented_files


def extract_augmentation_method_from_file_name(filename: str) -> str:
    """
        Extracts the arbitrary string part from a filename of the form 'train_aug_<arbitrary_string>_1.5.xes'.
        Args:
            filename (str): The filename to extract the arbitrary string part from.
        Returns:
            str: The extracted arbitrary string part.
        """
    pattern = r'train_aug_([^_]+)_\d+\.\d+\.xes'
    match = re.search(pattern, filename)

    if match:
        return match.group(1)
    else:
        raise ValueError(f'Filename {filename} does not match the expected format.')


def extract_augmentation_factor_from_file_name(filename: str) -> float:
    """
        Extracts the augmentation factor from a filename of the form 'train_aug_<aug_method>_<aug_factor>.xes'.
        Args:
            filename (str): The filename to extract the augmentation factor from.
        Returns:
            float: The extracted augmentation factor.
        """
    pattern = r'train_aug_([^_]+)_(\d+\.\d+)\.xes'
    match = re.search(pattern, filename)

    if match:
        return float(match.group(2))
    else:
        raise ValueError(f'Filename {filename} does not match the expected format.')


def evaluate_correlation_gain(event_log_name: str,
                              event_log_dir: str,
                              prompts: typing.List[str],
                              approaches: typing.List[str],
                              data_metric: typing.Type[AbstractDataMetric],
                              pbpm_metric: typing.Type[AbstractPBPMMetric]) -> pd.DataFrame:
    assert 'full_event_log.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                              f'contains no full_event_log.xes file'
    assert 'train_scarce.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                            f'contains no train_scarce.xes file'

    full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))
    scarce_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_scarce.xes'))

    ground_truths = pd.read_csv(os.path.join(event_log_dir, 'true_result.csv'), sep='\t')

    # Get scarce values
    # Evaluate data metric in scarce event log
    scarce_data_score = data_metric.calculate(full_event_log=full_event_log,
                                              event_log=scarce_event_log)

    # Evaluate pbpm metric on scarce event log for each approach
    scarce_dir = os.path.join(event_log_dir, 'scarce')
    scarce_pbpm_scores = {}
    for approach in approaches:
        approach_dir = os.path.join(scarce_dir, approach)
        result_file = os.path.join(approach_dir, 'result.csv')

        assert os.path.isfile(result_file), f'The file {result_file} does not exist'
        predictions = pd.read_csv(result_file, sep='\t')

        scarce_pbpm_scores[approach] = pbpm_metric.calculate(ground_truths=ground_truths,
                                                             predictions=predictions)

    lines = []
    for prompt in prompts:
        runs_for_prompt = os.listdir(os.path.join(event_log_dir, prompt))

        for run_index, run in enumerate(runs_for_prompt):
            run_dir = os.path.join(event_log_dir, prompt, run)

            augmented_files = get_augmented_files_from_directory(run_dir)

            for augmented_file in augmented_files:
                augmented_event_log = pm4py.read_xes(os.path.join(run_dir, augmented_file))
                aug_factor = extract_augmentation_factor_from_file_name(augmented_file)
                aug_method = extract_augmentation_method_from_file_name(augmented_file)

                augmented_data_score = data_metric.calculate(full_event_log=full_event_log,
                                                             event_log=augmented_event_log)

                for approach in approaches:
                    approach_dir = os.path.join(run_dir, approach)
                    result_file = os.path.join(approach_dir, 'result.csv')

                    assert os.path.isfile(result_file), f'The file {result_file} does not exist'

                    predictions = pd.read_csv(result_file, sep='\t')

                    pbpm_score = pbpm_metric.calculate(ground_truths=ground_truths,
                                                       predictions=predictions)

                    data_gain_metric = GainMetric(data_metric)
                    data_gain = data_gain_metric.calculate(new=augmented_data_score, before=scarce_data_score)

                    pbpm_gain_metric = GainMetric(pbpm_metric)
                    pbpm_gain = pbpm_gain_metric.calculate(new=pbpm_score, before=scarce_pbpm_scores[approach])

                    lines.append([
                        event_log_name, prompt, run_index, aug_method, aug_factor, approach, data_gain,
                        pbpm_gain
                    ])

    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'run_index', 'aug_method', 'aug_factor', 'approach',
                                           'data_gain', 'pbpm_gain'])
    # print(plot_df)
    return plot_df


def plot_correlation(plot_df: pd.DataFrame,
                     data_metric: typing.Type[AbstractMetric],
                     pbpm_metric: typing.Type[AbstractMetric]):
    sns.set_theme()
    sns.scatterplot(data=plot_df, x='data_gain', y='pbpm_gain', hue="prompt", style="event_log")

    r, p = pearsonr(x=plot_df['data_gain'].values, y=plot_df['pbpm_gain'].values)
    ax = plt.gca()
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)

    m, b = np.polyfit(plot_df['data_gain'].values, plot_df['pbpm_gain'].values, 1)

    X_plot = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
    plt.plot(X_plot, m * X_plot + b, '-')
    # sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
    sns.move_legend(
        ax, "lower center",
        bbox_to_anchor=(.5, 1), ncol=3, title=None, frameon=False,
    )
    ax.set_xlabel(data_metric.get_name())
    ax.set_ylabel(pbpm_metric.get_name())

    plt.tight_layout()
    plt.show()


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
PROMPTS = ['meta', 'lars', 'eda', 'cot']
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors',
              'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']
metrics_to_check = [PrefixF1Score, SuffixF1Score]

for metric in metrics_to_check:
    df_order = evaluate_correlation_gain(event_log_name='Order_to_Cash_Process',
                                         event_log_dir=r'D:\LLM_Experiments\cot\output\Order_to_Cash_Process',
                                         prompts=PROMPTS, approaches=APPROACHES, data_metric=metric,
                                         pbpm_metric=PBPMF1Score)
    df_form = evaluate_correlation_gain(event_log_name='Form_Process',
                                        event_log_dir=r'D:\LLM_Experiments\cot\output\Form_Process',
                                        prompts=PROMPTS, approaches=APPROACHES, data_metric=metric,
                                        pbpm_metric=PBPMF1Score)

    df_c = pd.concat([df_form, df_order], ignore_index=True)
    plot_correlation(plot_df=df_c, data_metric=GainMetric(PrefixF1Score), pbpm_metric=GainMetric(PBPMF1Score))
    # dfc = df_c[df_c['event_log'] == 'Form_Process']

    # plot_per_approach(dfc)


