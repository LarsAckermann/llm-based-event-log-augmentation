import typing
import pandas as pd
import os
import re

import pm4py
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from metrics.core.gain_metric import GainMetric
from metrics.data.abstract_metric import AbstractMetric
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score, PrefixRecall, PrefixPrecision
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score, SuffixRecall, SuffixPrecision
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.data.trace_variant_metrics.trace_variant_precision import TraceVariantPrecision
from metrics.data.trace_variant_metrics.trace_variant_recall import TraceVariantRecall
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score, PBPMPrecision, PBPMRecall, PBPMAccuracy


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
                     pbpm_metric: typing.Type[AbstractMetric],
                     output_file: str,
                     show: bool = False):
    """
    Plots the correlation between data_gain and pbpm_gain with a regression line.

    Parameters:
    plot_df (pd.DataFrame): DataFrame containing 'data_gain', 'pbpm_gain', 'prompt', and 'event_log'.
    data_metric (typing.Type[AbstractMetric]): Metric class for the x-axis label.
    pbpm_metric (typing.Type[AbstractMetric]): Metric class for the y-axis label.
    """

    plt.figure(figsize=(8, 4))
    sns.set_theme()
    sns.set_context('paper')

    ax = sns.scatterplot(data=plot_df, x='data_gain', y='pbpm_gain', hue='prompt', style='event_log')

    # Calculate Pearson Correlation coefficient
    r, p = pearsonr(x=plot_df['data_gain'].values, y=plot_df['pbpm_gain'].values)
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)

    # Fit and plot regression line using Seaborn's lineplot
    sns.regplot(x='data_gain', y='pbpm_gain', data=plot_df, ax=ax, scatter=False,
                line_kws={"color": "red", "alpha": 0.7, "lw": 2})

    # Customize Legend
    handles, labels = ax.get_legend_handles_labels()
    new_labels = ["Prompt" if lbl == "prompt" else "Event Log" if lbl == "event_log" else lbl for lbl in labels]
    ax.legend(handles=handles, labels=new_labels,
              title=None, loc='center left',
              bbox_to_anchor=(1, 0.5), ncol=1, frameon=False)

    ax.set_xlabel(f'{data_metric.get_name()} (Data)')
    ax.set_ylabel(f'{pbpm_metric.get_name()} (Prediction)')

    plt.tight_layout()

    plt.savefig(output_file, format='pdf', bbox_inches='tight')

    if show:
        plt.show()

    return r, p


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
PROMPTS = ['meta', 'lars', 'eda', 'cot']
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors',
          'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']

MONITORING_METRICS = [PBPMF1Score, PBPMPrecision, PBPMAccuracy, PBPMRecall]
DATA_METRICS = [PrefixF1Score, PrefixRecall, PrefixPrecision, SuffixF1Score, SuffixRecall, SuffixPrecision,
                TraceVariantF1Score, TraceVariantPrecision, TraceVariantRecall]

PLOT_DIRECTORY = r'D:\LLM_Experiments\plots'


def create_directories(plot_dir: str):
    # Create directories
    # All, i.e. no grouping neither by approach nor event log
    all_dir = os.path.join(plot_dir, 'all')
    os.makedirs(all_dir, exist_ok=True)
    for v in ['both', 'form_process', 'order_to_cash']:
        os.makedirs(os.path.join(all_dir, v), exist_ok=True)

    # Grouped by approach
    per_approach_dir = os.path.join(plot_dir, 'per_approach')
    os.makedirs(per_approach_dir, exist_ok=True)
    for v in ['both', 'form_process', 'order_to_cash']:
        os.makedirs(os.path.join(per_approach_dir, v), exist_ok=True)

    ## Grouped by dataset
    # per_dataset_dir = os.path.join(plot_dir, 'per_dataset')
    # os.makedirs(per_dataset_dir, exist_ok=True)


def plot_all_correlations(plot_dir: str,
                          data_metrics: typing.List[typing.Type[AbstractDataMetric]],
                          prediction_metrics: typing.List[typing.Type[AbstractPBPMMetric]]):
    # Create directories
    # All, i.e. no grouping neither by approach nor event log
    all_dir = os.path.join(plot_dir, 'all')
    os.makedirs(all_dir, exist_ok=True)
    for v in ['both', 'form_process', 'order_to_cash_process']:
        os.makedirs(os.path.join(all_dir, v), exist_ok=True)

    correlation_coefficients = []
    for data_metric in data_metrics:
        for prediction_metric in prediction_metrics:
            # Gain Metrics for plotting
            gain_data_metric = GainMetric(data_metric)
            gain_pbpm_metric = GainMetric(prediction_metric)

            # Evaluate Order to Cash Process
            df_order = evaluate_correlation_gain(event_log_name='Order to Cash Process',
                                                 event_log_dir=r'D:\LLM_Experiments\cot\output\Order_to_Cash_Process',
                                                 prompts=PROMPTS,
                                                 approaches=APPROACHES,
                                                 data_metric=data_metric,
                                                 pbpm_metric=prediction_metric)
            # Plots for Order to Cash Process
            r, p = plot_correlation(plot_df=df_order,
                                    data_metric=gain_data_metric,
                                    pbpm_metric=gain_pbpm_metric,
                                    output_file=os.path.join(all_dir, 'order_to_cash_process',
                                                             f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))
            correlation_coefficients.append(['order_to_cash_process', gain_data_metric.get_name(),
                                             gain_pbpm_metric.get_name(), r, p])

            # Evaluate Form Process
            df_form = evaluate_correlation_gain(event_log_name='Form Process',
                                                event_log_dir=r'D:\LLM_Experiments\cot\output\Form_Process',
                                                prompts=PROMPTS,
                                                approaches=APPROACHES,
                                                data_metric=data_metric,
                                                pbpm_metric=prediction_metric)

            # Plots for Form Process
            r, p = plot_correlation(plot_df=df_form,
                             data_metric=gain_data_metric,
                             pbpm_metric=gain_pbpm_metric,
                             output_file=os.path.join(all_dir, 'form_process',
                                                      f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))
            correlation_coefficients.append(['form_process', gain_data_metric.get_name(),
                                             gain_pbpm_metric.get_name(), r, p])

            # Plots for both processes
            both_df = pd.concat([df_form, df_order], ignore_index=True)
            r, p = plot_correlation(plot_df=both_df,
                             data_metric=gain_data_metric,
                             pbpm_metric=gain_pbpm_metric,
                             output_file=os.path.join(all_dir, 'both',
                                                      f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))
            correlation_coefficients.append(['both', gain_data_metric.get_name(),
                                             gain_pbpm_metric.get_name(), r, p])
    return pd.DataFrame(correlation_coefficients, columns=['event_log', 'data_metric', 'prediction_metric', 'r', 'p'])


def style_table(pivoted_df: pd.DataFrame, output_file: str):
    def correlation_color(val):
        if val > 0.8:
            color = 'background-color: darkgreen'
        elif val > 0.5:
            color = 'background-color: lightgreen'
        elif val > 0.2:
            color = 'background-color: yellow'
        elif val > -0.2:
            color = 'background-color: lightyellow'
        elif val > -0.5:
            color = 'background-color: lightcoral'
        elif val > -0.8:
            color = 'background-color: red'
        else:
            color = 'background-color: darkred'
        return color

    styled_df = pivoted_df.style.map(correlation_color)
    styled_df = styled_df.set_table_styles([
        {'selector': 'th', 'props': [('font-family', 'Segoe UI'), ('font-weight', 'bold')]},
        {'selector': 'td', 'props': [('font-family', 'Segoe UI')]},
        {'selector': 'th.index_name', 'props': [('font-family', 'Segoe UI'), ('font-weight', 'bold')]},
        {'selector': 'thead th', 'props': [('font-family', 'Segoe UI'), ('font-weight', 'bold')]},
        {'selector': '.row_heading', 'props': [('font-family', 'Segoe UI')]},
        {'selector': '.index_name', 'props': [('font-family', 'Segoe UI'), ('font-weight', 'bold')]}
    ])

    styled_df.to_html(output_file)


def create_table(result_file: str):
    correlation_coefficients = pd.read_csv(result_file, sep='\t', encoding='utf-8', header=0)

    only_both = correlation_coefficients[correlation_coefficients['event_log'] == 'both']
    pivoted_both_df = only_both.pivot(index='data_metric', columns='prediction_metric', values='r')

    style_table(pivoted_df=pivoted_both_df, output_file=os.path.join(PLOT_DIRECTORY, 'both.html'))

    only_form_process = correlation_coefficients[correlation_coefficients['event_log'] == 'form_process']
    pivoted_form_process_df = only_form_process.pivot(index='data_metric', columns='prediction_metric', values='r')
    style_table(pivoted_df=pivoted_form_process_df, output_file=os.path.join(PLOT_DIRECTORY, 'form_process.html'))

    only_order_to_cash_process = correlation_coefficients[correlation_coefficients['event_log'] == 'order_to_cash_process']
    pivoted_order_to_cash_process_df = only_order_to_cash_process.pivot(index='data_metric', columns='prediction_metric', values='r')
    style_table(pivoted_df=pivoted_order_to_cash_process_df, output_file=os.path.join(PLOT_DIRECTORY, 'order_to_cash_process.html'))


create_table(os.path.join(PLOT_DIRECTORY, 'result.csv'))

#coeff = plot_all_correlations(plot_dir=PLOT_DIRECTORY, data_metrics=DATA_METRICS, prediction_metrics=MONITORING_METRICS)
#print(coeff)
#coeff.to_csv(os.path.join(PLOT_DIRECTORY, 'result.csv'), sep='\t', encoding='utf-8', index=False)

# only_form_process = df_c[df_c['event_log'] == 'Form Process']
# only_order_to_cash_process = df_c[df_c['event_log'] == 'Order to Cash_Process']
