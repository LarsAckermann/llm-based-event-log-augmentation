import typing
import pandas as pd
import os
import pm4py
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
from metrics.pbpm.pbpm_metrics import PBPMF1Score, PBPMPrecision, PBPMAccuracy, PBPMRecall
from utils import file_utils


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

            augmented_files = file_utils.get_augmented_files_from_directory(run_dir)

            for augmented_file in augmented_files:
                augmented_event_log = pm4py.read_xes(os.path.join(run_dir, augmented_file))
                aug_factor = file_utils.extract_augmentation_factor_from_file_name(augmented_file)
                aug_method = file_utils.extract_augmentation_method_from_file_name(augmented_file)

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
    else:
        plt.close()

    return r, p


def plot_correlations_per_approach(plot_df: pd.DataFrame,
                                   data_metric: typing.Type[AbstractMetric],
                                   pbpm_metric: typing.Type[AbstractMetric],
                                   group_by: str,
                                   hue: str,
                                   output_file: str,
                                   show: bool = False):
    assert group_by in ['approach', 'prompt']
    assert hue in ['approach', 'prompt']
    assert group_by != hue

    plt.figure(figsize=(8, 4))
    sns.set_theme()
    sns.set_context('paper')

    # Dictionary to store r and p values
    correlations = {}

    # Calculate Pearson Coefficient and add to subplot
    def annotate_plot(data, **kwargs):
        approach = data[group_by].iloc[0]
        x = data['data_gain']
        y = data['pbpm_gain']
        r, p = pearsonr(x, y)
        ax = plt.gca()
        ax.text(0.05, 0.95, f'Pearson r={r:.2f}', transform=ax.transAxes, va='top')

        if approach not in correlations:
            correlations[approach] = {}
        correlations[approach]['r'] = r
        correlations[approach]['p'] = p

    g = sns.relplot(
        data=plot_df, x="data_gain", y="pbpm_gain",
        col=group_by, hue=hue, style="event_log",
        kind="scatter",
        col_wrap=4
    )

    # Iterate over the FacetGrid and plot a regression line
    g.map_dataframe(sns.regplot, x="data_gain", y="pbpm_gain", scatter=False,
                    line_kws={"color": "red", "alpha": 0.7, "lw": 2})
    g.map_dataframe(annotate_plot)

    # Collect unique handles and labels for custom legend
    handles, labels = [], []
    for ax in g.axes.flat:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    # Remove the automatically created legends
    g._legend.remove()

    # Map original labels to new labels
    label_mapping = {"prompt": "Prompt", "event_log": "Event Log", "approach": "Approach"}
    new_labels = [label_mapping.get(lbl, lbl) for lbl in labels]

    # Add the custom legend
    g.fig.legend(handles=handles, labels=new_labels, title=None, loc='center left', bbox_to_anchor=(1, 0.5), ncol=1,
                 frameon=False)

    g.set_axis_labels(f'{data_metric.get_name()} (Data)', f'{pbpm_metric.get_name()} (Prediction)')

    plt.tight_layout()
    plt.savefig(output_file, format='pdf', bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close()

    return correlations


def plot_all_correlations_per_approach(plot_dir: str,
                                       group_by: str,
                                       hue: str,
                                       data_metrics: typing.List[typing.Type[AbstractDataMetric]],
                                       prediction_metrics: typing.List[typing.Type[AbstractPBPMMetric]]):
    assert group_by in ['approach', 'prompt']
    assert hue in ['approach', 'prompt']
    assert group_by != hue

    # Create directories
    # Grouped by approach
    per_dir = os.path.join(plot_dir, f'per_{group_by}')
    os.makedirs(per_dir, exist_ok=True)
    for v in ['both', 'form_process', 'order_to_cash_process']:
        os.makedirs(os.path.join(per_dir, v), exist_ok=True)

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
            correlations = plot_correlations_per_approach(plot_df=df_order,
                                                          data_metric=gain_data_metric,
                                                          pbpm_metric=gain_pbpm_metric,
                                                          group_by=group_by,
                                                          hue=hue,
                                                          output_file=os.path.join(per_dir,
                                                                                   'order_to_cash_process',
                                                                                   f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))

            for approach in correlations.keys():
                correlation_coefficients.append(['order_to_cash_process',
                                                 approach,
                                                 gain_data_metric.get_name(),
                                                 gain_pbpm_metric.get_name(),
                                                 correlations[approach]['r'],
                                                 correlations[approach]['p']])

            # Evaluate Form Process
            df_form = evaluate_correlation_gain(event_log_name='Form Process',
                                                event_log_dir=r'D:\LLM_Experiments\cot\output\Form_Process',
                                                prompts=PROMPTS,
                                                approaches=APPROACHES,
                                                data_metric=data_metric,
                                                pbpm_metric=prediction_metric)

            # Plots for Form Process
            correlations = plot_correlations_per_approach(plot_df=df_form,
                                                          data_metric=gain_data_metric,
                                                          pbpm_metric=gain_pbpm_metric,
                                                          group_by=group_by,
                                                          hue=hue,
                                                          output_file=os.path.join(per_dir, 'form_process',
                                                                                   f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))
            for approach in correlations.keys():
                correlation_coefficients.append(['form_process',
                                                 approach,
                                                 gain_data_metric.get_name(),
                                                 gain_pbpm_metric.get_name(),
                                                 correlations[approach]['r'],
                                                 correlations[approach]['p']])

            # Plots for both processes
            both_df = pd.concat([df_form, df_order], ignore_index=True)
            correlations = plot_correlations_per_approach(plot_df=both_df,
                                                          data_metric=gain_data_metric,
                                                          pbpm_metric=gain_pbpm_metric,
                                                          group_by=group_by,
                                                          hue=hue,
                                                          output_file=os.path.join(per_dir, 'both',
                                                                                   f'{gain_data_metric.get_name()}_vs_{gain_pbpm_metric.get_name()}.pdf'))
            for approach in correlations.keys():
                correlation_coefficients.append(['both',
                                                 approach,
                                                 gain_data_metric.get_name(),
                                                 gain_pbpm_metric.get_name(),
                                                 correlations[approach]['r'],
                                                 correlations[approach]['p']])
    return pd.DataFrame(correlation_coefficients, columns=['event_log', 'approach', 'data_metric', 'prediction_metric',
                                                           'r', 'p'])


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


def create_grouped_heatmap(grouped_correlations: pd.DataFrame, group_by: str):
    assert group_by in ['approach', 'prompt']
    event_logs = grouped_correlations['event_log'].unique()
    groups = grouped_correlations[group_by].unique()

    num_event_logs = len(event_logs)
    num_groups = len(groups)

    fig, axes = plt.subplots(num_event_logs, num_groups, figsize=(5 * num_groups, 5 * num_event_logs),
                             sharex=True, sharey=True, gridspec_kw={'wspace': 0.2})

    if num_event_logs == 1:
        axes = axes[np.newaxis, :]
    if num_groups == 1:
        axes = axes[:, np.newaxis]

    sns.set_theme()
    cmap = LinearSegmentedColormap.from_list('rg', ["r", "w", "g"], N=256)

    # Create a single color bar axis
    # [left, bottom, width, height]
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])

    for i, event_log in enumerate(event_logs):
        filtered_by_event_log = grouped_correlations[grouped_correlations['event_log'] == event_log]

        for j, group in enumerate(groups):
            group_data = filtered_by_event_log[filtered_by_event_log[group_by] == group]

            data = {
                'data_metric': group_data['data_metric'].values,
                'prediction_metric': group_data['prediction_metric'].values,
                'r': group_data['r'].values
            }

            plot_df = pd.DataFrame(data)
            plot_df_pivot = plot_df.pivot(index='data_metric', columns='prediction_metric', values='r')

            ax = axes[i, j]
            sns.heatmap(plot_df_pivot, annot=True, cmap=cmap, vmin=-1, vmax=1, ax=ax, cbar=(i == 0 and j == 0),
                        cbar_ax=None if (i != 0 or j != 0) else cbar_ax)

            ax.xaxis.tick_top()

            if i == num_event_logs - 1:
                ax.set_xlabel('Prediction Metric')
            else:
                ax.set_xlabel('')

            if j == 0:
                ax.set_ylabel('Data Metric')
                ax.set_ylabel(f'Event Log: {event_log}', rotation=90, labelpad=20)
            else:
                ax.set_ylabel('')

            if i == 0:
                ax.set_title(f'{group_by}: {group}')

    # Adjust space to the right to make room for the colorbar
    plt.subplots_adjust(top=.95, bottom=.05, right=0.9)
    plt.show()


def create_table(result_file: str):
    correlation_coefficients = pd.read_csv(result_file, sep='\t', encoding='utf-8', header=0)

    only_both = correlation_coefficients[correlation_coefficients['event_log'] == 'both']
    pivoted_both_df = only_both.pivot(index='data_metric', columns='prediction_metric', values='r')

    style_table(pivoted_df=pivoted_both_df, output_file=os.path.join(PLOT_DIRECTORY, 'both.html'))

    only_form_process = correlation_coefficients[correlation_coefficients['event_log'] == 'form_process']
    pivoted_form_process_df = only_form_process.pivot(index='data_metric', columns='prediction_metric', values='r')
    style_table(pivoted_df=pivoted_form_process_df, output_file=os.path.join(PLOT_DIRECTORY, 'form_process.html'))

    only_order_to_cash_process = correlation_coefficients[
        correlation_coefficients['event_log'] == 'order_to_cash_process']
    pivoted_order_to_cash_process_df = only_order_to_cash_process.pivot(index='data_metric',
                                                                        columns='prediction_metric', values='r')
    style_table(pivoted_df=pivoted_order_to_cash_process_df,
                output_file=os.path.join(PLOT_DIRECTORY, 'order_to_cash_process.html'))


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
PROMPTS = ['meta', 'lars', 'eda', 'cot']
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors',
              'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']

MONITORING_METRICS = [PBPMF1Score, PBPMPrecision, PBPMAccuracy, PBPMRecall]
DATA_METRICS = [PrefixF1Score, PrefixRecall, PrefixPrecision, SuffixF1Score, SuffixRecall, SuffixPrecision,
                TraceVariantF1Score, TraceVariantPrecision, TraceVariantRecall]

PLOT_DIRECTORY = r'D:\LLM_Experiments\plots'


rf = pd.read_csv(os.path.join(PLOT_DIRECTORY, 'result_per_approach.csv'), sep='\t', encoding='utf-8', header=0)
create_grouped_heatmap(rf, group_by='approach')

rff = pd.read_csv(os.path.join(PLOT_DIRECTORY, 'result_per_prompt.csv'), sep='\t', encoding='utf-8', header=0)
create_grouped_heatmap(rff, group_by='prompt')


# create_table(os.path.join(PLOT_DIRECTORY, 'result.csv'))

#coeff_a = plot_all_correlations_per_approach(plot_dir=PLOT_DIRECTORY, group_by='approach', hue='prompt',
#                                             data_metrics=DATA_METRICS, prediction_metrics=MONITORING_METRICS)
#print(coeff_a)
#coeff_a.to_csv(os.path.join(PLOT_DIRECTORY, 'result_per_approach.csv'), sep='\t', encoding='utf-8', index=False)

#coeff_b = plot_all_correlations_per_approach(plot_dir=PLOT_DIRECTORY, group_by='prompt', hue='approach',
#                                             data_metrics=DATA_METRICS, prediction_metrics=MONITORING_METRICS)
#coeff_b.to_csv(os.path.join(PLOT_DIRECTORY, 'result_per_prompt.csv'), sep='\t', encoding='utf-8', index=False)

# coeff = plot_all_correlations(plot_dir=PLOT_DIRECTORY, data_metrics=DATA_METRICS, prediction_metrics=MONITORING_METRICS)
# print(coeff)
# coeff.to_csv(os.path.join(PLOT_DIRECTORY, 'result.csv'), sep='\t', encoding='utf-8', index=False)

# only_form_process = df_c[df_c['event_log'] == 'Form Process']
# only_order_to_cash_process = df_c[df_c['event_log'] == 'Order to Cash_Process']
