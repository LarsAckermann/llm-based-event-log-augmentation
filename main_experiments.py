import argparse
import os
import typing
import pandas as pd
import pm4py
import yaml
import shutil
import seaborn as sns

from creator.groundtruth_creator import PredictionTask, TimeUnit, SimpleGroundTruthFileCreator
from creator.sample_creator import PrefixCreator
from executor.job import Job
from executor.job_executor import JobExecutor
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMAccuracy, PBPMF1Score
from model.approach import Approach
from pathlib import Path
import matplotlib.pyplot as plt

from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from splitting.splitter.time_splitter import TimeSplitter

PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approach_gcn.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


# python -m main_experiments --local --determinism


def get_parser() -> argparse.ArgumentParser:
    """
        Create argument parser and return parser.

        Returns:
        parser
    """

    parser = argparse.ArgumentParser(description='LLM Based Event Log Augmentation - PBPM Evaluation')
    parser.add_argument('--input_dir', type=str, required=False)
    parser.add_argument('--output_dir', type=str, required=False)
    parser.add_argument('--local',
                        action=argparse.BooleanOptionalAction)
    parser.add_argument('--determinism',
                        action=argparse.BooleanOptionalAction)

    return parser


def collect_performance(output_event_log_dir: str,
                        result_dir: str,
                        prediction_metric: AbstractPBPMMetric) -> typing.Dict[str, float]:
    # Extract approaches
    approaches = os.listdir(result_dir)

    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

    scores = {}
    for approach in approaches:
        approach_dir = os.path.join(result_dir, approach)
        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), encoding='utf8', sep='\t')

        scores[approach] = prediction_metric.calculate(ground_truths=true_labels_df,
                                                       predictions=predictions_df)
    return scores


def collect_llm_results(output_event_log_dir: str, prediction_metric: AbstractPBPMMetric):
    common_llm_dir = os.path.join(output_event_log_dir, 'llm')
    available_llms = os.listdir(common_llm_dir)

    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

    lines = []
    for llm in available_llms:
        llm_dir = os.path.join(common_llm_dir, llm)
        hpo_runs = os.listdir(llm_dir)
        if '.jobs' in hpo_runs:
            hpo_runs.remove('.jobs')

        for hpo_run in hpo_runs:
            hpo_run_dir = os.path.join(llm_dir, hpo_run)
            trials = os.listdir(hpo_run_dir)

            for trial in trials:
                trial_dir = os.path.join(hpo_run_dir, trial)

                available_approaches = [d for d in os.listdir(trial_dir)
                                        if os.path.isdir(os.path.join(trial_dir, d))]

                for approach in available_approaches:
                    path_prediction_results = os.path.join(trial_dir, approach, 'result.csv')
                    if os.path.isfile(path_prediction_results):
                        predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')

                        value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                            predictions=predictions_df)
                        lines.append([llm, hpo_run, trial, approach, prediction_metric.get_name(), value])
    results_df = pd.DataFrame(lines, columns=['llm', 'hpo_run', 'trial', 'approach', 'metric', 'value'])
    return results_df


def get_score_for_llm_per_approach(data_df: pd.DataFrame, llm: str):
    llm_data_df = data_df[data_df['llm'] == llm]

    mean_scores = llm_data_df.groupby('approach')[['value']].mean()['value'].to_dict()
    max_scores = llm_data_df.groupby('approach')[['value']].max()['value'].to_dict()
    min_scores = llm_data_df.groupby('approach')[['value']].min()['value'].to_dict()
    std_scores = llm_data_df.groupby('approach')[['value']].std()['value'].to_dict()

    return mean_scores, max_scores, min_scores, std_scores







def create_no_augmented_baseline(full_event_log_path: str,
                                 scarce_event_log_path: str,
                                 output_dir: str,
                                 approaches: typing.List[Approach],
                                 prediction_tasks: typing.List[PredictionTask],
                                 time_unit: TimeUnit = TimeUnit.DAYS,
                                 min_pref_length: int = 2,
                                 test_size: float = 0.3,
                                 determinism: DeterminismMode = None):
    assert 0 <= test_size <= 1, f'test_size must be >= 0 and <=1 but was {test_size}'
    assert os.path.isfile(full_event_log_path), f'The required file {full_event_log_path} does not exist'
    assert os.path.isfile(scarce_event_log_path), f'The required ' \
                                                  f'file {scarce_event_log_path} does not exist'

    # Copy full event log and train_scarce
    shutil.copy(src=full_event_log_path,
                dst=os.path.join(output_dir, 'full_event_log.xes'))
    shutil.copy(src=scarce_event_log_path,
                dst=os.path.join(output_dir, 'scarce_event_log.xes'))

    # Create test data
    full_event_log = pm4py.read_xes(full_event_log_path)

    splitter = TimeSplitter()
    split_result = splitter.split(event_log=full_event_log,
                                  training_size=1 - test_size,
                                  by='first')

    assert len(split_result) == 1, f'Something got wrong during splitting, expected exactly one split ' \
                                   f'result but got {len(split_result)}'

    train_base_log = pm4py.convert_to_dataframe(split_result[0].train_log)
    test_log = pm4py.convert_to_dataframe(split_result[0].test_log)

    train_base_log_path = os.path.join(output_dir, 'train_base.xes')
    pm4py.write_xes(train_base_log, train_base_log_path)

    test_log_path = os.path.join(output_dir, 'test.xes')
    pm4py.write_xes(test_log, test_log_path)

    creator = PrefixCreator(min_pref_length)

    prefix_log, suffix_log = creator.create_samples(pm4py.convert_to_event_log(test_log))

    prefix_log_path = os.path.join(output_dir, 'test_pref.xes')
    pm4py.write_xes(prefix_log, prefix_log_path)

    suffix_log_path = os.path.join(output_dir, 'test_suf.xes')
    pm4py.write_xes(suffix_log, suffix_log_path)

    creator = SimpleGroundTruthFileCreator(prediction_targets=prediction_tasks,
                                           time_unit=time_unit)

    prefix_log = pm4py.read_xes(prefix_log_path)
    suffix_log = pm4py.read_xes(suffix_log_path)

    true_result_df = creator.create_ground_truth_file(prefix_log=pm4py.convert_to_event_log(prefix_log),
                                                      suffix_log=pm4py.convert_to_event_log(suffix_log))

    ground_truth_file_path = os.path.join(output_dir, 'true_result.csv')
    true_result_df.to_csv(ground_truth_file_path, sep='\t', index=False)

    # Dann trainieren
    base_dir = os.path.join(output_dir, 'base')
    os.makedirs(base_dir, exist_ok=True)

    scarce_dir = os.path.join(output_dir, 'scarce')
    os.makedirs(scarce_dir, exist_ok=True)

    jobs = []
    for approach in approaches:
        # Base Job
        base_approach_dir = os.path.join(base_dir, approach.name)
        os.makedirs(base_approach_dir, exist_ok=True)

        jobs.append(Job(
            approach=approach,
            dataset='',
            path_training_file=train_base_log_path,
            path_test_file=prefix_log_path,
            path_complete_log=full_event_log_path,
            job_directory=base_approach_dir,
            metadata={},
            determinism=determinism
        ))

        # Scarce Job
        scarce_approach_dir = os.path.join(scarce_dir, approach.name)
        os.makedirs(scarce_approach_dir, exist_ok=True)

        jobs.append(Job(
            approach=approach,
            dataset='',
            path_training_file=scarce_event_log_path,
            path_test_file=prefix_log_path,
            path_complete_log=full_event_log_path,
            job_directory=scarce_approach_dir,
            metadata={},
            determinism=determinism
        ))

    job_dir = os.path.join(output_dir, '.jobs')
    os.makedirs(job_dir, exist_ok=True)
    executor = JobExecutor(job_dir, jobs, verbose=True)
    executor.run()


def train_augmentations(full_event_log_path: str,
                        run_dir: str,
                        output_dir: str,
                        llm_model: str,
                        test_file_path: str,
                        job_dir: str,
                        approaches: typing.List[Approach],
                        determinism: DeterminismMode = None):
    trials = [d for d in os.listdir(run_dir)
              if os.path.isdir(os.path.join(run_dir, d))]
    print(trials)

    common_llm_dir = os.path.join(output_dir, 'llm')
    os.makedirs(common_llm_dir, exist_ok=True)

    llm_dir = os.path.join(common_llm_dir, llm_model)
    os.makedirs(llm_dir, exist_ok=True)

    _, run_name = os.path.split(run_dir)

    jobs = []
    for trial in trials:
        for approach in approaches:
            approach_dir = os.path.join(llm_dir, run_name, trial, approach.name)
            os.makedirs(approach_dir, exist_ok=True)

            files = [d for d in os.listdir(os.path.join(run_dir, trial)) if d.startswith('train_aug')]
            # assert len(files) == 1, f'Error'
            if len(files) == 1:
                shutil.copy(src=os.path.join(run_dir, trial, files[0]),
                            dst=os.path.join(llm_dir, run_name, trial, files[0]))

                jobs.append(Job(
                    approach=approach,
                    dataset='',
                    path_training_file=os.path.join(run_dir, trial, files[0]),
                    path_test_file=test_file_path,
                    path_complete_log=full_event_log_path,
                    job_directory=approach_dir,
                    metadata={},
                    determinism=determinism
                ))
            else:
                print(f'WARNING: {os.path.join(run_dir, trial)} contains no augmented file')

    executor = JobExecutor(job_dir, jobs, verbose=True)
    executor.run()


def extract_runs_meta_data(title: str):
    print(title)
    parts = title.split('_')
    aug_factor = parts[3]
    temperature = parts[5]
    history = parts[-1]

    return aug_factor, temperature, history


def plot_correlations(event_log: str, event_log_result_dir: str, data_metric: AbstractDataMetric,
                      prediction_metric: AbstractPBPMMetric, gain: typing.Union[str, None]):
    allowed_gain_values = [None, 'relative']

    assert gain in allowed_gain_values, f'Invalid gain value. Gain can only take values {allowed_gain_values} ' \
                                        f'but was {gain}'

    print(f'{event_log}: {event_log_result_dir}')
    full_event_log = pm4py.read_xes(os.path.join(event_log_result_dir, 'full_event_log.xes'))
    labels_df = pd.read_csv(os.path.join(event_log_result_dir, 'true_result.csv'), sep='\t')

    if gain is not None:
        scarce_event_log = pm4py.read_xes(os.path.join(event_log_result_dir, 'scarce_event_log.xes'))

        scarce_data_value = data_metric.calculate(full_event_log, scarce_event_log)

        scarce_dir = os.path.join(event_log_result_dir, 'scarce')
        scarce_appr = os.listdir(scarce_dir)

        scarce_pred_values = {a: {} for a in scarce_appr}

        for appr in scarce_appr:
            approach_dir = os.path.join(scarce_dir, appr)
            if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                scarce_pred_value = prediction_metric.calculate(ground_truths=labels_df,
                                                                predictions=predictions_df)
                scarce_pred_values[appr] = scarce_pred_value

    lines = []
    llm_dir = os.path.join(event_log_result_dir, 'llm')
    llm_models = os.listdir(llm_dir)

    for llm_model in llm_models:
        print(llm_model)
        hpo_runs = os.listdir(os.path.join(llm_dir, llm_model))
        if '.jobs' in hpo_runs:
            hpo_runs.remove('.jobs')

        for hpo_run in hpo_runs:
            trials = os.listdir(os.path.join(llm_dir, llm_model, hpo_run))

            for trial in trials:
                aug_factor, temperature, history = extract_runs_meta_data(trial)

                trial_dir = os.path.join(llm_dir, llm_model, hpo_run, trial)

                approaches = [d for d in os.listdir(trial_dir) if os.path.isdir(os.path.join(trial_dir, d))]

                files = [d for d in os.listdir(trial_dir) if d.startswith('train_aug')]

                if len(files) == 1:
                    try:
                        augmented_event_log = pm4py.read_xes(os.path.join(trial_dir, files[0]))

                        # Calculate data metric
                        data_value = data_metric.calculate(full_event_log, augmented_event_log)

                        # Calculate prediction metric
                        for approach in approaches:
                            approach_dir = os.path.join(trial_dir, approach)
                            if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                                predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                                pred_value = prediction_metric.calculate(ground_truths=labels_df,
                                                                         predictions=predictions_df)

                                if gain is not None:
                                    lines.append(
                                        [event_log, llm_model, hpo_run, trial, aug_factor, temperature, history,
                                         approach,
                                         (data_value / scarce_data_value) - 1.0,
                                         (pred_value / scarce_pred_values[approach]) - 1.0])
                                else:
                                    lines.append(
                                        [event_log, llm_model, hpo_run, trial, aug_factor, temperature, history,
                                         approach,
                                         data_value,
                                         pred_value])
                    except:
                        print('Invalid xes')
    plot_df = pd.DataFrame(lines,
                           columns=['event_log', 'llm_model', 'hpo_run', 'trial', 'aug_factor', 'temperature',
                                    'history', 'approach',
                                    'data_value', 'pred_value'])

    return plot_df


from scipy.stats import pearsonr


def plot_correlation(plot_df: pd.DataFrame,
                     data_metric: typing.Type[AbstractDataMetric],
                     pbpm_metric: typing.Type[AbstractPBPMMetric],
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

    ax = sns.scatterplot(data=plot_df, x='data_value', y='pred_value')

    # Calculate Pearson Correlation coefficient
    r, p = pearsonr(x=plot_df['data_value'].values, y=plot_df['pred_value'].values)
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)

    # Fit and plot regression line using Seaborn's lineplot
    sns.regplot(x='data_value', y='pred_value', data=plot_df, ax=ax, scatter=False,
                line_kws={"color": "red", "alpha": 0.7, "lw": 2})

    # Customize Legend
    # handles, labels = ax.get_legend_handles_labels()
    # new_labels = ["Prompt" if lbl == "prompt" else "Event Log" if lbl == "event_log" else lbl for lbl in labels]
    # ax.legend(handles=handles, labels=new_labels,
    #          title=None, loc='center left',
    #          bbox_to_anchor=(1, 0.5), ncol=1, frameon=False)

    ax.set_xlabel(f'{data_metric.get_name()} (Data Gain)')
    ax.set_ylabel(f'{pbpm_metric.get_name()} (Prediction Gain)')

    plt.tight_layout()

    plt.savefig(output_file, format='pdf', bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close()

    return r, p


def plot_black_box_evaluation(event_log_result_dir: str, metric: AbstractPBPMMetric, title: str):
    lines = []
    llm_dir = os.path.join(event_log_result_dir, 'llm')
    llm_models = os.listdir(llm_dir)

    for llm_model in llm_models:
        llm_model_dir = os.path.join(llm_dir, llm_model)
        runs = os.listdir(llm_model_dir)
        if '.jobs' in runs:
            runs.remove('.jobs')

        labels_df = pd.read_csv(os.path.join(event_log_result_dir, 'true_result.csv'), sep='\t')

        for run in runs:
            run_dir = os.path.join(llm_model_dir, run)
            trials = os.listdir(run_dir)
            # trials.remove('.jobs')

            for trial in trials:
                aug_factor, temperature, history = extract_runs_meta_data(trial)

                trial_dir = os.path.join(run_dir, trial)
                approaches = [d for d in os.listdir(trial_dir)
                              if os.path.isdir(os.path.join(trial_dir, d))]

                for approach in approaches:
                    approach_dir = os.path.join(trial_dir, approach)
                    if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                        value = metric.calculate(ground_truths=labels_df,
                                                 predictions=predictions_df)
                        lines.append([llm_model, run, trial, aug_factor, temperature, history, approach, value])

    plot_df = pd.DataFrame(lines,
                           columns=['llm', 'run', 'trial', 'aug_factor', 'temperature', 'history', 'approach',
                                    'value'])

    sns.set_theme()
    g = sns.FacetGrid(plot_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='llm', y='value', palette='viridis')

    g.add_legend()  # Fügt eine Legende hinzu
    g.set_axis_labels("Large Language Model", metric.get_name())

    # Collect scarce and base scores
    base_dir = os.path.join(event_log_result_dir, 'base')
    base_approaches = os.listdir(base_dir)

    base_scores = {a: 0.0 for a in base_approaches}

    for appr in base_approaches:
        base_appr_dir = os.path.join(base_dir, appr)
        predictions_df = pd.read_csv(os.path.join(base_appr_dir, 'result.csv'), sep='\t')
        base_scores[appr] = metric.calculate(ground_truths=labels_df,
                                             predictions=predictions_df)

    print(base_scores)
    scarce_dir = os.path.join(event_log_result_dir, 'scarce')
    scarce_approaches = os.listdir(scarce_dir)

    scarce_scores = {a: 0.0 for a in scarce_approaches}

    for appr in scarce_approaches:
        scarce_appr_dir = os.path.join(scarce_dir, appr)
        predictions_df = pd.read_csv(os.path.join(scarce_appr_dir, 'result.csv'), sep='\t')
        scarce_scores[appr] = metric.calculate(ground_truths=labels_df,
                                               predictions=predictions_df)

    print(scarce_scores)
    # Funktion, um Linien und Beschriftungen zu jedem Facet hinzuzufügen
    print(g.col_names)
    for ax, col_name in zip(g.axes.flat, g.col_names):
        # Zeichne eine rote gestrichelte Linie bei y=0.5 und füge Beschriftung hinzu
        ax.axhline(y=base_scores[col_name], color='red', ls='--', lw=2)
        ax.text(0.90, base_scores[col_name] + 0.05, 'base {:.2f}'.format(base_scores[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='red')

        # Zeichne eine blaue gestrichelte Linie bei y=0.3 und füge Beschriftung hinzu
        ax.axhline(y=scarce_scores[col_name], color='blue', ls='--', lw=2)
        ax.text(0.90, scarce_scores[col_name] + 0.05, 'scarce {:.2f}'.format(scarce_scores[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='blue')

    plt.suptitle(f"{title}")
    plt.subplots_adjust(top=0.9)

    plt.tight_layout()

    plt.savefig(fr'D:\{title}.svg', format='svg', bbox_inches='tight')

    # plt.show()


def run_helpdesk():
    pass


def run_sepsis():
    pass


def run_form_process():
    pass


def run_order_to_cash_process():
    pass


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


def plot_correlations_per_approach(plot_df: pd.DataFrame,
                                   data_metric: typing.Type[AbstractDataMetric],
                                   pbpm_metric: typing.Type[AbstractPBPMMetric],
                                   output_file: str,
                                   show: bool = False):
    #  assert group_by in ['approach', 'prompt']
    # assert hue in ['approach', 'prompt']
    #  assert group_by != hue

    plt.figure(figsize=(8, 4))
    sns.set_theme()
    sns.set_context('paper')

    # Dictionary to store r and p values
    correlations = {}

    # Calculate Pearson Coefficient and add to subplot
    def annotate_plot(data, **kwargs):
        approach = data['approach'].iloc[0]
        x = data['data_value']
        y = data['pred_value']
        r, p = pearsonr(x, y)
        ax = plt.gca()
        ax.text(0.05, 0.95, f'Pearson r={r:.2f}', transform=ax.transAxes, va='top')

        if approach not in correlations:
            correlations[approach] = {}
        correlations[approach]['r'] = r
        correlations[approach]['p'] = p

    g = sns.relplot(
        data=plot_df, x="data_value", y="pred_value",
        col='approach',
        kind="scatter",
        col_wrap=4
    )

    # Iterate over the FacetGrid and plot a regression line
    g.map_dataframe(sns.regplot, x="data_value", y="pred_value", scatter=False,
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
    # g._legend.remove()

    # Map original labels to new labels
    # label_mapping = {"prompt": "Prompt", "event_log": "Event Log", "approach": "Approach"}
    # new_labels = [label_mapping.get(lbl, lbl) for lbl in labels]

    # Add the custom legend
    # g.fig.legend(handles=handles, labels=new_labels, title=None, loc='center left', bbox_to_anchor=(1, 0.5), ncol=1,
    #             frameon=False)

    g.set_axis_labels(f'{data_metric.get_name()} (Data)', f'{pbpm_metric.get_name()} (Prediction)')

    plt.tight_layout()
    plt.savefig(output_file, format='pdf', bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close()

    return correlations


def style_table(pivoted_df: pd.DataFrame, output_file: str):
    def correlation_color(val):
        if float(val) > 0.8:
            color = 'background-color: darkgreen'
        elif float(val) > 0.5:
            color = 'background-color: lightgreen'
        elif float(val) > 0.2:
            color = 'background-color: yellow'
        elif float(val) > -0.2:
            color = 'background-color: lightyellow'
        elif float(val) > -0.5:
            color = 'background-color: lightcoral'
        elif float(val) > -0.8:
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


def continue_experiment(job_dir):
    job_directory = os.path.join(job_dir)
    executor = JobExecutor(job_directory, verbose=True)
    executor.reload_execution_state()
    executor.run()


def categorize_correlation(value):
    if value < 0.1:
        return 'very weak'
    elif 0.1 <= value < 0.3:
        return 'weak'
    elif 0.3 <= value < 0.5:
        return 'medium'
    else:
        return 'strong'


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()

    if args.local:
        approaches_dir = LOCAL_APPROACHES_WORKSPACE
    else:
        approaches_dir = SERVER_APPROACHES_WORKSPACE

    with PBPM_APPROACHES_CONFIG_PATH.open('r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = None
    if args.determinism is not None:
        print("DET ON")
        determinism_mode = DeterminismMode(seed=SEED,
                                           mode=ReproducibilityMode.CPU_MODE)

    #train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\GPT-4\hp_gpt4_sepsis_2024-07-28_18-40-35',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='GPT-4',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    #train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\Claude\sepsis_incomplete_hpo',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
     #                   llm_model='Claude',
     #                   test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
     #                   job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\Claude\.jobs',
     #                   approaches=approaches_to_use,
     #                   determinism=determinism_mode)

    #train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\Qwen\hp_qwen_sepsis_2024-07-26_23-01-10',
    #                   output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='Qwen',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\Qwen\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    #train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\Llama_3.1_405B\hp_sepsis_2024-07-30_08-03-53',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='Llama_3.1_405B',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\Llama_3.1_405B\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    #train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\GPT-4o\hp_sepsis_2024-07-29_13-55-29',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='GPT-4o',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4o\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)



    #exit(-1)



    #exit(-1)

    #predictive_performance_table(output_event_log_dir=r'D:\LLM_Experiments\final\output\Form_Process',
    #                             prediction_metric=PBPMF1Score)
    #exit(-1)

    # plot_df = pd.read_csv(fr'D:\all_values.csv', sep='\t',
    #                      index_col=[0])

    # print(plot_df.pivot(index=['data_metric', 'approach'], columns=['event_log'], values='correlation'))

    # exit(-1)

    # plot_correlations_per_approach(plot_df, pbpm_metric=PBPMF1Score, data_metric=PrefixF1Score, output_file=r'D:\all.pdf')
    # exit(-1)

    # data_metrics = [PrefixF1Score, SuffixF1Score, TraceVariantF1Score]


    #prediction_metrics = [PBPMF1Score, PBPMAccuracy]

    data_metrics = [PrefixF1Score, SuffixF1Score, TraceVariantF1Score]
    prediction_metrics = [PBPMF1Score]

    all_event_logs = {
        'Helpdesk': r'D:\LLM_Experiments\final_10\output\Helpdesk',
        'Form Process': r'D:\LLM_Experiments\final_10\output\Form_Process',
        'Sepsis': r'D:\LLM_Experiments\final_10\output\Sepsis',
        'Order to Cash Process': r'D:\LLM_Experiments\final_10\output\Order_to_Cash_Process'
    }

    #for log in all_event_logs.keys():
    #    for data_metric in data_metrics:
    #        for pred_metric in prediction_metrics:
    #            plot_df = plot_correlations(
    #                event_log=log,
    #                event_log_result_dir=all_event_logs[log],
    #                data_metric=data_metric,
    #                prediction_metric=pred_metric, gain='relative')
    #            plot_df.to_csv(fr'D:\correlation\{log}_{data_metric.get_name()}_{pred_metric.get_name()}.csv', sep='\t')
    #            plot_correlation(plot_df, data_metric=data_metric, pbpm_metric=pred_metric,
    #                             output_file=fr'D:\correlation\{log}_correlation_{data_metric.get_name()}_{pred_metric.get_name()}.pdf',
    #                             show=True)

    #exit(-1)

    approach_names = {
        'Buksh': 'TF',
        'DecisionTree': 'DT',
        'GaussianNB': 'GNB',
        'KNeighbors': 'KN',
        'LogisticRegression': 'LR',
        'Pasquadibisceglie': 'CNN',
        'RandomForest': 'RF',
        'SVM': 'SVM',
        'Tax': 'LSTM',
        'Theis': 'MLP',
        'Taymouri': 'GAN',
        'XGBoost': 'XGB'
    }

    event_log_names = {
        'Form Process': 'Form management',
        'Helpdesk': 'Helpdesk',
        'Sepsis': 'Sepsis',
        'Order to Cash Process': 'Order to cash'
    }

    all_plots = []
    all_correlations = {}
    for log in all_event_logs.keys():
        all_correlations[log] = {}
        for data_metric in data_metrics:
            all_correlations[log][data_metric.get_name()] = {}
            for pred_metric in prediction_metrics:
                all_correlations[log][data_metric.get_name()][pred_metric.get_name()] = {}
                plot_df = pd.read_csv(
                    fr'D:\correlation\{log}_{data_metric.get_name()}_{pred_metric.get_name()}.csv', sep='\t',
                    index_col=[0])
                all_plots.append(plot_df)
                correlations = plot_correlations_per_approach(plot_df, data_metric=data_metric, pbpm_metric=pred_metric,
                                                              output_file=fr'D:\correlation_per_approach_{log}_{data_metric.get_name()}_{pred_metric.get_name()}.pdf')
                for appr in correlations.keys():
                    all_correlations[log][data_metric.get_name()][pred_metric.get_name()][appr] = correlations[appr][
                        'r']

    lines = []
    for log in all_correlations.keys():
        for data_m in all_correlations[log].keys():
            for pred_m in all_correlations[log][data_m].keys():  #
                for appr in all_correlations[log][data_m][pred_m].keys():
                    lines.append([log, data_m, pred_m, appr, all_correlations[log][data_m][pred_m][appr]])
    data_df = pd.DataFrame(lines, columns=['event_log', 'data_metric', 'pred_metric', 'approach', 'correlation'])

    data_df = data_df.drop('pred_metric', axis=1)
    data_df.replace({"approach": approach_names}, inplace=True)
    data_df.replace({"event_log": event_log_names}, inplace=True)

    pivoted_data_df = data_df.pivot(index=['data_metric', 'approach'], columns=['event_log'], values='correlation')

    # Calculate the row-wise average
    pivoted_data_df['average'] = pivoted_data_df.mean(axis=1)

    # Apply the function to the 'average' column and create a new column 'correlation_strength'
    pivoted_data_df['correlation_strength'] = pivoted_data_df['average'].apply(categorize_correlation)

    print(pivoted_data_df)

    plt.rcParams["image.cmap"] = 'RdYlGn'

    styled = pivoted_data_df.style.background_gradient(axis=None, cmap=None, vmin=-1, vmax=1,
                                                       subset=['Form management', 'Helpdesk', 'Order to cash',
                                                               'Sepsis']).format(precision=3)

    styled.to_latex(r'D:\correlation\correlation_table.tex', convert_css=True, hrules=True)

    # df['mean'] = df.iloc[:, 0:4].mean(axis=1)

    # style_table(pivoted_data_df, output_file=r'D:\correlation_table.html')

    # print(data_df)

    #   all_concatenated = pd.concat(all_plots, ignore_index=True)
    #    all_concatenated.to_csv(fr'D:\all_values_correlation.csv', sep='\t')

    #    plot_correlations_per_approach(all_concatenated, pbpm_metric=PBPMF1Score, data_metric=PrefixF1Score, output_file=r'D:\all.pdf')

    exit(-1)

    exit(-1)



    # exit(-1)
    # continue_experiment(r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4\.jobs')

    # train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Order_to_Cash_Process\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Order_to_Cash_Process\Llama_3.1_405B\hp_order-to-cash_process_2024-07-30_20-40-02',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Order_to_Cash_Process',
    #                    llm_model='Llama_3.1_405B',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Order_to_Cash_Process\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Order_to_Cash_Process\llm\Llama_3.1_405B\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Order_to_Cash_Process',
                              metric=PBPMF1Score, title='Order to Cash Process')

    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Form_Process',
                              metric=PBPMF1Score, title='Form Process')

    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Helpdesk',
                              metric=PBPMF1Score, title='Helpdesk')

    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Sepsis',
                              metric=PBPMF1Score, title='Sepsis')
    exit(-1)

    # exit(-1)

    # train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\Claude\sepsis_incomplete_hpo',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='Claude',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\Claude\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    # train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
    #                    run_dir=r'D:\LLM_Experiments\final\input\Sepsis\GPT-4o\hp_sepsis_2024-07-29_13-55-29',
    #                    output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
    #                    llm_model='GPT-4o',
    #                    test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
    #                    job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4o\.jobs',
    #                    approaches=approaches_to_use,
    #                    determinism=determinism_mode)

    train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
                        run_dir=r'D:\LLM_Experiments\final\input\Sepsis\Llama_3.1_405B\hp_sepsis_2024-07-30_08-03-53',
                        output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
                        llm_model='Llama_3.1_405B',
                        test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
                        job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\Llama_3.1_405B\.jobs',
                        approaches=approaches_to_use,
                        determinism=determinism_mode)

    train_augmentations(full_event_log_path=r'D:\LLM_Experiments\final\input\Sepsis\full_event_log.xes',
                        run_dir=r'D:\LLM_Experiments\final\input\Sepsis\GPT-4\hp_gpt4_sepsis_2024-07-28_18-40-35',
                        output_dir=r'D:\LLM_Experiments\final\output\Sepsis',
                        llm_model='GPT-4',
                        test_file_path=r'D:\LLM_Experiments\final\output\Sepsis\test_pref.xes',
                        job_dir=r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4\.jobs',
                        approaches=approaches_to_use,
                        determinism=determinism_mode)

    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Sepsis',
                              metric=PBPMF1Score)

    exit(-1)
    exit(-1)

    # exit(-1)
    # all_correlations = {}
    # for data_metric in data_metrics:
    #    all_correlations[data_metric.get_name()] = {}
    #    for pred_metric in prediction_metrics:
    #        all_correlations[data_metric.get_name()][pred_metric.get_name()] = {}
    #        plot_df = pd.read_csv(fr'D:\helpdesk_{data_metric.get_name()}_{pred_metric.get_name()}.csv', sep='\t')
    #        correlations = plot_correlations_per_approach(plot_df, data_metric=data_metric, pbpm_metric=pred_metric,
    #                                    output_file=fr'D:\helpdeskk_{data_metric.get_name()}_{pred_metric.get_name()}.pdf')
    #        for appr in correlations.keys():
    #            all_correlations[data_metric.get_name()][pred_metric.get_name()][appr] = correlations[appr]['r']

    lines = []
    for data_m in all_correlations.keys():
        for pred_m in all_correlations[data_m].keys():  #
            for appr in all_correlations[data_m][pred_m].keys():
                lines.append([data_m, pred_m, appr, all_correlations[data_m][pred_m][appr]])
    data_df = pd.DataFrame(lines, columns=['data_metric', 'pred_metric', 'approach', 'correlation'])

    print(data_df.pivot(index=['data_metric', 'approach'], columns=['pred_metric'], values='correlation'))

    print(data_df)
