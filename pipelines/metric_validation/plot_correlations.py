import typing
import pandas as pd
import numpy as np
import os
import re
import seaborn as sns
import matplotlib.pyplot as plt
import pm4py
import scipy as sp

from metrics.prefix_suffix_similarity import PrefixSuffixMetric
from metrics.prefix_suffix_similarity_gain import PrefixSuffixGainMetric
from metrics.trace_recall import TraceRecall
from scipy.stats import pearsonr
from evaluation import evaluation
from metrics.trace_variants_gain import TraceVariantsGain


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


def evaluate_event_log_prefixes(event_log_name: str, event_log_dir: str, prompts: typing.List[str],
                                approaches: typing.List[str]) -> pd.DataFrame:
    assert 'full_event_log.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                              f'contains no full_event_log.xes file'
    assert 'train_scarce.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                            f'contains no train_scarce.xes file'

    full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))
    scarce_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_scarce.xes'))
    train_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_base.xes'))
    ground_truth_file_path = os.path.join(event_log_dir, 'true_result.csv')

    # Get scarce values
    scarce_dir = os.path.join(event_log_dir, 'scarce')
    scare_scores = {}
    for approach in approaches:
        approach_dir = os.path.join(scarce_dir, approach)
        result_file = os.path.join(approach_dir, 'result.csv')

        assert os.path.isfile(result_file), f'The file {result_file} does not exist'

        scare_scores[approach] = evaluation.evaluate(
            labeled_file=ground_truth_file_path,
            prediction_file=result_file,
            metrics=['Accuracy', 'F1Score'])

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

                data_scores = PrefixSuffixGainMetric.calculate(full_event_log=full_event_log,
                                                           scarce_event_log=scarce_event_log,
                                                           augmented_event_log=augmented_event_log)

                for approach in approaches:
                    approach_dir = os.path.join(run_dir, approach)
                    result_file = os.path.join(approach_dir, 'result.csv')

                    assert os.path.isfile(result_file), f'The file {result_file} does not exist'

                    pbpm_scores = evaluation.evaluate(
                        labeled_file=ground_truth_file_path,
                        prediction_file=result_file,
                        metrics=['Accuracy', 'F1Score'])

                    accuracy_gain = pbpm_scores['accuracy'] - scare_scores[approach]['accuracy']
                    f1score_gain = pbpm_scores['f1-score-macro'] - scare_scores[approach]['f1-score-macro']

                    lines.append([
                        event_log_name, prompt, run_index, aug_method, aug_factor, approach, accuracy_gain,
                        f1score_gain, data_scores['augmented']['suffix_recall_gain'],
                        data_scores['augmented']['suffix_precision_gain'],
                        data_scores['augmented']['suffix_f1_score_gain']
                    ])

    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'run_index', 'aug_method', 'aug_factor', 'approach',
                                           'pbpm_accuracy_gain', 'pbpm_f1_score_macro_gain', 'data_suffix_recall_gain',
                                           'data_suffix_precision_gain',
                                           'data_suffix_f1_score_gain'])
    # print(plot_df)
    return plot_df


def evaluate_event_log(event_log_name: str, event_log_dir: str, prompts: typing.List[str],
                       approaches: typing.List[str], include_scarce: bool = False,
                       include_base: bool = False) -> pd.DataFrame:
    assert 'full_event_log.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                              f'contains no full_event_log.xes file'
    assert 'train_scarce.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                            f'contains no train_scarce.xes file'

    full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))
    scarce_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_scarce.xes'))
    train_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_base.xes'))
    ground_truth_file_path = os.path.join(event_log_dir, 'true_result.csv')

    # Get scarce values
    scarce_dir = os.path.join(event_log_dir, 'scarce')
    scare_scores = {}
    for approach in approaches:
        approach_dir = os.path.join(scarce_dir, approach)
        result_file = os.path.join(approach_dir, 'result.csv')

        assert os.path.isfile(result_file), f'The file {result_file} does not exist'

        scare_scores[approach] = evaluation.evaluate(
            labeled_file=ground_truth_file_path,
            prediction_file=result_file,
            metrics=['Accuracy', 'F1Score'])

    lines = []

    if include_scarce is True:
        scarce_dir = os.path.join(event_log_dir, 'scarce')

        data_scores = TraceRecall.calculate(full_event_log=full_event_log,
                                            scarce_event_log=scarce_event_log,
                                            augmented_event_log=scarce_event_log)

        for approach in approaches:
            approach_dir = os.path.join(scarce_dir, approach)
            result_file = os.path.join(approach_dir, 'result.csv')

            assert os.path.isfile(result_file), f'The file {result_file} does not exist'

            pbpm_scores = evaluation.evaluate(
                labeled_file=ground_truth_file_path,
                prediction_file=result_file,
                metrics=['Accuracy', 'F1Score'])

            lines.append([
                event_log_name, 'scarce', 1, 'no', 1.0, approach, pbpm_scores['accuracy'],
                pbpm_scores['f1-score-macro'], data_scores['augmented']['recall'],
                data_scores['augmented']['precision'], data_scores['augmented']['f1score']
            ])

    if include_base is True:
        base_dir = os.path.join(event_log_dir, 'base')

        data_scores = TraceRecall.calculate(full_event_log=full_event_log,
                                            scarce_event_log=scarce_event_log,
                                            augmented_event_log=train_event_log)

        for approach in approaches:
            approach_dir = os.path.join(base_dir, approach)
            result_file = os.path.join(approach_dir, 'result.csv')

            assert os.path.isfile(result_file), f'The file {result_file} does not exist'

            pbpm_scores = evaluation.evaluate(
                labeled_file=ground_truth_file_path,
                prediction_file=result_file,
                metrics=['Accuracy', 'F1Score'])

            lines.append([
                event_log_name, 'base', 1, 'no', -1, approach, pbpm_scores['accuracy'],
                pbpm_scores['f1-score-macro'], data_scores['augmented']['recall'],
                data_scores['augmented']['precision'], data_scores['augmented']['f1score']
            ])

    for prompt in prompts:
        runs_for_prompt = os.listdir(os.path.join(event_log_dir, prompt))

        for run_index, run in enumerate(runs_for_prompt):
            run_dir = os.path.join(event_log_dir, prompt, run)

            augmented_files = get_augmented_files_from_directory(run_dir)

            for augmented_file in augmented_files:
                augmented_event_log = pm4py.read_xes(os.path.join(run_dir, augmented_file))
                aug_factor = extract_augmentation_factor_from_file_name(augmented_file)
                aug_method = extract_augmentation_method_from_file_name(augmented_file)

                data_scores = TraceVariantsGain.calculate(full_event_log=full_event_log,
                                                          scarce_event_log=scarce_event_log,
                                                          augmented_event_log=augmented_event_log)

                for approach in approaches:
                    approach_dir = os.path.join(run_dir, approach)
                    result_file = os.path.join(approach_dir, 'result.csv')

                    assert os.path.isfile(result_file), f'The file {result_file} does not exist'

                    pbpm_scores = evaluation.evaluate(
                        labeled_file=ground_truth_file_path,
                        prediction_file=result_file,
                        metrics=['Accuracy', 'F1Score'])

                    accuracy_gain = pbpm_scores['accuracy'] - scare_scores[approach]['accuracy']
                    f1score_gain = pbpm_scores['f1-score-macro'] - scare_scores[approach]['f1-score-macro']

                    lines.append([
                        event_log_name, prompt, run_index, aug_method, aug_factor, approach, accuracy_gain,
                        f1score_gain, data_scores['augmented']['recall_gain'],
                        data_scores['augmented']['precision_gain'], data_scores['augmented']['f1score_gain']
                    ])

    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'run_index', 'aug_method', 'aug_factor', 'approach',
                                           'pbpm_accuracy_gain', 'pbpm_f1_score_macro_gain', 'data_recall_gain',
                                           'data_precision_gain',
                                           'data_f1_score_gain'])
    # print(plot_df)
    return plot_df


def plot_correlation(plot_df: pd.DataFrame, data_metric: str, prediction_metric: str):
    allowed_data_metrics = ['data_recall_gain', 'data_precision_gain', 'data_f1_score_gain',
                            'data_suffix_precision_gain', 'data_suffix_recall_gain', 'data_suffix_f1_score_gain']
    allowed_prediction_metrics = ['pbpm_accuracy_gain', 'pbpm_f1_score_macro_gain']

    assert data_metric in allowed_data_metrics, f'The passed metric {data_metric} is not supported. ' \
                                                f'We support only {allowed_data_metrics}'
    assert prediction_metric in allowed_prediction_metrics, f'The passed metric {prediction_metric} is not supported. ' \
                                                            f'We support only {allowed_prediction_metrics}'

    assert data_metric in plot_df.columns, f'Expected column {data_metric} in plot_df'
    assert prediction_metric in plot_df.columns, f'Expected column {prediction_metric} in plot_df'

    sns.set_theme()
    print(plot_df[data_metric].values)
    sns.scatterplot(data=plot_df, x=data_metric, y=prediction_metric, hue="prompt", style="event_log")

    r, p = pearsonr(x=plot_df[data_metric].values, y=plot_df[prediction_metric].values)
    ax = plt.gca()
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)

    m, b = np.polyfit(plot_df[data_metric].values, plot_df[prediction_metric].values, 1)

    X_plot = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
    plt.plot(X_plot, m * X_plot + b, '-')
    # sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
    sns.move_legend(
        ax, "lower center",
        bbox_to_anchor=(.5, 1), ncol=3, title=None, frameon=False,
    )
    plt.tight_layout()
    plt.show()

def plot_per_approach(plot_df: pd.DataFrame):
    sns.set_theme()

    # Berechnet die Pearson-Korrelation und fügt sie als Text zu jedem Plot hinzu
    def annotate_plot(data, **kwargs):
        x = data['data_suffix_f1_score_gain']
        y = data['pbpm_f1_score_macro_gain']
        r, _ = pearsonr(x, y)  # Berechnet den Pearson-Koeffizienten
        ax = plt.gca()  # Holt den aktuellen Axes-Instanz
        ax.text(0.05, 0.95, f'Pearson r={r:.2f}', transform=ax.transAxes, va='top')


    g = sns.relplot(
        data=plot_df, x="data_suffix_f1_score_gain", y="pbpm_f1_score_macro_gain",
        col="approach", hue="prompt", style="event_log",
        kind="scatter",
        col_wrap=4
    )

    # Über jede Achse im FacetGrid iterieren und die Regressionslinie und Annotation hinzufügen
    g.map_dataframe(sns.regplot, x="data_suffix_f1_score_gain", y="pbpm_f1_score_macro_gain", scatter=False, color='gray')
    g.map_dataframe(annotate_plot)

    plt.tight_layout()
    plt.show()

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
PROMPTS = ['meta', 'lars', 'eda', 'cot']
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors',
              'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']
df_order = evaluate_event_log_prefixes(event_log_name='Order_to_Cash_Process', event_log_dir=r'D:\LLM_Experiments\cot\output\Order_to_Cash_Process',
                   prompts=PROMPTS, approaches=APPROACHES)
df_form = evaluate_event_log_prefixes(event_log_name='Form_Process', event_log_dir=r'D:\LLM_Experiments\cot\output\Form_Process',
                             prompts=PROMPTS, approaches=APPROACHES)

df_c = pd.concat([df_form, df_order], ignore_index=True)
print(df_c)
dfc = df_c[df_c['event_log'] == 'Form_Process']

plot_per_approach(dfc)

#for appr in APPROACHES:
#    dfc = df_c[df_c['approach'] == appr]
#    plot_correlation(plot_df=dfc, data_metric='data_suffix_f1_score_gain', prediction_metric='pbpm_f1_score_macro_gain')
