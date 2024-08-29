import os
import pandas as pd
import typing
import yaml

from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score
from pathlib import Path

from model.approach import Approach

GROUND_TRUTH_FILE = 'true_result.csv'
RESULT_FILE = 'result.csv'
JOB_DIRECTORY = '.jobs'
BASE_DIRECTORY = 'base'
SCARCE_DIRECTORY = 'scarce'

PBPM_APPROACHES_NAMES = {
    'Buksh': 'TR',
    'DecisionTree': 'DT',
    'GaussianNB': 'NB',
    'KNeighbors': 'KNN',
    'LogisticRegression': 'LR',
    'Pasquadibisceglie': 'CNN',
    'RandomForest': 'RF',
    'SVM': 'SVM',
    'Tax': 'LSTM',
    'Theis': 'MLP',
    'XGBoost': 'XGB',
    'Taymouri': 'GAN'
}

DEEP_LEARNING_CATEGORY = 'Deep Learning'
CONVENTIONAL_MACHINE_LEARNING_CATEGORY = 'Conventional Machine Learning'
PBPM_APPROACHES_TYPES = {
    'Buksh': DEEP_LEARNING_CATEGORY,
    'DecisionTree': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'GaussianNB': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'KNeighbors': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'LogisticRegression': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'Pasquadibisceglie': DEEP_LEARNING_CATEGORY,
    'RandomForest': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'SVM': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'Tax': DEEP_LEARNING_CATEGORY,
    'Theis': DEEP_LEARNING_CATEGORY,
    'XGBoost': CONVENTIONAL_MACHINE_LEARNING_CATEGORY,
    'Taymouri': DEEP_LEARNING_CATEGORY
}

PBPM_APPROACHES_CONFIG_PATH = r'D:/Workspace/llm-based-event-log-augmentation/data/approaches/approaches_config.yaml'


def collect_performance_of_baselines_for_event_log(output_event_log_dir: str,
                                                   result_dir: str,
                                                   approaches: typing.List[str],
                                                   prediction_metric: AbstractPBPMMetric) -> typing.Dict[str, float]:
    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')

    scores = {}
    for approach in approaches:
        approach_dir = os.path.join(result_dir, approach)
        predictions_df = pd.read_csv(os.path.join(approach_dir, RESULT_FILE), encoding='utf8', sep='\t')

        scores[approach] = prediction_metric.calculate(ground_truths=true_labels_df,
                                                       predictions=predictions_df)
    return scores


def collect_easy_data_augmentation_results_for_event_log(output_event_log_dir: str,
                                                         runs: typing.List[str],
                                                         pbpm_approaches: typing.List[str],
                                                         prediction_metric: AbstractPBPMMetric) -> pd.DataFrame:
    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')

    lines = []
    for run in runs:
        run_dir = os.path.join(output_event_log_dir, run)
        if os.path.isdir(run_dir):
            trials = os.listdir(run_dir)

            for trial in trials:
                trial_dir = os.path.join(run_dir, trial)

                for approach in pbpm_approaches:
                    approach_dir = os.path.join(trial_dir, approach)
                    if os.path.isdir(approach_dir):
                        path_prediction_results = os.path.join(trial_dir, approach, RESULT_FILE)

                        if os.path.isfile(path_prediction_results):
                            predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')

                            value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                                predictions=predictions_df)
                            lines.append(['eda', run, trial, approach, prediction_metric.get_name(), value])

    results_df = pd.DataFrame(lines, columns=['llm', 'run', 'trial', 'approach', 'metric', 'value'])
    return results_df


def collect_llm_results_for_event_log(output_event_log_dir: str,
                                      llms: typing.List[str],
                                      pbpm_approaches: typing.List[str],
                                      prediction_metric: AbstractPBPMMetric) -> pd.DataFrame:
    common_llm_dir = os.path.join(output_event_log_dir, 'llm')

    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')

    lines = []
    for llm in llms:
        llm_dir = os.path.join(common_llm_dir, llm)
        if os.path.isdir(llm_dir):
            runs = os.listdir(llm_dir)

            if JOB_DIRECTORY in runs:
                runs.remove(JOB_DIRECTORY)

            for run in runs:
                run_dir = os.path.join(llm_dir, run)
                trials = os.listdir(run_dir)

                # Iterate over the trials of the random search
                for trial in trials:
                    trial_dir = os.path.join(run_dir, trial)

                    for approach in pbpm_approaches:
                        approach_dir = os.path.join(trial_dir, approach)
                        if os.path.isdir(approach_dir):
                            path_prediction_results = os.path.join(trial_dir, approach, RESULT_FILE)

                            if os.path.isfile(path_prediction_results):
                                predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')

                                value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                                    predictions=predictions_df)
                                lines.append([llm, run, trial, approach, prediction_metric.get_name(), value])

    results_df = pd.DataFrame(lines, columns=['llm', 'run', 'trial', 'approach', 'metric', 'value'])
    return results_df


def get_score_for_llm_per_approach(data_df: pd.DataFrame, llm: str) -> typing.Dict[str, typing.Dict[str, float]]:
    filtered_data_df = data_df[data_df['llm'] == llm]

    statistics = {}
    stat_functions = {
        'mean': filtered_data_df.groupby('approach')['value'].mean,
        'max': filtered_data_df.groupby('approach')['value'].max,
        'min': filtered_data_df.groupby('approach')['value'].min,
        'std': filtered_data_df.groupby('approach')['value'].std
    }

    for stat_name, func in stat_functions.items():
        statistics[stat_name] = func().to_dict()

    return statistics


def bold_formatter(scarce_scores, x, num_decimals=3) -> str:
    print(x)
    if x['type'] != 'base' and x['type'] != 'scarce':
        if round(x['value'], num_decimals) >= round(scarce_scores[x['approach']], num_decimals):
            return f"\\textbf{{{x['value']:.{num_decimals}f}}}"
        else:
            return f"\\num{{{x['value']:.{num_decimals}f}}}"
    else:
        return f"\\num{{{x['value']:.{num_decimals}f}}}"


def bold_formatter_2(eda_scores, scarce_scores, x, num_decimals=3) -> str:
    bold_faced = False
    underlined = False
    if x['type'] != 'base' and x['type'] != 'scarce':
        # Check if approach is available
        if x['type'] != 'eda':
            try:
                eda_reference = round(eda_scores['max'][x['approach']], num_decimals)
                if x['metric'] == 'max' and round(x['value'], num_decimals) > eda_reference:
                    underlined = True

                eda_reference = round(eda_scores['min'][x['approach']], num_decimals)
                if x['metric'] == 'min' and round(x['value'], num_decimals) > eda_reference:
                    underlined = True

                eda_reference = round(eda_scores['mean'][x['approach']], num_decimals)
                if x['metric'] == 'mean' and round(x['value'], num_decimals) > eda_reference:
                    underlined = True
            except:
                pass
        if round(x['value'], num_decimals) > round(scarce_scores[x['approach']], num_decimals):
            bold_faced = True

    if bold_faced is True and underlined is True:
        faced = f"\\textbf{{{x['value']:.{num_decimals}f}}}"
        return f'\\underline{{{faced}}}'
    if bold_faced is True and underlined is False:
        return f"\\textbf{{{x['value']:.{num_decimals}f}}}"
    if bold_faced is False and underlined is True:
        return f"\\underline{{{x['value']:.{num_decimals}f}}}"
    if bold_faced is False and underlined is False:
        return f"\\num{{{x['value']:.{num_decimals}f}}}"



def predictive_performance_table_for_event_log(output_event_log_dir: str,
                                               llms: typing.List[str],
                                               pbpm_approaches: typing.List[str],
                                               prediction_metric: AbstractPBPMMetric):
    eda_results_df = collect_easy_data_augmentation_results_for_event_log(
        output_event_log_dir=r'D:\LLM_Experiments\eda_new\output\Sepsis',
        runs=['run_1', 'run_2', 'run_3', 'run_4', 'run_5', 'run_6', 'run_7', 'run_8', 'run_9', 'run_10'],
        #runs=['run_1', 'run_2', 'run_3', 'run_4', 'run_5'],
        pbpm_approaches=pbpm_approaches,
        prediction_metric=prediction_metric)

    eda_scores = get_score_for_llm_per_approach(eda_results_df, 'eda')
    print(eda_scores)

    base_scores = collect_performance_of_baselines_for_event_log(output_event_log_dir=output_event_log_dir,
                                                                 result_dir=os.path.join(output_event_log_dir,
                                                                                         BASE_DIRECTORY),
                                                                 approaches=pbpm_approaches,
                                                                 prediction_metric=prediction_metric)
    scarce_scores = collect_performance_of_baselines_for_event_log(output_event_log_dir=output_event_log_dir,
                                                                   result_dir=os.path.join(output_event_log_dir,
                                                                                           SCARCE_DIRECTORY),
                                                                   approaches=pbpm_approaches,
                                                                   prediction_metric=prediction_metric)


    llm_results_df = collect_llm_results_for_event_log(output_event_log_dir=output_event_log_dir,
                                                       llms=llms,
                                                       pbpm_approaches=pbpm_approaches,
                                                       prediction_metric=prediction_metric)

    complete_df = pd.concat([eda_results_df, llm_results_df])



    lines = []
    for approach in base_scores.keys():
        lines.append(['base', approach, prediction_metric.get_name(), base_scores[approach]])

    for approach in scarce_scores.keys():
        lines.append(['scarce', approach, prediction_metric.get_name(), scarce_scores[approach]])

    llms.append('eda')
    for llm in llms:
        statistics = get_score_for_llm_per_approach(complete_df, llm)

        for stat in statistics.keys():
            for approach in pbpm_approaches:
                if approach in statistics[stat].keys():
                    lines.append([llm, approach, stat, statistics[stat][approach]])
                else:
                    lines.append([llm, approach, stat, None])

    data_df = pd.DataFrame(lines, columns=['type', 'approach', 'metric', 'value'])
    data_df['category'] = data_df.apply(lambda x: PBPM_APPROACHES_TYPES[x['approach']], axis=1)
    data_df['value'] = data_df.apply(lambda x: bold_formatter_2(eda_scores, scarce_scores, x, 3), axis=1)

    print(data_df)

    data_df.replace({'approach': PBPM_APPROACHES_NAMES}, inplace=True)

    pivoted_data_df = data_df.pivot(index=['type', 'metric'], columns=['category', 'approach'], values='value')
    pivoted_data_df = pivoted_data_df.sort_index(axis=1, level=['category', 'approach'])
    print(pivoted_data_df)

    styled = pivoted_data_df.style.format(precision=3)

    latex_code = styled.to_latex(convert_css=True, hrules=True)
    latex_list = latex_code.splitlines()
    # Insert \midrule before every \multirow line
    new_latex_list = []
    for line in latex_list:
        if '\\multirow' in line or 'base' in line or 'scarce' in line:
            new_latex_list.append('\\midrule')
        new_latex_list.append(line)

    # Join the modified list back into a single string
    latex_new = '\n'.join(new_latex_list)

    # Styling (Remove unecessary things)
    latex_new = latex_new.replace('llllllllllllll', 'lllllllll|lllll')
    latex_new = latex_new.replace('base', 'Regular Baseline')
    latex_new = latex_new.replace('scarce', 'Scarcity Baseline')
    latex_new = latex_new.replace('eda', '\\makecell{Easy Data Augmen- \\\\tation Baselines}')
    latex_new = latex_new.replace('Conventional Machine Learning', '\\textbf{Conventional Machine Learning}')
    latex_new = latex_new.replace('Deep Learning', '\\textbf{Deep Learning}')

    # Removings
    latex_new = latex_new.replace('type', '\\textbf{LLM}')
    latex_new = latex_new.replace('category', '')
    latex_new = latex_new.replace('approach', '')
    latex_new = latex_new.replace('metric', '')
    latex_new = latex_new.replace('F1 Score', 'F1-score')
    latex_new = latex_new.replace('Llama_3.1_405B', 'Llama\_3.1')
    latex_new = latex_new.replace('\multicolumn{7}{r}', '\multicolumn{7}{c|}')
    latex_new = latex_new.replace('\multicolumn{5}{r}', '\multicolumn{5}{c}')
    latex_new = latex_new.replace('nan', '')

    # Formatting of the metrics
    latex_new = latex_new.replace('max', '\\textit{max}')
    latex_new = latex_new.replace('min', '\\textit{min}')
    latex_new = latex_new.replace('std', '$\sigma$')
    latex_new = latex_new.replace('mean', '$\emptyset$')
    latex_new = latex_new.replace('\\num{}', '-')

    print(latex_new)


if __name__ == '__main__':
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    llms_all = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen', 'Llama_3.1_405B']

    with open(PBPM_APPROACHES_CONFIG_PATH, 'r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])

        approaches_to_use.append(approach.name)

    predictive_performance_table_for_event_log(output_event_log_dir=r'D:\LLM_Experiments\final_10\output\Sepsis',
                                               llms=llms_all,
                                               pbpm_approaches=approaches_to_use,
                                               prediction_metric=PBPMF1Score)
