import pandas as pd
import typing
import os
import re
import seaborn as sns
import matplotlib.pyplot as plt

from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


# train_0.05_aug_1.08_temp_0.006095422258958427_hist_no


def extract_hyperparameters(input_string: str) -> typing.Dict[str, typing.Union[float, bool]]:
    # Regular expression pattern to match the required parameters
    pattern = pattern = r'train_(?P<training_size>[\d.]+)_aug_(?P<augmentation_factor>[\d.]+)_temp_(?P<temperature>[\d.eE+-]+)_hist_(?P<history>(yes|no))'

    # Search the input string for the pattern
    match = re.search(pattern, input_string)

    if match:
        # Extract the matched groups into a dictionary
        parameters = match.groupdict()

        # Convert the extracted string values to appropriate data types
        parameters['training_size'] = float(parameters['training_size'])
        parameters['augmentation_factor'] = float(parameters['augmentation_factor'])
        parameters['temperature'] = float(parameters['temperature'])
        parameters['history'] = parameters['history'] == 'yes'

        return parameters
    else:
        raise ValueError(f"Input string does not match the expected format (was {input_string}.")


def collect_performance(output_event_log_dir: str,
                        result_dir: str,
                        approaches: typing.List[str],
                        prediction_metric: AbstractPBPMMetric) -> typing.Dict[str, float]:
    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

    scores = {}
    for approach in approaches:
        approach_dir = os.path.join(result_dir, approach)
        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), encoding='utf8', sep='\t')

        scores[approach] = prediction_metric.calculate(ground_truths=true_labels_df,
                                                       predictions=predictions_df)
    return scores


def get_prediction_ranking_for_event_log(event_log_result_dir: str, llms_to_rank: typing.List[str],
                                         approaches: typing.List[str],
                                         metric: AbstractPBPMMetric
                                         ):
    scarce_scores = collect_performance(output_event_log_dir=event_log_result_dir,
                                        result_dir=os.path.join(event_log_result_dir, 'scarce'),
                                        approaches=approaches,
                                        prediction_metric=metric)

    common_llm_dir = os.path.join(event_log_result_dir, 'llm')

    labels_df = pd.read_csv(os.path.join(event_log_result_dir, 'true_result.csv'), sep='\t')

    lines = []
    for llm in llms_to_rank:
        llm_dir = os.path.join(common_llm_dir, llm)

        hpo_runs = os.listdir(llm_dir)
        if '.jobs' in hpo_runs:
            hpo_runs.remove('.jobs')

        for hpo_run in hpo_runs:
            hpo_run_dir = os.path.join(llm_dir, hpo_run)

            trials = os.listdir(hpo_run_dir)

            for trial in trials:
                trial_dir = os.path.join(hpo_run_dir, trial)
                parameters = extract_hyperparameters(trial)

                for approach in approaches:
                    approach_dir = os.path.join(trial_dir, approach)
                    if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                        value = metric.calculate(ground_truths=labels_df,
                                                 predictions=predictions_df)

                        lines.append([
                            llm, hpo_run, parameters['training_size'], parameters['augmentation_factor'],
                            parameters['temperature'], parameters['history'], approach, value
                        ])

    result_df = pd.DataFrame(lines, columns=['llm', 'hpo_run', 'training_size', 'augmentation_factor',
                                             'temperature', 'history', 'approach', 'value'])

    result_df['scarce_value'] = result_df.apply(lambda x: scarce_scores[x['approach']], axis=1)
    result_df['gain'] = result_df['value'] - result_df['scarce_value']
    # print(result_df)

    return result_df


def plot_history_effect(data_df: pd.DataFrame):
    data_with_history = data_df[data_df['history'] == True]
    data_without_history = data_df[data_df['history'] == False]

    sns.set_theme()
    sns.barplot(data_df, x='event_log', y='gain', hue='history')
    plt.tight_layout()
    plt.show()


    print(len(data_with_history))
    print(len(data_without_history))

def plot_augmentation_factor(data_df: pd.DataFrame):
    sns.set_theme()
    #g = sns.FacetGrid(data_df, col='event_log', col_wrap=2,
    #                  height=4)
    #g.map_dataframe(sns.scatterplot, x='augmentation_factor', y='gain', hue='history', size='temperature', palette='viridis')
    #g.map(sns.regplot, x='augmentation_factor', y='gain', scatter=False, color='red')
    # Definieren Sie eine Funktion, die sowohl den Scatterplot als auch die Regressionsgerade zeichnet
    # Definieren Sie eine Funktion, die sowohl den Scatterplot als auch die Dichteschätzung zeichnet
    def scatter_with_kde(data, x, y, **kwargs):
        #cmap = sns.cubehelix_palette(start=s, light=1, as_cmap=True)
        sns.scatterplot(data=data, x=x, y=y, **kwargs)
        sns.regplot(
            data=data_df, x="augmentation_factor", y="gain",
            scatter=False, truncate=False, order=2, color=".2", x_bins=(1.0, 2.0, 0.25),
        )


    g = sns.FacetGrid(data_df, col='event_log', col_wrap=2, height=4, sharex=True, sharey=False)
    g.map_dataframe(scatter_with_kde, x='augmentation_factor', y='gain', hue='history', palette='viridis')


    plt.tight_layout()
    plt.show()

def plot_temperature(data_df: pd.DataFrame):
    sns.set_theme()
    #g = sns.FacetGrid(data_df, col='event_log', col_wrap=2,
    #                  height=4)
    #g.map_dataframe(sns.scatterplot, x='temperature', y='gain', hue='history', palette='viridis')

    def scatter_with_reg(data, x, y, **kwargs):
        sns.scatterplot(data=data, x=x, y=y, **kwargs)
        sns.regplot(
            data=data_df, x="augmentation_factor", y="gain",
            scatter=False, truncate=False, order=2, color=".2",
            x_bins=(0.0, 2.0, 0.1)
        )

    g = sns.FacetGrid(data_df, col='event_log', col_wrap=2, height=4, sharex=True, sharey=False)
    g.map_dataframe(scatter_with_reg, x='temperature', y='gain', hue='history', palette='viridis')

    plt.tight_layout()
    plt.show()

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':

    readed_results_df = pd.read_csv(fr'D:\all_results_black_box.csv', encoding='utf-8', sep='\t')
    print(len(readed_results_df))
    plot_temperature(readed_results_df)
    exit(-1)
    plot_augmentation_factor(readed_results_df)
    exit(-1)
    plot_history_effect(readed_results_df)

    exit(-1)
    llms_all = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen', 'Llama_3.1_405B']

    event_logs = ['Form_Process', 'Helpdesk', 'Order_to_Cash_Process', 'Sepsis']
    all_results = []
    for event_log in event_logs:
        event_log_result_df = get_prediction_ranking_for_event_log(
            event_log_result_dir=fr'D:\LLM_Experiments\final\output\{event_log}',
            llms_to_rank=llms_all,
            approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                        'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                        'SVM', 'Tax', 'Theis', 'XGBoost'],
            metric=PBPMF1Score,
        )
        event_log_result_df['event_log'] = event_log
        all_results.append(event_log_result_df)

    all_results_df = pd.concat(all_results, ignore_index=True)
    all_results_df.to_csv(fr'D:\all_results_black_box.csv', encoding='utf-8', sep='\t')
    print(all_results_df)
