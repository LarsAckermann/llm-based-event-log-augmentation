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


def rescale_temperature_for_claude(data: pd.DataFrame) -> pd.DataFrame:
    # For claude-3-opus-20240229, the temperature hyperparameter is scaled [0, 1],
    # and not [0, 2], as with the other LLMs used.
    data_copy = data.copy()
    data_copy.loc[data_copy['llm'] == 'Claude', 'temperature'] *= 2
    return data_copy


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
    result_df['absolute_gain'] = result_df['value'] - result_df['scarce_value']
    result_df['relative_gain'] = (result_df['value'] - result_df['scarce_value']) / result_df['scarce_value']

    return result_df


def plot_history_effect(data_df: pd.DataFrame, output_dir: str):
    data_df.replace({'history': {True: 'Yes', False: 'No'}}, inplace=True)
    data_df.replace({'event_log': {'Form_Process': 'Form management',
                                   'Helpdesk': 'Helpdesk',
                                   'Sepsis': 'Sepsis',
                                   'Order_to_Cash_Process': 'Order to cash'}}, inplace=True)

    min_values = data_df.groupby(['event_log', 'history'])['relative_gain'].min()
    max_values = data_df.groupby(['event_log', 'history'])['relative_gain'].max()

    sns.set_theme()
    # Erstellen Sie den Plot ohne Fehlerbalken
    ax = sns.barplot(data=data_df, x='event_log', y='relative_gain', hue='history', palette='viridis', errorbar=None)

    # Manuell Min-Max-Fehlerbalken hinzufügen
    for i, bar in enumerate(ax.patches):
        event_log = data_df['event_log'].unique()[i // 2]  # Zugriff auf die richtige 'event_log'-Gruppe
        history = 'Yes' if i % 2 == 0 else 'No'  # Zugriff auf die richtige 'history'-Gruppe
        min_val = min_values[(event_log, history)]
        max_val = max_values[(event_log, history)]

        ax.errorbar(x=bar.get_x() + bar.get_width() / 2,
                    y=bar.get_height(),
                    yerr=[[bar.get_height() - min_val], [max_val - bar.get_height()]],
                    fmt='none',
                    color='black',
                    capsize=5)

    ax.set_xlabel('', fontsize=14)
    ax.set_ylabel('Relative Macro F1-Score Gain', fontsize=14)

    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)

    plt.legend(
        title='History',
        frameon=False,
        fontsize=12
    )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'effect_history.pdf'),
                format='pdf', bbox_inches='tight')

    plt.show()


def plot_augmentation_factor(data_df: pd.DataFrame, output_dir: str):
    data_df.replace({'history': {True: 'Yes', False: 'No'}}, inplace=True)
    data_df.replace({'event_log': {'Form_Process': 'Form management',
                                             'Helpdesk': 'Helpdesk',
                                             'Sepsis': 'Sepsis',
                                             'Order_to_Cash_Process': 'Order to cash'}}, inplace=True)
    sns.set_theme()

    def scatter_with_reg(data, x, y, hue, palette, **kwargs):
        ax = sns.scatterplot(data=data, x=x, y=y, hue=hue, palette=palette, **kwargs)
        # Zeichne eine separate Regressionslinie für jeden hue-Wert
        unique_hues = data[hue].unique()
        colors = sns.color_palette(palette, len(unique_hues))

        for hue_value, color in zip(unique_hues, colors):
            sns.regplot(
                data=data[data[hue] == hue_value], x=x, y=y,
                scatter=False, truncate=False, order=2,
                color=color,
                label=f"Regression fit for history {hue_value}",
                ax=ax,
                x_bins=(1.0, 2.0, 0.25)
            )

    g = sns.FacetGrid(data_df, col='event_log', col_wrap=2, height=4, sharex=True, sharey=True)
    g.map_dataframe(scatter_with_reg, x='augmentation_factor', y='relative_gain', hue='history', palette='viridis')

    # Achsenbeschriftungen für den gesamten FacetGrid anpassen
    for ax in g.axes.flat:
        ax.set_xlabel('Augmentation Factor', fontsize=14)
        ax.set_ylabel('Relative Macro F1-Score Gain', fontsize=14)
        ax.tick_params(axis='x', labelsize=14)
        ax.tick_params(axis='y', labelsize=14)

    g.set_titles('{col_name}', size=14)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)  # Platz für die Legende unten lassen
    # g.add_legend(title='History', bbox_to_anchor=(0.5, -0.05), loc='upper center', frameon=False, ncol=2, fontsize=14)

    plt.legend(
        bbox_to_anchor=(0, -0.5),
        title_fontsize=12,
        loc='lower center',
        borderaxespad=0,
        title='History',
        frameon=False,
        ncol=2,
        fontsize=12  # Schriftgröße der Legende ändern
    )

    plt.savefig(os.path.join(output_dir, 'effect_augmentation_factor.pdf'),
                format='pdf', bbox_inches='tight')
    plt.show()


def plot_temperature(data_df: pd.DataFrame, output_dir: str):
    processed_data_df = rescale_temperature_for_claude(data_df)
    processed_data_df.replace({'history': {True: 'Yes', False: 'No'}}, inplace=True)
    processed_data_df.replace({'event_log': {'Form_Process': 'Form management',
                                             'Helpdesk': 'Helpdesk',
                                             'Sepsis': 'Sepsis',
                                             'Order_to_Cash_Process': 'Order to cash'}}, inplace=True)
    sns.set_theme()

    def scatter_with_reg(data, x, y, hue, palette, **kwargs):
        ax = sns.scatterplot(data=data, x=x, y=y, hue=hue, palette=palette, **kwargs)
        # Zeichne eine separate Regressionslinie für jeden hue-Wert
        unique_hues = data[hue].unique()
        colors = sns.color_palette(palette, len(unique_hues))

        for hue_value, color in zip(unique_hues, colors):
            sns.regplot(
                data=data[data[hue] == hue_value], x=x, y=y,
                scatter=False, truncate=False, order=2,
                color=color,
                label=f"Regression fit for history {hue_value}",
                ax=ax,
                x_bins=(0.0, 2.0, 0.7)
            )

    g = sns.FacetGrid(processed_data_df, col='event_log', col_wrap=2, height=4, sharex=True, sharey=True)
    g.map_dataframe(scatter_with_reg, x='temperature', y='relative_gain', hue='history', palette='viridis')

    # Achsenbeschriftungen für den gesamten FacetGrid anpassen
    for ax in g.axes.flat:
        ax.set_xlabel('Temperature', fontsize=14)
        ax.set_ylabel('Relative Macro F1-Score Gain', fontsize=14)
        ax.tick_params(axis='x', labelsize=14)
        ax.tick_params(axis='y', labelsize=14)


    g.set_titles('{col_name}', size=14)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)  # Platz für die Legende unten lassen
    #g.add_legend(title='History', bbox_to_anchor=(0.5, -0.05), loc='upper center', frameon=False, ncol=2, fontsize=14)

    plt.legend(
        bbox_to_anchor=(0, -0.5),
        title_fontsize=12,
        loc='lower center',
        borderaxespad=0,
        title='History',
        frameon=False,
        ncol=2,
        fontsize=12  # Schriftgröße der Legende ändern
    )

    plt.savefig(os.path.join(output_dir, 'effect_temperature.pdf'),
                format='pdf', bbox_inches='tight')
    plt.show()


if __name__ == '__main__':

    #labels_df = pd.read_csv(os.path.join(r'D:\LLM_Experiments\final_10\output\Order_to_Cash_Process', 'true_result.csv'), sep='\t')

    #predictions_df = pd.read_csv(os.path.join(r'D:\LLM_Experiments\final_10\output\Order_to_Cash_Process\llm\GPT-4o\hp_order_to_cash_process_2024-07-29_15-50-23\train_0.05_aug_1.52_temp_0.8149018493196145_hist_yes\Taymouri', 'result.csv'), sep='\t')

    #value = PBPMF1Score.calculate(ground_truths=labels_df,
    #                         predictions=predictions_df)
    #print(value)
    #exit(-1)


    output_dir = r'D:\LLM_Experiments\final_plots'
    llms_all = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen', 'Llama_3.1_405B']

    event_logs = ['Form_Process', 'Helpdesk', 'Order_to_Cash_Process', 'Sepsis']

    readed_results_df = pd.read_csv(os.path.join(output_dir, 'all_results_black_box.csv'), encoding='utf-8', sep='\t')
    plot_temperature(readed_results_df, output_dir=output_dir)
    plot_augmentation_factor(readed_results_df, output_dir=output_dir)
    plot_history_effect(readed_results_df, output_dir=output_dir)

    exit(-1)

    all_results = []
    for event_log in event_logs:
        event_log_result_df = get_prediction_ranking_for_event_log(
            event_log_result_dir=fr'D:\LLM_Experiments\final_10\output\{event_log}',
            llms_to_rank=llms_all,
            approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                        'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                        'SVM', 'Tax', 'Theis', 'XGBoost', 'Taymouri'],
            metric=PBPMF1Score,
        )
        event_log_result_df['event_log'] = event_log
        all_results.append(event_log_result_df)

    all_results_df = pd.concat(all_results, ignore_index=True)
    all_results_df.to_csv(os.path.join(output_dir, 'all_results_black_box.csv'), encoding='utf-8', sep='\t')
    print(all_results_df)