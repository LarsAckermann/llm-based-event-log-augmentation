import os
import typing
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score


def aaaa(axes):
    tips = sns.load_dataset("tips")
    # Erster FacetGrid-Plot im linken Subplot
    g1 = sns.scatterplot(data=tips, x="total_bill", y="tip", hue="sex", ax=axes[0])
    axes[0].set_title("Scatterplot: total_bill vs tip (nach Geschlecht)")


def prompt_components_analysis_absolute_gain():
    tips = sns.load_dataset("tips")

    # Erstelle die Subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    aaaa(axes)

    # Zweiter FacetGrid-Plot im rechten Subplot
    g2 = sns.scatterplot(data=tips, x="total_bill", y="tip", hue="time", ax=axes[1])
    axes[1].set_title("Scatterplot: total_bill vs tip (nach Zeit)")

    # Layout-Anpassungen
    plt.tight_layout()
    plt.show()


def get_non_augmented_values(event_log_dir: str, prediction_metric: AbstractPBPMMetric) -> typing.Dict[str, float]:
    ground_truth_file = pd.read_csv(os.path.join(event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')
    scarce_dir = os.path.join(event_log_dir, 'scarce')
    approaches = os.listdir(scarce_dir)

    scarcity_scores = {}
    for approach in approaches:
        result_file_path = os.path.join(scarce_dir, approach, 'result.csv')
        result_file = pd.read_csv(result_file_path, encoding='utf-8', sep='\t')

        pred_value = prediction_metric.calculate(ground_truths=ground_truth_file,
                                                 predictions=result_file)
        scarcity_scores[approach] = pred_value

    return scarcity_scores


def create_plot_df(event_log: str, event_log_dir: str, ablations: typing.List[str],
                   prediction_metric: AbstractPBPMMetric, gain: typing.Union[None, str] = None) -> pd.DataFrame:
    allowed_gain_values = [None, 'absolute', 'relative']

    assert gain in allowed_gain_values, f'Invalid value for gain. Allowed values are {allowed_gain_values}, ' \
                                        f'but it was {gain}'

    ground_truth_file = pd.read_csv(os.path.join(event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

    if gain == 'absolute' or gain == 'relative':
        scarcity_scores = get_non_augmented_values(event_log_dir=event_log_dir, prediction_metric=prediction_metric)

    lines = []
    for ablation in ablations:
        ablation_dir = os.path.join(event_log_dir, ablation)

        runs = [d for d in os.listdir(ablation_dir) if os.path.isdir(os.path.join(ablation_dir, d))]

        for run in runs:
            run_dir = os.path.join(ablation_dir, run)
            approaches = [d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d))]

            for approach in approaches:
                approach_dir = os.path.join(run_dir, approach)
                result_file_path = os.path.join(approach_dir, 'result.csv')

                if os.path.isfile(result_file_path):
                    result_file = pd.read_csv(result_file_path, encoding='utf-8', sep='\t')

                    pred_value = prediction_metric.calculate(ground_truths=ground_truth_file,
                                                             predictions=result_file)
                    if gain == 'absolute':
                        pred_value = pred_value - scarcity_scores[approach]
                    if gain == 'relative':
                        pred_value = (pred_value - scarcity_scores[approach]) / scarcity_scores[approach]

                    lines.append([event_log, ablation, run, approach, prediction_metric.get_name(), pred_value])

    all_df = pd.DataFrame(lines,
                          columns=['event_log', 'ablation', 'run', 'approach', 'metric', 'value'])

    return all_df


def plot_results_prediction_metrics(event_logs: typing.List[str], event_log_dirs: typing.List[str],
                                    ablations: typing.List[str],
                                    prediction_metric: AbstractPBPMMetric,
                                    output_dir: str):
    plot_dfs = []
    for event_log, event_log_dir in zip(event_logs, event_log_dirs):
        plot_dfs.append(create_plot_df(event_log=event_log, event_log_dir=event_log_dir, ablations=ablations,
                                       prediction_metric=prediction_metric, gain='relative'))

    plot_df = pd.concat(plot_dfs, ignore_index=True)

    ABLATION_NAMES = {
        'no_cot': 'No CoT',
        'no_domain_knowledge_w_activities': 'No DK',
        'complete': 'Original',
        'minimalist': 'Basic'
    }

    APPROACH_NAMES = {
        'Buksh': 'TF',
        'DecisionTree': 'DT',
        'GaussianNB': 'NB',
        'KNeighbors': 'KNN',
        'LogisticRegression': 'LR',
        'Pasquadibisceglie': 'CNN',
        'RandomForest': 'RF',
        'SVM': 'SVM',
        'Tax': 'LSTM',
        'Theis': 'MLP',
        'Taymouri': 'GAN',
        'XGBoost': 'XGB'
    }

    EVENT_LOG = {
        'Form management': 'Form-Management',
        'Helpdesk': 'Helpdesk'
    }

    plot_df.replace({'ablation': ABLATION_NAMES}, inplace=True)
    plot_df.replace({'approach': APPROACH_NAMES}, inplace=True)
    plot_df.replace({'event_log': EVENT_LOG}, inplace=True)

    min_max_df = plot_df.groupby(['ablation', 'event_log', 'approach']).agg(min_value=('value', 'min'),
                                                                            max_value=('value', 'max'),
                                                                            mean_value=('value', 'mean')).reset_index()

    min_max_df['yerr_lower'] = min_max_df['mean_value'] - min_max_df['min_value']
    min_max_df['yerr_upper'] = min_max_df['max_value'] - min_max_df['mean_value']

    def custom_barplot(data, **kws):
        ax = sns.barplot(data=data, x='ablation', y='mean_value', hue='event_log', palette='viridis', errorbar=None, **kws)

        for i, patch in enumerate(ax.patches):
            x_pos = patch.get_x() + patch.get_width() / 2
            hue_index = i % len(data['event_log'].unique())
            ax.errorbar(x=x_pos,
                        y=patch.get_height(),
                        yerr=[[data['yerr_lower'].values[hue_index]], [data['yerr_upper'].values[hue_index]]],
                        fmt='none', c='black', capsize=5)

        # Achsenbeschriftungen anpassen
        ax.set_xlabel('', fontsize=16)
        ax.set_ylabel('Relativer Macro-F1-Score-Zuwachs', fontsize=16)

        # Schriftgröße der Achsenwerte anpassen
        ax.tick_params(axis='x', labelsize=16)
        ax.tick_params(axis='y', labelsize=16)

    sns.set_theme()
    min_max_df = min_max_df.rename(columns={'approach': 'Ansatz'})
    g = sns.FacetGrid(min_max_df, col='Ansatz', col_wrap=4, height=4)
    g.map_dataframe(custom_barplot)

    g.set_titles(size=16)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)  # Platz für die Legende unten lassen

    plt.legend(
        bbox_to_anchor=(-1, -0.30),
        loc='lower center',
        borderaxespad=0,
        title=None,
        frameon=False,
        ncol=2,
        fontsize=16  # Schriftgröße der Legende ändern
    )
    # Legende hinzufügen und im unteren mittleren Bereich platzieren
    #g.add_legend()
    #g._legend.set_bbox_to_anchor((0.5, 0.1))



    plt.savefig(os.path.join(output_dir, 'ablation_study.pdf'),
                format='pdf', bbox_inches='tight')
    plt.show()

    return plot_df


if __name__ == '__main__':
    # prompt_components_analysis_absolute_gain()
    # exit(-1)
    ablations = ['no_cot', 'no_domain_knowledge_w_activities',
                 'minimalist', 'complete']
    plot_results_prediction_metrics(event_logs=['Form management', 'Helpdesk'],
                                    event_log_dirs=[r'D:\LLM_Experiments\final_ablation_study\output\GPT-4-own\ablation_gpt4_form_process_own_params_5_runs_2024-08-06_13-50-23',
                                                   r'D:\LLM_Experiments\final_ablation_study\output\GPT-4-own\ablation_helpdesk_2024-07-31_10-26-19'],
                                    ablations=ablations,
                                    prediction_metric=PBPMF1Score,
                                    output_dir=r'D:\LLM_Experiments\final_plots')
