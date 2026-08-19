import seaborn as sns
import pandas as pd
import os
import re
import typing
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from figures.data_performance.eda_data_performance import get_baseline_values
from figures.data_performance.llm_data_performance import get_llm_scores
from figures.data_performance.scarcity_performance import get_scarcity_scores
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixRecall, PrefixPrecision, PrefixF1Score
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score, SuffixPrecision, SuffixRecall
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.data.trace_variant_metrics.trace_variant_precision import TraceVariantPrecision
from metrics.data.trace_variant_metrics.trace_variant_recall import TraceVariantRecall


def plot_barplot(data_df: pd.DataFrame):
    sns.set_theme()
    g = sns.FacetGrid(data_df, col='event_log', row='metric',
                      height=4)

    g.map_dataframe(sns.barplot, x='llm', y='value', palette='viridis')

    plt.tight_layout()
    plt.show()


def get_event_log_and_metric(input_string: str):
    match = re.search(r"Metrik = (?P<metric>.*?) \| Ereignisprotokoll = (?P<event_log>.*)", input_string)

    if match:
        metric = match.group('metric')
        event_log = match.group('event_log')
        return metric, event_log
    else:
        raise Exception('Invalid string')

def plot(llm_data: pd.DataFrame, eda_data: pd.DataFrame, scarcity_data: pd.DataFrame, metrics: typing.List[str],
         output_dir: str, title: str, file_name: str):
    plt.figure()
    sns.set_theme()


    llm_rename_map = {
        'Claude': 'Claude',
        'GPT-4': 'GPT-4',
        'GPT-4o': 'GPT-4o',
        'Qwen': 'Qwen',
        'Llama_3.1_405B': 'Llama 3.1'
    }

    event_log_names = {
        'Form_Process': 'Form-Management',
        'Helpdesk': 'Helpdesk',
        'Sepsis': 'Sepsis',
        'Order_to_Cash_Process': 'Order-to-Cash'
    }

    metric_names = {
        'Trace Variant Recall': 'Prozessausführungsvarianten-Recall',
        'Trace Variant Precision': 'Prozessausführungsvarianten-Präzision',
        'Trace Variant F1 Score': 'Prozessausführungsvarianten-F1-Score',
        'Prefix Recall': 'Präfix-Recall',
        'Prefix Precision': 'Präfix-Präzision',
        'Prefix F1 Score': 'Präfix-F1-Score',
        'Suffix Recall': 'Suffix-Recall',
        'Suffix Precision': 'Suffix-Präzision',
        'Suffix F1 Score': 'Suffix-F1-Score'
    }

    scarcity_data['event_log'] = scarcity_data['event_log'].replace(event_log_names)
    scarcity_data['metric'] = scarcity_data['metric'].replace(metric_names)
    scarcity_scores = get_scarcity_scores(scarcity_data)



    def add_hline_based_on_title(**kwargs):
        ax = plt.gca()  # Aktuelle Achse
        title = ax.get_title()
        print(title)
        metric, log = get_event_log_and_metric(title)
        print(log)
        print(scarcity_scores[log])

        hline_value = scarcity_scores[log][metric]['mean']
        if hline_value is not None:
            ax.axhline(y=hline_value, color='red', linestyle='--')

    llm_data_filtered = llm_data[['event_log', 'llm', 'metric', 'value']].copy()
    llm_data_filtered['metric'] = llm_data_filtered['metric'].replace(metric_names)

    llm_data_filtered = llm_data_filtered[llm_data_filtered['metric'].isin(metrics)]
    llm_data_filtered['llm'] = llm_data_filtered['llm'].replace(llm_rename_map)
    llm_data_filtered['event_log'] = llm_data_filtered['event_log'].replace(event_log_names)

    eda_data_filtered = eda_data[['event_log', 'metric', 'value']].copy()
    eda_data_filtered['metric'] = eda_data_filtered['metric'].replace(metric_names)
    eda_data_filtered['event_log'] = eda_data_filtered['event_log'].replace(event_log_names)

    eda_data_filtered = eda_data_filtered[eda_data_filtered['metric'].isin(metrics)]
    eda_data_filtered['llm'] = 'einfache DA'

    data_df = pd.concat([llm_data_filtered, eda_data_filtered], ignore_index=True)

    # Berechnung der Min-Max-Werte pro 'llm' und 'event_log' Kombination
    error_df = data_df.groupby(['llm', 'event_log', 'metric']).agg(
        min_value=('value', 'min'),
        max_value=('value', 'max'),
        mean_value=('value', 'mean')
    ).reset_index()


    # Funktion zum Plotten der Balken mit Min-Max-Fehlerbalken
    def plot_with_min_max_error(data, **kwargs):
        sns.barplot(data=data, x='llm', y='mean_value', color="#5975A4")
        for i in range(data.shape[0]):
            plt.errorbar(x=i, y=data['mean_value'].iloc[i],
                         yerr=[[data['mean_value'].iloc[i] - data['min_value'].iloc[i]],
                               [data['max_value'].iloc[i] - data['mean_value'].iloc[i]]],
                         fmt='none', c='black', capsize=5)

    error_df = error_df.rename(columns={
        'metric': 'Metrik',
        'event_log': 'Ereignisprotokoll'
    })
    # FacetGrid definieren
    g = sns.FacetGrid(error_df, col='Ereignisprotokoll', row='Metrik', height=4)

    # Min-Max-Balkenplot auf die FacetGrid anwenden
    g.map_dataframe(plot_with_min_max_error)

    # Rotieren der x-Labels
    for ax in g.axes.flat:
        for label in ax.get_xticklabels():
            label.set_rotation(60)
    g.map(add_hline_based_on_title)

    for ax in g.axes.flat:
        title = ax.get_title()
        new_title = title.replace(' | ', ' |\n ')  # Beispiel: ersetze Leerzeichen durch Zeilenumbruch
        ax.set_title(new_title)

    # Achsenbeschriftungen hinzufügen
    g.set_axis_labels("Großes Sprachmodell", "Wert", fontsize=13)

    # Titel für den gesamten Plot hinzufügen
    #g.fig.suptitle(title, fontsize=16)


    # Layout anpassen
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f'{file_name}.pdf'), format='pdf', bbox_inches='tight')


    # Diagramm anzeigen
    plt.show()



def precision_vs_recall_plot_new(llm_data: pd.DataFrame, precision_recall_pairs: list, output_dir: str):
    sns.set_theme()

    num_plots = len(precision_recall_pairs)
    cols = 2
    rows = (num_plots + cols - 1) // cols  # korrekt aufrunden

    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 4), constrained_layout=True)
    axes = axes.flatten()

    # Falls ein freier Plot-Slot übrig ist, diesen für die Legende reservieren
    legend_ax = None
    if num_plots < len(axes):
        legend_ax = axes[num_plots]
        legend_ax.axis('off')

    for i, (precision_metric, recall_metric) in enumerate(precision_recall_pairs):
        ax = axes[i]

        llm_data_filtered = llm_data[['event_log', 'llm', 'metric', 'augmentation_factor', 'value']].copy()
        llm_data_filtered = llm_data_filtered[
            llm_data_filtered['metric'].isin([precision_metric.get_name(), recall_metric.get_name()])
        ]
        name_mapping = {
            precision_metric.get_name(): precision_metric.get_de_name(),
            recall_metric.get_name(): recall_metric.get_de_name()
        }
        llm_data_filtered['metric'] = llm_data_filtered['metric'].replace(name_mapping)

        palette = sns.color_palette("viridis", n_colors=2)

        sns.scatterplot(
            data=llm_data_filtered,
            x='augmentation_factor',
            y='value',
            hue='metric',
            ax=ax,
            palette=palette,
            marker='o',
            s=50
        )

        polynomial_degrees = {
            recall_metric.get_de_name(): 1,
            precision_metric.get_de_name(): 2,
        }

        for metric, degree in polynomial_degrees.items():
            subset = llm_data_filtered[llm_data_filtered['metric'] == metric].sort_values(by='augmentation_factor')
            if subset.empty:
                continue  # Schutz gegen leere Daten

            p = np.polyfit(subset['augmentation_factor'], subset['value'], degree)
            poly = np.poly1d(p)
            xs = np.linspace(subset['augmentation_factor'].min(), subset['augmentation_factor'].max(), 1000)
            ax.plot(xs, poly(xs),
                    label=f'Polynomieller Fit (Grad {degree}) - {metric}',
                    color=palette[list(polynomial_degrees.keys()).index(metric)])

        ax.set_xlabel('Augmentierungsfaktor', fontsize=13)
        ax.set_ylabel('Wert', fontsize=13)
        ax.tick_params(axis='both', labelsize=10)
        ax.set_title(f'{precision_metric.get_de_name()} vs. \n{recall_metric.get_de_name()}', fontsize=15)

        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # Gemeinsame Legende im reservierten Achsenfeld
    if legend_ax:
        handles, labels = ax.get_legend_handles_labels()
        legend_ax.legend(handles, labels, loc='center', frameon=False, ncol=1)

    plt.savefig(os.path.join(output_dir, 'precision_vs_recall_plots.pdf'), format='pdf', bbox_inches='tight')
    plt.show()

def precision_vs_recall_plot(llm_data: pd.DataFrame, precision_metric: AbstractDataMetric, recall_metric: AbstractDataMetric,
                             output_dir: str):
    plt.figure()
    sns.set_theme()

    llm_data_filtered = llm_data[['event_log', 'llm', 'metric', 'augmentation_factor', 'value']].copy()
    llm_data_filtered = llm_data_filtered[llm_data_filtered['metric'].isin([precision_metric.get_name(),
                                                                            recall_metric.get_name()])]

    sns.scatterplot(data=llm_data_filtered, x='augmentation_factor', y='value', hue='metric')

    polynomial_degrees = {
        recall_metric.get_name(): 1,  # Ersetze 'metric_1' durch den tatsächlichen Namen
        precision_metric.get_name(): 2,  # Ersetze 'metric_2' durch den tatsächlichen Namen
        # Füge hier weitere metric-Werte mit ihren entsprechenden Graden hinzu
    }

    # Polynomieller Fit für jeden hue-Wert
    for metric, degree in polynomial_degrees.items():
        subset = llm_data_filtered[llm_data_filtered['metric'] == metric]

        # Sortieren nach augmentation_factor
        subset = subset.sort_values(by='augmentation_factor')

        # Anwenden des Polynomiellen Fits mit dem spezifischen Grad
        p = np.polyfit(subset['augmentation_factor'], subset['value'], degree)
        poly = np.poly1d(p)

        # Erstellen der x-Werte für den Fit
        xs = np.linspace(subset['augmentation_factor'].min(), subset['augmentation_factor'].max(), 1000)

        # Plotten des Polynomiellen Fits
        plt.plot(xs, poly(xs), label=f'Polynomial Fit (Degree {degree}) - {metric}')

    plt.legend()
    #g.set_axis_labels("Augmentation Factor", "Value")
    plt.xlabel('Augmentation Factor')  # X-Achsenbeschriftung
    plt.ylabel('Value')  # Y-Achsenbeschriftung
    plt.title(f'{precision_metric.get_name()}_vs_{recall_metric.get_name()}')  # Titel des Plots
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f'{precision_metric.get_name()}_vs_{recall_metric.get_name()}.pdf'), format='pdf', bbox_inches='tight')

    plt.show()



if __name__ == '__main__':
    EVALUATION_DIR = r'D:\\'
    eda_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'eda_data_performance.csv'), encoding='utf8', sep='\t')
    scarcity_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'scarcity_data_performance.csv'), encoding='utf8', sep='\t')
    llm_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'llm_data_performance.csv'), encoding='utf8', sep='\t')

    tv_metrics = [TraceVariantRecall.get_de_name(), TraceVariantPrecision.get_de_name(),
                         TraceVariantF1Score.get_de_name()]

    prefix_metrics = [PrefixRecall.get_de_name(), PrefixPrecision.get_de_name(), PrefixF1Score.get_de_name()]
    suffix_metrics = [SuffixRecall.get_de_name(), SuffixPrecision.get_de_name(), SuffixF1Score.get_de_name()]

    OUTPUT_DIR = r'D:\LLM_Experiments\final_plots\data_quality'
    plot(llm_df, eda_df, scarcity_df, tv_metrics, OUTPUT_DIR, 'Prozessausführungsvariantenmetriken', 'trace_variant_metrics')
    #exit(-1)
    plot(llm_df, eda_df, scarcity_df, prefix_metrics, OUTPUT_DIR, 'Präfixmetriken', 'prefix_metrics')

    plot(llm_df, eda_df, scarcity_df, suffix_metrics, OUTPUT_DIR, 'Suffixmetriken', 'suffix_metrics')
    exit(-1)
    #precision_vs_recall_plot(llm_data=llm_df, precision_metric=TraceVariantPrecision, recall_metric=TraceVariantRecall,
    #                         output_dir=OUTPUT_DIR)
    #precision_vs_recall_plot(llm_data=llm_df, precision_metric=SuffixPrecision, recall_metric=SuffixRecall,
    #                         output_dir=OUTPUT_DIR)
    #precision_vs_recall_plot(llm_data=llm_df, precision_metric=PrefixPrecision, recall_metric=PrefixRecall,
    #                         output_dir=OUTPUT_DIR)

    pairs = [(TraceVariantPrecision, TraceVariantRecall), (PrefixPrecision, PrefixRecall), (SuffixPrecision, SuffixRecall)]
    precision_vs_recall_plot_new(llm_data=llm_df, precision_recall_pairs=pairs, output_dir=OUTPUT_DIR)

    exit(-1)
    scarcity_scores = get_scarcity_scores(scarcity_df)
    eda_scores = get_baseline_values(eda_df)
    llm_scores = get_llm_scores(llm_df)