import os
import typing
import json
import scipy as sp
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr

from evaluation import evaluation

OUTPUT_DIR = r'D:\LLM_Experiments\cot\output'
PROMPTS = ['cot', 'eda']
#APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie']

#OUTPUT_DIR = r'D:\LLM_Experiments\helpdesk\output'
#PROMPTS = ['eda', 'declare_prompt']
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie',
              'DecisionTree', 'GaussianNB', 'KNeighbors', 'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost' ]


def get_aug_factor_from_run_name(run_name: str) -> float:
    return float(run_name.split('_')[-1])


def get_aug_type_from_file_name(file_name: str) -> str:
    return file_name.split('_')[-2]


def evaluate_scarce_and_base(output_dir: str, approaches: typing.List[str]):
    event_logs = os.listdir(output_dir)
    event_logs = ['Order_to_Cash_Process']
    lines = []
    for event_log in event_logs:
        scarce_dir = os.path.join(output_dir, event_log, 'scarce')
        base_dir = os.path.join(output_dir, event_log, 'base')

        for approach in approaches:
            scarce_approach_dir = os.path.join(scarce_dir, approach)
            base_approach_dir = os.path.join(base_dir, approach)

            scores_per_approach_scarce = evaluation.evaluate(
                labeled_file=os.path.join(output_dir, event_log, 'true_result.csv'),
                prediction_file=os.path.join(scarce_approach_dir, 'result.csv'),
                metrics=['Accuracy', 'F1Score'])

            scores_per_approach_base = evaluation.evaluate(
                labeled_file=os.path.join(output_dir, event_log, 'true_result.csv'),
                prediction_file=os.path.join(base_approach_dir, 'result.csv'),
                metrics=['Accuracy', 'F1Score'])

            lines.append([
                event_log, 'without', 'scarce', 'no', approach,
                scores_per_approach_scarce['accuracy'], scores_per_approach_scarce['f1-score-macro'],
                -1.0, -1.0
            ])

            lines.append([
                event_log, 'without', 'base', 'no', approach,
                scores_per_approach_base['accuracy'], scores_per_approach_base['f1-score-macro'],
                -1.0, -1.0
            ])
    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'aug_factor', 'aug_type', 'approach', 'pbpm_accuracy',
                                           'pbpm_f1_score', 'data_f1_score', 'data_recall'])
    #print(plot_df)
    return plot_df







def evaluate(output_dir: str, prompts: typing.List[str], approaches: typing.List[str]):
    # Get event logs
    event_logs = os.listdir(output_dir)
    event_logs = ['Order_to_Cash_Process']

    lines = []
    for event_log in event_logs:
        for prompt in prompts:
            runs_for_prompt = os.listdir(os.path.join(output_dir, event_log, prompt))

            for run in runs_for_prompt:
                run_dir = os.path.join(output_dir, event_log, prompt, run)
                aug_factor = get_aug_factor_from_run_name(run)

                with open(os.path.join(run_dir, 'trace_variants_evaluation_metrics.json'), 'r',
                          encoding='utf8') as f:
                    metric_file = json.load(f)
                f1_score = metric_file[str(aug_factor)]['F1 Score (Bestandsdaten + aug)']
                recall = metric_file[str(aug_factor)]['Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug) [Wie viel Prozent aller validen Varianten wurden entdeckt?]']


                files = [x for x in os.listdir(run_dir) if x.startswith('train_aug')]
                if len(files) > 0:
                    aug_type = get_aug_type_from_file_name(files[0])
                else:
                    raise ValueError('Incomplete file train_aug not found')

                for approach in approaches:
                    scores_per_approach = evaluation.evaluate(
                        labeled_file=os.path.join(output_dir, event_log, 'true_result.csv'),
                        prediction_file=os.path.join(run_dir, approach, 'result.csv'),
                        metrics=['Accuracy', 'F1Score'])

                    lines.append([
                        event_log, prompt, aug_factor, aug_type, approach,
                        scores_per_approach['accuracy'], scores_per_approach['f1-score-macro'],
                        f1_score, recall
                    ])
    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'aug_factor', 'aug_type', 'approach', 'pbpm_accuracy',
                                 'pbpm_f1_score', 'data_f1_score', 'data_recall'])
    #print(plot_df)
    return plot_df

def plot_per_approach(plot_df: pd.DataFrame):
    sns.set_theme()

    # Berechnet die Pearson-Korrelation und fügt sie als Text zu jedem Plot hinzu
    def annotate_plot(data, **kwargs):
        x = data['data_f1_score']
        y = data['pbpm_f1_score']
        r, _ = pearsonr(x, y)  # Berechnet den Pearson-Koeffizienten
        ax = plt.gca()  # Holt den aktuellen Axes-Instanz
        ax.text(0.05, 0.95, f'Pearson r={r:.2f}', transform=ax.transAxes, va='top')


    g = sns.relplot(
        data=plot_df, x="data_f1_score", y="pbpm_f1_score",
        col="approach", hue="prompt",
        kind="scatter",
        col_wrap=4
    )

    # Über jede Achse im FacetGrid iterieren und die Regressionslinie und Annotation hinzufügen
    g.map_dataframe(sns.regplot, x="data_f1_score", y="pbpm_f1_score", scatter=False, color='gray')
    g.map_dataframe(annotate_plot)

    plt.tight_layout()
    plt.show()




def plot(plot_df: pd.DataFrame):
    sns.set_theme()
    sns.scatterplot(data=plot_df, x="data_f1_score", y="pbpm_accuracy", hue="approach", style="prompt")
    r, p = sp.stats.pearsonr(x=plot_df["data_f1_score"].values, y=plot_df["pbpm_accuracy"].values)
    ax = plt.gca()
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)

    import numpy as np
    m, b = np.polyfit(plot_df["data_f1_score"].values, plot_df["pbpm_accuracy"].values, 1)
    X_plot = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
    plt.plot(X_plot, m * X_plot + b, '-')
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.show()


def plot_pbpm_evaluation(plot_df: pd.DataFrame):
    sns.set_theme()
    g = sns.FacetGrid(plot_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='aug_factor', y='pbpm_f1_score', hue='prompt', palette='viridis', order=['scarce', 1.5, 'base'] )

    g.add_legend()  # Fügt eine Legende hinzu
    g.set_axis_labels("Augmentation Factor", "f1-Score")
    plt.subplots_adjust(top=0.9)

    plt.tight_layout()
    plt.show()

def add_lines(ax):
        # Zeichnet eine rote gestrichelte Linie für "base"
        ax.axhline(y=0.5, color='red', ls='--', lw=2)

        # Zeichnet eine blaue gestrichelte Linie für "scarce"
        ax.axhline(y=0.3, color='blue', ls='--', lw=2)
        #ax.text(0.95, 0.3, 'scarce', transform=ax.get_yaxis_transform(),
         #       ha='right', va='center', color='blue')


def plot_pbpm_evaluation_v2(plot_df: pd.DataFrame):
    approaches = plot_df['approach'].unique()
    scarce_scores = {a: 0.0 for a in approaches}
    base_scores = {a: 0.0 for a in approaches}

    for approach in approaches:
        current_df = plot_df.loc[(plot_df['approach'] == approach) & (plot_df['aug_factor'] == 'scarce')]
        if len(current_df) == 1:
            scarce_scores[approach] = current_df.iloc[0]['pbpm_f1_score']

    for approach in approaches:
        current_df = plot_df.loc[(plot_df['approach'] == approach) & (plot_df['aug_factor'] == 'base')]
        if len(current_df) == 1:
            base_scores[approach] = current_df.iloc[0]['pbpm_f1_score']

    print(scarce_scores)
    print(base_scores)

    plott_df = plot_df[plot_df['aug_factor'] == 1.5]
    print(plott_df)

    sns.set_theme()
    g = sns.FacetGrid(plott_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='prompt', y='pbpm_f1_score', palette='viridis')

    g.add_legend()  # Fügt eine Legende hinzu
    g.set_axis_labels("Strategy", "F1 Score")

    # Funktion, um Linien und Beschriftungen zu jedem Facet hinzuzufügen
    print(g.col_names)
    for ax, col_name in zip(g.axes.flat, g.col_names):
        # Zeichne eine rote gestrichelte Linie bei y=0.5 und füge Beschriftung hinzu
        ax.axhline(y=base_scores[col_name], color='red', ls='--', lw=2)
        ax.text(0.90, base_scores[col_name]+ 0.05, 'base {:.2f}'.format(base_scores[col_name]), transform=ax.get_yaxis_transform(), ha='right', va='center', color='red')

        # Zeichne eine blaue gestrichelte Linie bei y=0.3 und füge Beschriftung hinzu
        ax.axhline(y=scarce_scores[col_name], color='blue', ls='--', lw=2)
        ax.text(0.90, scarce_scores[col_name] + 0.05, 'scarce {:.2f}'.format(scarce_scores[col_name]), transform=ax.get_yaxis_transform(), ha='right', va='center', color='blue')

    plt.subplots_adjust(top=0.9)
    g.fig.suptitle('Order to Cash Process')
    plt.tight_layout()
    plt.savefig(r'D:\order_to_cash_simple.svg', format='svg', bbox_inches='tight')
    plt.show()


df_1 = evaluate(OUTPUT_DIR, PROMPTS, APPROACHES)
df_2 = evaluate_scarce_and_base(OUTPUT_DIR, APPROACHES)

df_c = pd.concat([df_1, df_2], ignore_index=True)
pd.set_option('display.max_columns', None)

#plot_per_approach(df_1)

#print(df_c)
dfc = df_c[df_c['event_log'] == 'Order_to_Cash_Process']
#print(dfc)
plot_pbpm_evaluation_v2(dfc)
