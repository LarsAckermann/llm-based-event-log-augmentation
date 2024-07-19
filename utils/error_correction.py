import os
import typing
import json
import pm4py
import scipy as sp
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
from evaluation import evaluation

from pipelines.evaluation.steps.trace_variants_evaluation import TraceVariantsEvaluation

OUTPUT_DIR = r'D:\LLM_Experiments\cot\output'
PROMPTS = ['cot', 'lars', 'meta', 'sven', 'eda']
FULL_EVENT_LOG_OLD = pm4py.read_xes(r'D:\LLM_Experiments\cot\output\Form_Process\full_event_log.xes')
#FULL_EVENT_LOG_NEW = pm4py.read_xes(r'D:\Workspace\llm-based-event-log-augmentation\data\logs\artificial\Form_Process\form_processNew2.xes')
SCARCE_EVENT_LOG = pm4py.read_xes(r'D:\LLM_Experiments\cot\output\Form_Process\train_scarce.xes')

def get_aug_factor_from_run_name(run_name: str) -> float:
    return float(run_name.split('_')[-1])


def get_aug_type_from_file_name(file_name: str) -> str:
    return file_name.split('_')[-2]

def evaluate(output_dir: str, event_logs: typing.List[str], prompts: typing.List[str], approaches: typing.List[str], ev_full_new: pd.DataFrame, train_scarce: pd.DataFrame):
    # Get event logs
    #event_logs = os.listdir(output_dir)

    lines = []
    results_corrected = []
    for event_log in event_logs:
        for prompt in prompts:
            runs_for_prompt = os.listdir(os.path.join(output_dir, event_log, prompt))

            for run in runs_for_prompt:
                print(prompt)
                print(run)
                run_dir = os.path.join(output_dir, event_log, prompt, run)
                aug_factor = get_aug_factor_from_run_name(run)
                if(os.path.isfile(os.path.join(run_dir, 'train_aug_gpt_1.5.xes'))):
                    train_aug_log = pm4py.read_xes(os.path.join(run_dir, 'train_aug_gpt_1.5.xes'))
                else:
                    train_aug_log = pm4py.read_xes(os.path.join(run_dir, 'train_aug_eda_1.5.xes'))


                # Neu berechnen
                #step_old = TraceVariantsEvaluation(
                #    event_log_full=ev_full_old,
                #    train_scarcity=train_scarce,
                #    train_aug=[train_aug_log],
                #    augmentation_factors=[str(aug_factor)]
                #)

                #step_old.run()
                #print(step_old.trace_variants_metrics[str(aug_factor)])

                step_new = TraceVariantsEvaluation(
                    event_log_full=ev_full_new,
                    train_scarcity=train_scarce,
                    train_aug=[train_aug_log],
                    augmentation_factors=[str(aug_factor)]
                )

                step_new.run()
                #print(step_new.trace_variants_metrics[str(aug_factor)])


                #with open(os.path.join(run_dir, 'trace_variants_evaluation_metrics.json'), 'r',
                #          encoding='utf8') as f:
                #    metric_file = json.load(f)

                f1_score = step_new.trace_variants_metrics[str(aug_factor)]['F1 Score (Bestandsdaten + aug)']
                recall = step_new.trace_variants_metrics[str(aug_factor)]['Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug) [Wie viel Prozent aller validen Varianten wurden entdeckt?]']

                #f1_score_old = step_old.trace_variants_metrics[str(aug_factor)]['F1 Score (Bestandsdaten + aug)']
                #recall_old = step_old.trace_variants_metrics[str(aug_factor)][
                #    'Entdeckungsstand (Recall) aktuell (Bestandsdaten + aug) [Wie viel Prozent aller validen Varianten wurden entdeckt?]']

                #results_corrected.append([f1_score - f1_score_old, recall - recall_old])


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
    print(results_corrected)
    return plot_df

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

def plot_per_approach(plot_df: pd.DataFrame):
    sns.set_theme()

    # Berechnet die Pearson-Korrelation und fügt sie als Text zu jedem Plot hinzu
    def annotate_plot(data, **kwargs):
        x = data['data_f1_score']
        y = data['pbpm_accuracy']
        r, _ = pearsonr(x, y)  # Berechnet den Pearson-Koeffizienten
        ax = plt.gca()  # Holt den aktuellen Axes-Instanz
        ax.text(0.05, 0.95, f'Pearson r={r:.2f}', transform=ax.transAxes, va='top')


    g = sns.relplot(
        data=plot_df, x="data_f1_score", y="pbpm_accuracy",
        col="approach", hue="prompt",
        kind="scatter",
        col_wrap=4
    )

    # Über jede Achse im FacetGrid iterieren und die Regressionslinie und Annotation hinzufügen
    g.map_dataframe(sns.regplot, x="data_f1_score", y="pbpm_f1_score", scatter=False, color='gray')
    g.map_dataframe(annotate_plot)

    plt.tight_layout()
    plt.show()

APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors', 'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost' ]



res_df = evaluate(output_dir=OUTPUT_DIR, event_logs=['Form_Process'], prompts=PROMPTS, approaches=APPROACHES, ev_full_new=FULL_EVENT_LOG_OLD, train_scarce=SCARCE_EVENT_LOG)
plot_per_approach(res_df)