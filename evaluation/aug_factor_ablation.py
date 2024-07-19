import os
import typing
import pm4py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from metrics.pbpm.pbpm_metrics import PBPMF1Score
from utils import file_utils
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric




def collect_results(event_log_name: str,
                    event_log_dir: str,
                    prompts: typing.List[str],
                    approaches: typing.List[str],
                    pbpm_metric: typing.Type[AbstractPBPMMetric]) -> pd.DataFrame:
    assert 'full_event_log.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                              f'contains no full_event_log.xes file'
    assert 'train_scarce.xes' in os.listdir(event_log_dir), f'Directory {event_log_dir} ' \
                                                            f'contains no train_scarce.xes file'

    #full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))
    #scarce_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'train_scarce.xes'))

    ground_truths = pd.read_csv(os.path.join(event_log_dir, 'true_result.csv'), sep='\t')

    # Get scarce values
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

    # Get base values
    # Evaluate pbpm metric on full event log for each approach
    base_dir = os.path.join(event_log_dir, 'base')
    base_pbpm_scores = {}
    for approach in approaches:
        approach_dir = os.path.join(base_dir, approach)
        result_file = os.path.join(approach_dir, 'result.csv')
        assert os.path.isfile(result_file), f'The file {result_file} does not exist'
        predictions = pd.read_csv(result_file, sep='\t')

        base_pbpm_scores[approach] = pbpm_metric.calculate(ground_truths=ground_truths,
                                                             predictions=predictions)

    # Evaluate the different prompts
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

                for approach in approaches:
                    approach_dir = os.path.join(run_dir, approach)
                    result_file = os.path.join(approach_dir, 'result.csv')

                    assert os.path.isfile(result_file), f'The file {result_file} does not exist'

                    predictions = pd.read_csv(result_file, sep='\t')

                    pbpm_score = pbpm_metric.calculate(ground_truths=ground_truths,
                                                       predictions=predictions)

                    lines.append([
                        event_log_name, prompt, run_index, aug_method, aug_factor, approach,
                        pbpm_score
                    ])
    plot_df = pd.DataFrame(lines, columns=['event_log', 'prompt', 'run_index', 'aug_method', 'aug_factor', 'approach',
                                           'pbpm_score'])
    return plot_df, scarce_pbpm_scores, base_pbpm_scores

def plot_result(plot_df: pd.DataFrame, scarce, base):
    sns.set_theme()
    g = sns.relplot(
        data=plot_df,
        x='aug_factor', y='pbpm_score',
        kind='line', hue='prompt',
        col='approach', col_wrap=5, height=3, aspect=.8
    )

    for ax, col_name in zip(g.axes.flat, g.col_names):
        # Zeichne eine rote gestrichelte Linie bei y=0.5 und füge Beschriftung hinzu
        ax.axhline(y=base[col_name], color='red', ls='--', lw=2)
        ax.text(0.90, base[col_name] - 0.05, 'base {:.2f}'.format(base[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='red')

        # Zeichne eine blaue gestrichelte Linie bei y=0.3 und füge Beschriftung hinzu
        ax.axhline(y=scarce[col_name], color='blue', ls='--', lw=2)
        ax.text(0.90, scarce[col_name] + 0.05, 'scarce {:.2f}'.format(scarce[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='blue')


    g.set_axis_labels("Augmentation Factor", "F1 Score")
    g.fig.suptitle('Form Process')
    sns.move_legend(g, "upper left", bbox_to_anchor=(.75, .25))
    plt.tight_layout()

    plt.savefig(r'D:\augmentation_factor_ablation.svg', format='svg', bbox_inches='tight')

    plt.show()



#PBPMAccuracy
APPROACHES = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree', 'GaussianNB', 'KNeighbors',
              'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']
df, sc, base = collect_results(event_log_name='Form Process', event_log_dir=r'D:\LLM_Experiments\ablation_studies\augmentation_factor\output\Form_Process',
                prompts=['eda', 'gpt'], approaches=APPROACHES, pbpm_metric=PBPMF1Score)

plot_result(plot_df=df, scarce=sc, base=base)
print(df)