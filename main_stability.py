import json
import typing
import os
import pandas as pd
import pm4py
import seaborn as sns
import matplotlib.pyplot as plt

from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


def get_best_params(optuna_best: typing.Dict):
    augmentation_factor = optuna_best['best_params']['augmentation_factor']
    history = optuna_best['best_params']['history']
    temperature = optuna_best['best_params']['temperature']

    return augmentation_factor, history, temperature

def get_first_part(title: str):
    return title.split('aug')[0]


def optuna_best_intrinsic_evaluation(event_log: str, event_log_dir: str, excluded_llms: typing.List[str]):
    full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))
    llms = [d for d in os.listdir(event_log_dir)
            if os.path.isdir(os.path.join(event_log_dir, d))]

    lines = []
    for llm in llms:
        if llm not in excluded_llms:
            llm_dir = os.path.join(event_log_dir, llm)
            hpo_runs = os.listdir(llm_dir)

            for hpo_run in hpo_runs:
                hpo_run_dir = os.path.join(llm_dir, hpo_run)

                if os.path.exists(os.path.join(hpo_run_dir, 'optuna_best.json')):
                    with open(os.path.join(hpo_run_dir, 'optuna_best.json'), 'r', encoding='utf8') as log:
                        optuna_best = json.load(log)

                    trials = [d for d in os.listdir(hpo_run_dir)
                              if os.path.isdir(os.path.join(hpo_run_dir, d))]
                    if len(trials) > 1:
                        prefix = get_first_part(trials[0])

                        augmentation_factor, history, temperature = get_best_params(optuna_best)
                        hist = 'yes' if history == -1 else 'no'
                        best_run_folder_name = f'{prefix}aug_{augmentation_factor}_temp_{temperature}_hist_{hist}'

                        files = [d for d in os.listdir(os.path.join(hpo_run_dir, best_run_folder_name))
                                 if d.startswith('train_aug')]

                        if len(files) == 1:
                            augmented_event_log = pm4py.read_xes(
                                os.path.join(hpo_run_dir, best_run_folder_name, files[0]))
                            # Intrinsische Metriken berechnen
                            tv_f1_score = TraceVariantF1Score.calculate(full_event_log, augmented_event_log)
                            prefix_f1_score = PrefixF1Score.calculate(full_event_log, augmented_event_log)
                            suffix_f1_score = SuffixF1Score.calculate(full_event_log, augmented_event_log)

                            lines.append([event_log, llm, hpo_run, TraceVariantF1Score.get_name(), tv_f1_score])
                            lines.append([event_log, llm, hpo_run, PrefixF1Score.get_name(), prefix_f1_score])
                            lines.append([event_log, llm, hpo_run, SuffixF1Score.get_name(), suffix_f1_score])
                else:
                    lines.append([event_log, llm, hpo_run, TraceVariantF1Score.get_name(), -1.0])
                    lines.append([event_log, llm, hpo_run, PrefixF1Score.get_name(), -1.0])
                    lines.append([event_log, llm, hpo_run, SuffixF1Score.get_name(), -1.0])

    plot_df = pd.DataFrame(lines, columns=['Event Log', 'LLM', 'hpo_run', 'metric', 'value'])
    plot_df.to_csv(fr'D:\intrinsic_optuna_best_{event_log}.csv', encoding='utf-8', sep='\t')
    print(plot_df)
    return plot_df





def stability_only_best(result_file_path: str, excluded_llms: typing.List[str], excluded_logs: typing.List[str]):
    event_log_names = {
        'Form Process': 'Form-Management',
        'Helpdesk': 'Helpdesk',
        'Sepsis': 'Sepsis',
        'Order to Cash Process': 'Order-to-Cash'
    }

    with open(result_file_path, 'r', encoding='utf8') as log:
        results = json.load(log)

    lines = []
    for llm in results.keys():
        if llm not in excluded_llms:
            for event_log in results[llm].keys():
                if event_log != f'{llm}_overall' and event_log not in excluded_logs:
                    lines.append([llm, event_log, results[llm][event_log]['successful'],
                                  results[llm][event_log]['failures']])

    plot_df = pd.DataFrame(lines, columns=['LLM', 'Event Log', 'successful', 'failures'])
    plot_df['success_ratio'] = plot_df['successful'] / (plot_df['successful'] + plot_df['failures'])
    plot_df['failure_ratio'] = plot_df['failures'] / (plot_df['successful'] + plot_df['failures'])

    plot_df.replace({"Event Log": event_log_names}, inplace=True)
    llm_rename_map = {
        'Claude': 'Claude',
        'GPT-4': 'GPT-4',
        'GPT-4o': 'GPT-4o',
        'Qwen': 'Qwen',
        'Llama-3.1_405B': 'Llama 3.1'
    }

    plot_df['LLM'] = plot_df['LLM'].replace(llm_rename_map)

    sns.set_theme()

    # Adjusting the pivot call to use keyword arguments to avoid the TypeError
    heatmap_data = plot_df.pivot(index="LLM", columns="Event Log", values="success_ratio")

    # Creating the heatmap again
    plt.figure(figsize=(10, 6))
    ax = sns.heatmap(heatmap_data, annot=True, cmap="RdYlGn", cbar=True, vmin=0, vmax=1)
    ax.set_xlabel("Ereignisprotokoll", fontsize=13)
    ax.set_ylabel("Großes Sprachmodell", fontsize=13)

    ax.tick_params(axis='x', labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    plt.tight_layout()
    plt.savefig(r'D:\success_ratio.pdf')
    plt.show()

    print(plot_df)


def optuna_best_intrinsic_table(result_dir: str):
    event_logs = os.listdir(result_dir)
    all_plots = []
    for event_log in event_logs:
        all_plots.append(pd.read_csv(os.path.join(result_dir, event_log), encoding='utf-8', sep='\t', index_col=[0]))

    all_df = pd.concat(all_plots, ignore_index=True)
    print(all_df)

    pivoted_df = all_df.pivot(index=['Event Log', 'metric'], columns=['LLM'], values='value')
    styled = pivoted_df.style.format(precision=3)

    styled.to_latex(os.path.join(result_dir, 'table.tex'), hrules=True)

    all_df.to_csv(os.path.join(result_dir, 'all.csv'), encoding='utf-8', sep='\t')



if __name__ == '__main__':
    stability_only_best(r'D:\failures.json', ['Yi-Large'], excluded_logs=['old'])
    exit(-1)


    optuna_best_intrinsic_table(r'D:\LLM_Experiments\optuna_best')
    exit(-1)

    sepsis_plot_df = optuna_best_intrinsic_evaluation(event_log='Sepsis',
                                                      event_log_dir=r'D:\LLM_Experiments\final\input\Sepsis',
                                                      excluded_llms=['Yi-Large'])
    exit(-1)

    form_plot_df = optuna_best_intrinsic_evaluation(event_log='Form management',
                                     event_log_dir=r'D:\LLM_Experiments\final\input\Form_Process',
                                     excluded_llms=['Yi-Large'])
    helpdesk_plot_df = optuna_best_intrinsic_evaluation(event_log='Helpdesk',
                                     event_log_dir=r'D:\LLM_Experiments\final\input\Helpdesk',
                                     excluded_llms=['Yi-Large'])
    order_to_cash_plot_df = optuna_best_intrinsic_evaluation(event_log='Order to cash',
                                     event_log_dir=r'D:\LLM_Experiments\final\input\Order_to_Cash_Process',
                                     excluded_llms=['Yi-Large'])







