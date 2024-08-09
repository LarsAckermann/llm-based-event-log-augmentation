import os
import shutil
import typing
import pandas as pd
import argparse
import yaml
import pm4py
import seaborn as sns
from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from executor.job import Job
from executor.job_executor import JobExecutor
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score
from model.approach import Approach
from pathlib import Path
import matplotlib.pyplot as plt

PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


# python -m main_experiments --local --determinism


def get_parser() -> argparse.ArgumentParser:
    """
        Create argument parser and return parser.

        Returns:
        parser
    """

    parser = argparse.ArgumentParser(description='LLM Based Event Log Augmentation - PBPM Evaluation')
    parser.add_argument('--input_dir', type=str, required=False)
    parser.add_argument('--output_dir', type=str, required=False)
    parser.add_argument('--local',
                        action=argparse.BooleanOptionalAction)
    parser.add_argument('--determinism',
                        action=argparse.BooleanOptionalAction)

    return parser


def copy_base_files(input_dir: str, output_dir: str):
    files_to_copy = ['full_event_log.xes', 'scarce_event_log.xes', 'test.xes', 'test_pref.xes',
                     'test_suf.xes', 'train_base.xes', 'true_result.csv']
    for file in files_to_copy:
        shutil.copy(src=os.path.join(input_dir, file),
                    dst=os.path.join(output_dir, file))


def run_prompt_component_analysis(input_dir: str, approaches: typing.List[Approach], ablations: typing.List[str], output_dir: str,
                                  determinism: DeterminismMode = None):
    prompts = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]

    copy_base_files(input_dir, output_dir)

    jobs = []

    for prompt in ablations:
        os.makedirs(os.path.join(output_dir, prompt), exist_ok=True)
        prompt_dir = os.path.join(input_dir, prompt)

        runs = [d for d in os.listdir(prompt_dir) if os.path.isdir(os.path.join(prompt_dir, d))]

        for run in runs:
            os.makedirs(os.path.join(output_dir, prompt, run), exist_ok=True)
            for approach in approaches:
                approach_dir = os.path.join(output_dir, prompt, run, approach.name)
                os.makedirs(approach_dir, exist_ok=True)

                files = [d for d in os.listdir(os.path.join(prompt_dir, run)) if d.startswith('train_aug')]

                if len(files) == 1:
                    shutil.copy(src=os.path.join(prompt_dir, run, files[0]),
                                dst=os.path.join(output_dir, prompt, run, files[0]))

                    jobs.append(Job(
                        approach=approach,
                        dataset='',
                        path_training_file=os.path.join(prompt_dir, run, files[0]),
                        path_test_file=os.path.join(input_dir, 'test_pref.xes'),
                        path_complete_log=os.path.join(input_dir, 'full_event_log.xes'),
                        job_directory=approach_dir,
                        metadata={},
                        determinism=determinism
                    ))
                else:
                    print(f'WARNING: {os.path.join(prompt_dir, run)} contains no augmented file')
    job_dir = os.path.join(output_dir, '.jobs')
    os.makedirs(job_dir, exist_ok=True)
    executor = JobExecutor(job_dir, jobs, verbose=True)
    executor.run()

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

def get_gpt_4_values_for_event_log(output_dir: str, prediction_metric: AbstractPBPMMetric,
                                   data_metric: AbstractDataMetric, event_log: str,
                                   ground_truth_file_path: str,
                                   full_event_log_path: str):
    labels_df = pd.read_csv(ground_truth_file_path, sep='\t')
    full_event_log = pm4py.read_xes(full_event_log_path)
    trials = os.listdir(output_dir)

    lines = []
    for trial in trials:
        trial_dir = os.path.join(output_dir, trial)
        approaches = [d for d in os.listdir(trial_dir) if os.path.isdir(os.path.join(trial_dir, d))]

        files = [d for d in os.listdir(trial_dir) if d.startswith('train_aug')]

        if len(files) == 1:
            try:
                augmented_event_log = pm4py.read_xes(os.path.join(trial_dir, files[0]))

                # Calculate data metric
                data_value = data_metric.calculate(full_event_log, augmented_event_log)
                for approach in approaches:
                    approach_dir = os.path.join(trial_dir, approach)

                    if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                        pred_value = prediction_metric.calculate(ground_truths=labels_df,
                                                                 predictions=predictions_df)
                        lines.append([event_log, 'complete', trial, approach, pred_value, data_value])
            except:
                print('Invalid xes')

    plot_df = pd.DataFrame(lines, columns=['event_log', 'ablation', 'run', 'approach', 'pred_value', 'data_value'])
    return plot_df


def plot_results_prediction_metrics(event_log: str, event_log_dir: str, prediction_metric: AbstractPBPMMetric):
    ablations = ['no_cot', 'no_domain_knowledge_w_activities', 'complete', 'minimalist']

    #ablations = ['no_cot', 'no_domain_knowledge_w_activities',
    #             'no_event_log_description', 'no_format_description', 'complete']
    ground_truth_file = pd.read_csv(os.path.join(event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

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

                    pred_value = prediction_metric.calculate(ground_truths=ground_truth_file, predictions=result_file)
                    lines.append([event_log, ablation, run, approach, prediction_metric.get_name(), pred_value])
    all_df = pd.DataFrame(lines, columns=['Event Log', 'Ablation', 'run', 'approach', 'metric', prediction_metric.get_name()])

    ablation_names = {
        'no_cot': 'COT',
        'no_domain_knowledge': 'DOM',
        'no_event_log_description': 'DESCR',
        'not_format_description': 'FORMAT',
        'no_domain_knowledge_w_activities': 'DOM-ACT',
        'complete': 'ALL'
    }
    all_df.replace({'Ablation': ablation_names}, inplace=True)



    all_df.to_csv(r'D:\temp_ablation_prediction', encoding='utf-8', sep='\t')
    print(all_df)

    #TODO: man muss eigentlich scarce abziehen. Weil schlechter als Scarce kann es ja kaum werden. Im Endeffekt dürfte man
    # die Veränderung nur auf den Gain messen

    sns.set_theme()
    g = sns.FacetGrid(all_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='Ablation', y=prediction_metric.get_name(), hue='Event Log', palette='viridis')

    g.add_legend()  # Fügt eine Legende hinzu

    #for ax in g.axes.flat:
    #    ax.set_xticklabels(ax.get_xticklabels(), rotation=90)

    plt.tight_layout()
    plt.show()


    return all_df


def plot_results_data_metrics(event_log: str, event_log_dir: str, data_metric: AbstractDataMetric):
    ablations = ['no_cot', 'no_domain_knowledge_w_activities',
                 'no_event_log_description', 'no_format_description', 'complete']

    full_event_log = pm4py.read_xes(os.path.join(event_log_dir, 'full_event_log.xes'))

    lines = []
    for ablation in ablations:
        ablation_dir = os.path.join(event_log_dir, ablation)

        runs = [d for d in os.listdir(ablation_dir) if os.path.isdir(os.path.join(ablation_dir, d))]

        for run in runs:
            run_dir = os.path.join(ablation_dir, run)
            files = [d for d in os.listdir(run_dir) if d.startswith('train_aug')]

            if len(files) == 1:
                augmented_event_log = pm4py.read_xes(os.path.join(run_dir, files[0]))
                data_value = data_metric.calculate(full_event_log, augmented_event_log)
                lines.append([event_log, ablation, run, data_metric.get_name(), data_value])

    all_df = pd.DataFrame(lines, columns=['Event Log', 'Prompt Part', 'run', 'metric', 'value'])
    all_df.to_csv(r'D:\temp_ablation_intrinsic', encoding='utf-8', sep='\t')
    return all_df



def plot_ablation_study(data_df: pd.DataFrame):
    sns.set_theme()
    g = sns.barplot(data_df, x='Prompt Part', y='value', hue='Event Log', palette='viridis')

    plt.tight_layout()
    plt.show()



def plot_results(output_dir: str, prediction_metric: AbstractPBPMMetric, data_metric: AbstractDataMetric):
    ablations = ['no_cot', 'no_domain_knowledge_w_activities',
                 'no_event_log_description', 'no_format_description', 'complete']
    event_logs = os.listdir(output_dir)

    lines = []
    for event_log in event_logs:
        ground_truth_file_path = os.path.join(output_dir, event_log, 'true_result.csv')
        full_event_log = pm4py.read_xes(os.path.join(output_dir, event_log, 'full_event_log.xes'))
        labels_df = pd.read_csv(ground_truth_file_path, sep='\t')

        for ablation in ablations:
            ablation_dir = os.path.join(output_dir, event_log, ablation)
            runs = os.listdir(ablation_dir)

            for run in runs:
                run_dir = os.path.join(ablation_dir, run)
                approaches = os.listdir(run_dir)

                files = [d for d in os.listdir(run_dir) if d.startswith('train_aug')]

                if len(files) == 1:
                    try:
                        augmented_event_log = pm4py.read_xes(os.path.join(run_dir, files[0]))

                        # Calculate data metric
                        data_value = data_metric.calculate(full_event_log, augmented_event_log)
                        for approach in approaches:
                            approach_dir = os.path.join(run_dir, approach)

                            if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                                predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                                pred_value = prediction_metric.calculate(ground_truths=labels_df,
                                                                         predictions=predictions_df)
                                lines.append([event_log, ablation, run, approach, pred_value, data_value])
                            else:
                                lines.append([event_log, ablation, run, approach, -1.0, data_value])

                    except:
                        print('Invalid xes')

    plot_df = pd.DataFrame(lines, columns=['event_log', 'ablation', 'run', 'approach', 'pred_value', 'data_value'])

    plot_gpt4_form = get_gpt_4_values_for_event_log(
        output_dir=r'D:\LLM_Experiments\final\output\Form_Process\llm\GPT-4\hp_form_process_2024-07-26_12-15-07',
        prediction_metric=prediction_metric,
        data_metric=PrefixF1Score,
        event_log='ablation_form_process_2024-07-31_01-19-31',
        full_event_log_path=r'D:\LLM_Experiments\final\output\Form_Process\full_event_log.xes',
        ground_truth_file_path=r'D:\LLM_Experiments\final\output\Form_Process\true_result.csv')

    plot_gpt4_helpdesk = get_gpt_4_values_for_event_log(
        output_dir=r'D:\LLM_Experiments\final\output\Helpdesk\llm\GPT-4\hp_helpdesk_2024-07-26_20-27-58',
        prediction_metric=prediction_metric,
        event_log='ablation_helpdesk_2024-07-31_10-26-19',
        full_event_log_path=r'D:\LLM_Experiments\final\output\Helpdesk\full_event_log.xes',
        data_metric=PrefixF1Score,
        ground_truth_file_path=r'D:\LLM_Experiments\final\output\Helpdesk\true_result.csv')

    all_df = pd.concat([plot_df, plot_gpt4_form, plot_gpt4_helpdesk],
                       ignore_index=True)

    print(all_df)

    sns.set_theme()
    g = sns.FacetGrid(all_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='ablation', y='data_value', hue='event_log', palette='viridis')

    g.add_legend()  # Fügt eine Legende hinzu

    for ax in g.axes.flat:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()

    if args.local:
        approaches_dir = LOCAL_APPROACHES_WORKSPACE
    else:
        approaches_dir = SERVER_APPROACHES_WORKSPACE

    with PBPM_APPROACHES_CONFIG_PATH.open('r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = None
    if args.determinism is not None:
        print("DET ON")
        determinism_mode = DeterminismMode(seed=SEED,
                                           mode=ReproducibilityMode.CPU_MODE)

    #plot_results_prediction_metrics('Helpdesk',
    #                                r'D:\LLM_Experiments\final_ablation_study\output\ablation_helpdesk_2024-07-31_10-26-19',
    #                                PBPMF1Score)

    #exit(-1)



    plot_results_prediction_metrics('Form management',
                                    r'D:\LLM_Experiments\final_ablation_study\output\GPT-4-own\ablation_gpt4_form_process_own_params_5_runs_2024-08-06_13-50-23',
                                    PBPMF1Score)
    exit(-1)
    #plot_results_new('Form management',
    #                 r'D:\LLM_Experiments\final_ablation_study\input\ablation_form_process_2024-07-31_01-19-31',
    #                 PrefixF1Score)
    #exit(-1)
    #plot_ablation_study(pd.read_csv(r'D:\temp_ablation_intrinsic', encoding='utf-8', sep='\t'))
    #exit(-1)


    #exit(-1)

    #plot_results(output_dir=r'D:\LLM_Experiments\final_ablation_study\output',
    #             prediction_metric=PBPMF1Score, data_metric=PrefixF1Score)

    #exit(-1)
    #run_prompt_component_analysis(input_dir=r'D:\LLM_Experiments\final_ablation_study\input\GPT-4-own\ablation_gpt4_form_process_own_params_5_runs_2024-08-06_13-50-23',
    #                              approaches=approaches_to_use,
    #                              output_dir=r'D:\LLM_Experiments\final_ablation_study\output\GPT-4-own\ablation_gpt4_form_process_own_params_5_runs_2024-08-06_13-50-23',
    #                              ablations=['minimalist'],
                                  #, 'no_event_log_description', 'no_format_description'],
    #                              determinism=determinism_mode)

    #run_prompt_component_analysis(input_dir=r'D:\LLM_Experiments\final_ablation_study\input'
    #                                        r'\ablation_form_process_2024-07-31_01-19-31',
    #                              approaches=approaches_to_use,
    #                              output_dir=r'D:\LLM_Experiments\final_ablation_study\output\ablation_form_process_2024-07-31_01-19-31',
    #                              ablations=['no_domain_knowledge_w_activities'],
    #                              determinism=determinism_mode)
