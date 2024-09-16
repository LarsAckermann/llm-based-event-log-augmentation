import typing
import pandas as pd
import pm4py
import os
import random
import shutil
import json
import argparse
import yaml
import datetime
import uuid

from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from executor.job import Job
from executor.job_executor import JobExecutor
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score
from model.approach import Approach
from utils import event_log_utils as elu
from pathlib import Path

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


def collect_results(event_log_dir: str, event_log_name: str, approaches: typing.List[Approach],
                    prediction_metric: AbstractPBPMMetric) -> pd.DataFrame:
    true_labels_df = pd.read_csv(os.path.join(event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')

    lines = []
    for approach in approaches:
        path_prediction_results = os.path.join(event_log_dir, approach.name, RESULT_FILE)

        if os.path.isfile(path_prediction_results):
            predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')
            value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                predictions=predictions_df)
            lines.append([event_log_name, 'train+aug', approach.name, prediction_metric.get_name(), value])
    return pd.DataFrame(lines, columns=['event_log', 'variant', 'approach', 'metric', 'value'])


def collect_base_results(event_log_dir: str, event_log_name: str, approaches: typing.List[Approach],
                         prediction_metric: AbstractPBPMMetric) -> typing.Tuple[pd.DataFrame, typing.Dict[str, float]]:
    true_labels_df = pd.read_csv(os.path.join(event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')
    print(event_log_dir)

    lines = []
    reference_dict = {}
    for approach in approaches:
        path_prediction_results = os.path.join(event_log_dir, 'base', approach.name, RESULT_FILE)

        if os.path.isfile(path_prediction_results):
            predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')
            value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                predictions=predictions_df)
            lines.append([event_log_name, 'train', approach.name, prediction_metric.get_name(), value])
            reference_dict[approach.name] = value

    return pd.DataFrame(lines, columns=['event_log', 'variant', 'approach', 'metric', 'value']), reference_dict


def formatter(reference_scores: typing.Dict[str, any], x, precision: int = 3) -> str:
    bold_faced = False
    print(reference_scores)
    if x['variant'] != 'train':
        if round(x['value'], precision) > round(reference_scores[x['event_log']][x['approach']], precision):
            bold_faced = True

    if bold_faced is True:
        return f"\\textbf{{{x['value']:.{precision}f}}}"
    return f"\\num{{{x['value']:.{precision}f}}}"


def generate_table(event_log_names: typing.List[str], event_log_dirs: typing.List[str],
                   approaches: typing.List[Approach], prediction_metric: AbstractPBPMMetric) -> str:
    assert len(event_log_names) == len(event_log_dirs), f'Length of event_log_names and event_log_dirs does not match'

    base_results = []
    base_scores = {}
    for event_log_name, event_log_dir in zip(event_log_names, event_log_dirs):
        base_result, reference_scores = collect_base_results(event_log_dir=event_log_dir,
                                                             event_log_name=event_log_name,
                                                             approaches=approaches,
                                                             prediction_metric=prediction_metric)
        base_scores[event_log_name] = reference_scores
        base_results.append(base_result)

    base_results_data_df = pd.concat(base_results, ignore_index=True)

    aug_results = []
    for event_log_name, event_log_dir in zip(event_log_names, event_log_dirs):
        aug_results.append(
        collect_results(event_log_dir=event_log_dir, event_log_name=event_log_name, approaches=approaches,
                        prediction_metric=prediction_metric))

    aug_results_data_df = pd.concat(aug_results, ignore_index=True)
    aug_results_data_df['value'] = aug_results_data_df.apply(lambda x: formatter(base_scores, x, 3), axis=1)

    data_df = pd.concat([base_results_data_df, aug_results_data_df], ignore_index=True)
    data_df['category'] = data_df.apply(lambda x: PBPM_APPROACHES_TYPES[x['approach']], axis=1)
    data_df.replace({'approach': PBPM_APPROACHES_NAMES}, inplace=True)

    pivoted_data_df = data_df.pivot(index=['event_log', 'variant'], columns=['category', 'approach'], values='value')
    pivoted_data_df = pivoted_data_df.sort_index(axis=1, level=['category', 'approach'])
    print(pivoted_data_df)

    styled = pivoted_data_df.style.format(precision=3)

    latex_code = styled.to_latex(convert_css=True, hrules=True)
    return latex_code


def extract_augmented_data_from_event_log(event_log: pd.DataFrame) -> pd.DataFrame:
    generated_traces = event_log[~event_log['case:concept:name'].str.startswith('scarce_')]
    return generated_traces


def get_best_performing_event_log_for_approach(event_log_dir: str,
                                               approach: str,
                                               llms: typing.List[str],
                                               prediction_metric: AbstractPBPMMetric) -> typing.Tuple[
                                                                                             str, typing.Dict[str, any]] \
                                                                                         | ValueError:
    true_labels_df = pd.read_csv(os.path.join(event_log_dir, GROUND_TRUTH_FILE), encoding='utf8', sep='\t')
    common_llm_dir = os.path.join(event_log_dir, 'llm')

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
                    approach_dir = os.path.join(trial_dir, approach)

                    if os.path.isdir(approach_dir):
                        path_prediction_results = os.path.join(approach_dir, RESULT_FILE)

                        if os.path.isfile(path_prediction_results):
                            predictions_df = pd.read_csv(path_prediction_results, encoding='utf8', sep='\t')

                            value = prediction_metric.calculate(ground_truths=true_labels_df,
                                                                predictions=predictions_df)
                            lines.append([llm, run, trial, approach, prediction_metric.get_name(), value])

    results_df = pd.DataFrame(lines, columns=['llm', 'run', 'trial', 'approach', 'metric', 'value'])

    max_value_row = results_df.loc[results_df['value'].idxmax()]

    temp_path = os.path.join(event_log_dir, common_llm_dir, max_value_row['llm'], max_value_row['run'],
                             max_value_row['trial'])
    files = [f for f in os.listdir(temp_path) if os.path.isfile(os.path.join(temp_path, f))]
    augmented_files = [f for f in files if f.startswith('train_aug')]

    if len(augmented_files) == 1:
        augmentation_factor = extract_augmentation_factor(augmented_files[0])
        best_configuration = {
            'event_log_dir': event_log_dir,
            'augmentation_factor': augmentation_factor,
            'llm': max_value_row['llm'],
            'run': max_value_row['run'],
            'trial': max_value_row['trial']

        }
        return os.path.join(temp_path, augmented_files[0]), best_configuration

    return ValueError(f'{temp_path} contains no augmented file')


def extract_augmentation_factor(filename: str) -> float | None:
    try:
        base_name = filename.split('.')[0]
        parts = base_name.split('_')

        augfactor_str = [part for part in parts if part.isdigit()][0]
        augfactor = float(augfactor_str) / 10

        return augfactor
    except (IndexError, ValueError) as e:
        raise Exception(e)


def calculate_number_of_repetitions(event_log_to_augment: pd.DataFrame, generated_traces: pd.DataFrame,
                                    augmentation_factor: float) -> typing.Tuple[int, int]:
    n_original = elu.df_number_of_traces(event_log_to_augment)
    n_generated = elu.df_number_of_traces(generated_traces)

    traces_to_append = (n_original * augmentation_factor) - n_original

    rest = int(traces_to_append % n_generated)
    repetitions = int((traces_to_append - rest) / n_generated)

    return repetitions, rest


def upscale_event_log(event_log: pd.DataFrame, generated_traces: pd.DataFrame, augmentation_factor) -> pd.DataFrame:
    repetitions, rest = calculate_number_of_repetitions(event_log_to_augment=event_log,
                                                        generated_traces=generated_traces,
                                                        augmentation_factor=augmentation_factor)

    non_augmented_log = event_log.copy()
    scaled_generated_traces = [non_augmented_log]

    # Uniform sampling as much as possible
    for i in range(1, repetitions + 1):
        generated_traces_to_append = generated_traces.copy()
        generated_traces_to_append['case:concept:name'] = generated_traces_to_append['case:concept:name'] + f'_{i}'
        scaled_generated_traces.append(generated_traces_to_append)

    # For the remaining traces select randomly traces
    case_ids = set(generated_traces['case:concept:name'].unique())
    further_traces = random.sample(case_ids, rest)

    remaining_traces = generated_traces[generated_traces['case:concept:name'].isin(further_traces)]
    remaining_traces.loc[:, 'case:concept:name'] = remaining_traces['case:concept:name'] + '_rest'

    scaled_generated_traces.append(remaining_traces)

    return pd.concat(scaled_generated_traces, ignore_index=True)


def execute_jobs(experiment_dir: str, jobs: typing.List[Job]):
    # Create directory for job management
    batch_job_name = f'{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{uuid.uuid4()}'

    jobs_management_dir = os.path.join(experiment_dir, '.jobs', batch_job_name)
    os.makedirs(jobs_management_dir, exist_ok=True)

    executor = JobExecutor(jobs_management_dir, jobs, verbose=True)
    executor.run()


def create_jobs(event_log_dir: str,
                pbpm_approaches: typing.List[Approach],
                determinism: DeterminismMode = None) -> typing.List[Job]:
    jobs = []
    for approach in pbpm_approaches:
        approach_dir = os.path.join(event_log_dir, approach.name)

        jobs.append(Job(
            approach=approach,
            dataset='',
            path_training_file=os.path.join(approach_dir, 'scaled_event_log.xes'),
            path_test_file=os.path.join(event_log_dir, 'test_pref.xes'),
            path_complete_log=os.path.join(event_log_dir, 'full_event_log.xes'),
            job_directory=approach_dir,
            metadata={},
            determinism=determinism
        ))

    return jobs


def create_input_data_for_event_log(experiment_dir: str, event_log_dir: str, llms: typing.List[str],
                                    pbpm_approaches: typing.List[Approach]):
    original_train = pm4py.read_xes(os.path.join(experiment_dir, 'train_base.xes'))

    for pbpm_approach in pbpm_approaches:
        pbpm_approach_results_dir = os.path.join(experiment_dir, pbpm_approach.name)
        os.makedirs(pbpm_approach_results_dir, exist_ok=True)

        path, configuration = get_best_performing_event_log_for_approach(event_log_dir=event_log_dir,
                                                                         approach=pbpm_approach.name,
                                                                         llms=llms,
                                                                         prediction_metric=PBPMF1Score)

        with open(os.path.join(pbpm_approach_results_dir, 'configuration.json'), 'w', encoding='utf8') as f:
            json.dump(configuration, f)

        shutil.copy(src=path,
                    dst=os.path.join(pbpm_approach_results_dir, 'best_augmented_event_log.xes'))

        augmented_event_log = pm4py.read_xes(os.path.join(pbpm_approach_results_dir, 'best_augmented_event_log.xes'))
        generated_traces = extract_augmented_data_from_event_log(event_log=augmented_event_log)

        scaled_event_log = upscale_event_log(event_log=original_train,
                                             generated_traces=generated_traces,
                                             augmentation_factor=configuration['augmentation_factor'])

        pm4py.write_xes(scaled_event_log, os.path.join(pbpm_approach_results_dir, 'scaled_event_log.xes'))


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


if __name__ == '__main__':
    # To adjust
    PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
    LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
    SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
    SEED = 42

    AVAILABLE_LLMS = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen', 'Llama_3.1_405B']
    EVENT_LOGS = ['Form_Process', 'Helpdesk', 'Order_to_Cash_Process', 'Sepsis']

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
        determinism_mode = DeterminismMode(seed=SEED,
                                           mode=ReproducibilityMode.CPU_MODE)

    #for event_log in EVENT_LOGS:
    #    create_input_data_for_event_log(experiment_dir=rf'D:\LLM_Experiments\upscaling\{event_log}',
    #                                    event_log_dir=rf'D:\LLM_Experiments\final_10\output\{event_log}',
    #                                    llms=AVAILABLE_LLMS,
    #                                    pbpm_approaches=approaches_to_use)

    #for event_log in EVENT_LOGS:
    #    jobs = create_jobs(event_log_dir=rf'D:\LLM_Experiments\upscaling\{event_log}',
    #                       pbpm_approaches=approaches_to_use,
    #                       determinism=determinism_mode)
    #    execute_jobs(experiment_dir=rf'D:\LLM_Experiments\upscaling\{event_log}', jobs=jobs)

    EVENT_LOG_DIRS = [rf'D:\LLM_Experiments\upscaling\{event_log}' for event_log in EVENT_LOGS]
    print(generate_table(event_log_names=EVENT_LOGS, event_log_dirs=EVENT_LOG_DIRS, approaches=approaches_to_use,
                   prediction_metric=PBPMF1Score))


