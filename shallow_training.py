import typing

import yaml
import os

from pathlib import Path
from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from model.approach import Approach
from executor.job import Job
from executor.job_executor import JobExecutor

PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


def create_jobs_base(run_dir: str, full_event_log_path: str, training_file_path: str, test_samples_path: str,
                     approaches: typing.List[Approach], deterministic: DeterminismMode) -> typing.List[Job]:
    jobs = []
    for approach in approaches:
        approach_dir = os.path.join(run_dir, approach.name)
        os.makedirs(approach_dir, exist_ok=True)
        jobs.append(Job(
            approach=approach,
            dataset='',
            path_training_file=training_file_path,
            path_test_file=test_samples_path,
            path_complete_log=full_event_log_path,
            job_directory=approach_dir,
            metadata={},
            determinism=deterministic
        ))

    return jobs


def create_jobs_scarce(run_dir: str, full_event_log_path: str, training_file_path: str, test_samples_path: str,
                       approaches: typing.List[Approach], deterministic: DeterminismMode) -> typing.List[Job]:
    jobs = []
    for approach in approaches:
        approach_dir = os.path.join(run_dir, approach.name)
        os.makedirs(approach_dir, exist_ok=True)
        jobs.append(Job(
            approach=approach,
            dataset='',
            path_training_file=training_file_path,
            path_test_file=test_samples_path,
            path_complete_log=full_event_log_path,
            job_directory=approach_dir,
            metadata={},
            determinism=deterministic
        ))

    return jobs


def get_augmented_files(directory: str):
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    augmented_files = [f for f in files if f.startswith('train_aug')]
    return augmented_files


def create_jobs_prompts_and_eda(event_log_dir: str, full_event_log_path: str, test_samples_path: str,
                                approaches: typing.List[Approach], strategies: typing.List[str],
                                deterministic: DeterminismMode) -> typing.List[Job]:
    jobs = []
    for strategy in strategies:
        strategy_dir = os.path.join(event_log_dir, strategy)
        runs_for_strategy = os.listdir(strategy_dir)

        for run in runs_for_strategy:
            for aug_file in get_augmented_files(os.path.join(strategy_dir, run)):
                for approach in approaches:
                    approach_dir = os.path.join(strategy_dir, run, approach.name)
                    os.makedirs(approach_dir, exist_ok=True)
                    jobs.append(Job(
                        approach=approach,
                        dataset='',
                        path_training_file=os.path.join(strategy_dir, run, aug_file),
                        path_test_file=test_samples_path,
                        path_complete_log=full_event_log_path,
                        job_directory=approach_dir,
                        metadata={},
                        determinism=deterministic
                    ))

    return jobs


def train_approaches_on_existing_files(event_log_dir: str, approaches: typing.List[Approach], job_dir: str,
                                       deterministic: DeterminismMode):
    full_event_log_path = os.path.join(event_log_dir, 'full_event_log.xes')
    train_base_log_path = os.path.join(event_log_dir, 'train_base.xes')
    train_scarce_log_path = os.path.join(event_log_dir, 'train_scarce.xes')
    test_samples_path = os.path.join(event_log_dir, 'test_pref.xes')

    jobs = []
    # Base
    jobs.extend(create_jobs_base(
        run_dir=os.path.join(event_log_dir, 'base'),
        full_event_log_path=full_event_log_path,
        training_file_path=train_base_log_path,
        test_samples_path=test_samples_path,
        approaches=approaches,
        deterministic=deterministic
    ))

    # Scarce
    jobs.extend(create_jobs_scarce(
        run_dir=os.path.join(event_log_dir, 'scarce'),
        full_event_log_path=full_event_log_path,
        training_file_path=train_scarce_log_path,
        test_samples_path=test_samples_path,
        approaches=approaches,
        deterministic=deterministic
    ))

    # Prompts and EDA
    strategies = ['lars', 'meta', 'eda']
    jobs.extend(create_jobs_prompts_and_eda(
        event_log_dir=event_log_dir,
        full_event_log_path=full_event_log_path,
        test_samples_path=test_samples_path,
        approaches=approaches,
        strategies=strategies,
        deterministic=deterministic
    ))

    executor = JobExecutor(job_dir, jobs, verbose=True)
    executor.run()


if __name__ == '__main__':
    #input_dir = r'D:\LLM_Experiments\validation\input'
    output_dir = r'D:\LLM_Experiments\validation\output'

    event_logs = ['Order_to_Cash_Process']
    approaches_to_exclude = ['Tax', 'Theis', 'Buksh', 'Pasquadibisceglie', 'DecisionTree',
                                          'GaussianNB', 'KNeighbors', 'LogisticRegression', 'RandomForest', 'SVM', 'XGBoost']

    approaches_dir = LOCAL_APPROACHES_WORKSPACE
    with open(PBPM_APPROACHES_CONFIG_PATH, 'r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        if approach.name not in approaches_to_exclude:
            approaches_to_use.append(approach)

    determinism_mode = DeterminismMode(seed=SEED, mode=ReproducibilityMode.CPU_MODE)

    print(approaches_to_use)
    print(len(approaches_to_use))

    for event_log in event_logs:
        train_approaches_on_existing_files(event_log_dir=os.path.join(output_dir, event_log),
                                           approaches=approaches_to_use,
                                           job_dir=os.path.join(output_dir, event_log, '.jobs'),
                                           deterministic=determinism_mode)
