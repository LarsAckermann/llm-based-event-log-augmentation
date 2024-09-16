import os
import typing
import shutil
import datetime
import uuid
import argparse
import yaml
import logging

from pathlib import Path
from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from executor.job import Job
from executor.job_executor import JobExecutor
from model.approach import Approach


def create_jobs(input_event_log_dir: str,
                output_event_log_dir: str,
                approaches: typing.List[Approach],
                run: str,
                determinism: DeterminismMode = None) -> typing.List[Job]:
    path_full_event_log = os.path.join(input_event_log_dir, 'full_event_log.xes')

    jobs = []
    run_dir = os.path.join(input_event_log_dir, run)

    trials = os.listdir(run_dir)

    for trial in trials:
        trial_dir = os.path.join(run_dir, trial)

        # Get augmented event log
        files = [d for d in os.listdir(trial_dir) if d.startswith('train_aug')]

        if len(files) == 1:
            for approach in approaches:
                jobs.append(Job(
                    approach=approach,
                    dataset='',
                    path_training_file=os.path.join(trial_dir, files[0]),
                    path_test_file=os.path.join(input_event_log_dir, 'test_pref.xes'),
                    path_complete_log=path_full_event_log,
                    job_directory=os.path.join(output_event_log_dir, run, trial, approach.name),
                    metadata={},
                    determinism=determinism
                ))
        else:
            print(f'WARNING: {os.path.join(run_dir, trial)} contains no augmented file')
    return jobs


def execute_jobs(output_event_log_dir: str, jobs: typing.List[Job]):
    # Create directory for job management
    batch_job_name = f'{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{uuid.uuid4()}'
    jobs_management_dir = os.path.join(output_event_log_dir, '.jobs', batch_job_name)

    os.makedirs(jobs_management_dir, exist_ok=True)

    # Copy required files to output dir and create job directories
    for job in jobs:
        os.makedirs(job.job_directory, exist_ok=True)
        # Copy training file
        shutil.copy(src=job.path_training_file,
                    dst=os.path.dirname(job.job_directory))

    executor = JobExecutor(jobs_management_dir, jobs, verbose=True)
    executor.run()


def train(input_event_log_dir: str, output_event_log_dir: str, approaches: typing.List[Approach], excluded_runs: typing.List[str],
          determinism: DeterminismMode = None):
    required_files = ['full_event_log.xes', 'scarce_event_log.xes', 'test.xes',
                      'test_pref.xes', 'test_suf.xes', 'true_result.csv']

    # Check completeness of files
    for required_file in required_files:
        assert os.path.isfile(os.path.join(input_event_log_dir, required_file)), f'Missing {required_file}'

    # Copy files to output_dir (if necessary)
    for required_file in required_files:
        if os.path.isfile(os.path.join(output_event_log_dir, required_file)) is False:
            shutil.copy(src=os.path.join(input_event_log_dir, required_file),
                        dst=os.path.join(output_event_log_dir, required_file))

    # Create and execute jobs
    runs = [d for d in os.listdir(input_event_log_dir)
            if os.path.isdir(os.path.join(input_event_log_dir, d))]

    for run in runs:
        if run not in excluded_runs:
            jobs = create_jobs(input_event_log_dir=input_event_log_dir,
                               output_event_log_dir=output_event_log_dir,
                               approaches=approaches,
                               run=run,
                               determinism=determinism)
            execute_jobs(output_event_log_dir, jobs)




PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approach_gcn.yaml'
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

def continue_experiment(job_dir):
    job_directory = os.path.join(job_dir)
    executor = JobExecutor(job_directory, verbose=True)
    executor.reload_execution_state()
    executor.run()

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
        determinism_mode = DeterminismMode(seed=SEED,
                                           mode=ReproducibilityMode.CPU_MODE)

    #continue_experiment(r'D:\LLM_Experiments\eda_new\output\Helpdesk\.jobs\2024-08-02_18-59-11_0e2e5a1c-7b0f-4390-980f-90e55ee6399b')
    #exit(-1)
    #train(input_event_log_dir=r'D:\LLM_Experiments\eda_new\input\Order_to_Cash_Process',
    #      output_event_log_dir=r'D:\LLM_Experiments\eda_new\output\Order_to_Cash_Process',
    #      approaches=approaches_to_use,
    #      excluded_runs=[],
    #      determinism=determinism_mode)

    #train(input_event_log_dir=r'D:\LLM_Experiments\eda_new\input\Form_Process',
    #      output_event_log_dir=r'D:\LLM_Experiments\eda_new\output\Form_Process',
    #      approaches=approaches_to_use,
    #      excluded_runs=[],
    #      determinism=determinism_mode)

    #train(input_event_log_dir=r'D:\LLM_Experiments\eda_new\input\Helpdesk',
    #      output_event_log_dir=r'D:\LLM_Experiments\eda_new\output\Helpdesk',
    #      approaches=approaches_to_use,
    #      excluded_runs=[],
    #      determinism=determinism_mode)

    train(input_event_log_dir=r'D:\LLM_Experiments\eda_new\input\Sepsis',
          output_event_log_dir=r'D:\LLM_Experiments\eda_new\output\Sepsis',
          approaches=approaches_to_use,
          excluded_runs=['run_1', 'run_10', 'run_2', 'run_3', 'run_4', 'run_5'],
          determinism=determinism_mode)
