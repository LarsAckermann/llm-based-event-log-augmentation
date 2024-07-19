import os
import typing
import shutil
import yaml
from model.approach import Approach
from executor import DeterminismMode, ReproducibilityMode

from main_pbpm_evaluation import run_ppm_pipeline

full_event_log = r'D:\Workspace\llm-based-event-log-augmentation\data\logs\artificial\Form_Process\form_process.xes'

PBPM_APPROACHES_CONFIG_PATH = r'D:/Workspace/llm-based-event-log-augmentation/data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42



common_input_dir = r'D:\LLM_Experiments\validation\input'
source_dir = r'D:\Workspace\llm-based-event-log-augmentation\data\logs\artificial'
event_logs = ['Form_Process']
#, 'Order_to_Cash_Process']

required_files = [
    'train.xes',
    'test.xes',
    'process_model_conformance_results.json',
    'trace_variants_evaluation_metrics.json',
    'event_log_characteristics_evaluation.json'
]


def extract_relevant_runs(input_dir: str) -> typing.List[str]:
    all_runs = os.listdir(input_dir)

    relevant_runs = []
    for run in all_runs:
        exists = True
        for required_file in required_files:
            if os.path.exists(os.path.join(input_dir, run, required_file)) is False:
                exists = False
        if exists:
            relevant_runs.append(run)

    print(f'All runs: {len(all_runs)}')
    print(f'Relevant runs: {len(relevant_runs)}')
    return relevant_runs


def prepare_input_dir(full_event_log_path: str,
                      source_dir: str,
                      input_dir: str):
    os.makedirs(input_dir, exist_ok=True)

    relevant_runs = extract_relevant_runs(source_dir)
    for relevant_run in relevant_runs:
        source_run_dir = os.path.join(source_dir, relevant_run)

        target_run_dir = os.path.join(input_dir, relevant_run)
        os.makedirs(target_run_dir, exist_ok=True)

        shutil.copy(full_event_log_path, os.path.join(target_run_dir, 'full_event_log.xes'))

        shutil.copy(src=os.path.join(source_run_dir, 'train.xes'),
                    dst=os.path.join(target_run_dir, 'train_scarce.xes'))
        shutil.copy(src=os.path.join(source_run_dir, 'event_log_characteristics_evaluation.json'),
                    dst=os.path.join(target_run_dir, 'event_log_characteristics_evaluation.json'))
        shutil.copy(src=os.path.join(source_run_dir, 'process_model_conformance_results.json'),
                    dst=os.path.join(target_run_dir, 'process_model_conformance_results.json'))
        shutil.copy(src=os.path.join(source_run_dir, 'trace_variants_evaluation_metrics.json'),
                    dst=os.path.join(target_run_dir, 'trace_variants_evaluation_metrics.json'))

        files = [f for f in os.listdir(source_run_dir) if os.path.isfile(os.path.join(source_run_dir, f))]
        augmented_files = [f for f in files if f.startswith('train_aug')]
        for aug_file in augmented_files:
            shutil.copy(src=os.path.join(source_run_dir, aug_file),
                        dst=os.path.join(target_run_dir, rename_train_aug(aug_file)))


def convert_aug_factor_to_float(aug_factor: str) -> float:
    return int(aug_factor.split('.')[0]) / 10


def rename_train_aug(file_name) -> str:
    parts = file_name.split('_')
    if len(parts) == 3:
        return f'{parts[0]}_{parts[1]}_gpt_{convert_aug_factor_to_float(parts[2])}.xes'
    if len(parts) == 4:
        return f'{parts[0]}_{parts[1]}_{parts[2]}_{convert_aug_factor_to_float(parts[3])}.xes'
    raise ValueError(f'Invalid file name {file_name}')


for event_log in event_logs:
    print(f'\t{event_log}')
    source_event_log_dir = os.path.join(source_dir, event_log)
    target_event_log_dir = os.path.join(common_input_dir, event_log)

    prepare_input_dir(full_event_log, source_event_log_dir, target_event_log_dir)

    # Run PDPM Pipeline for each run
    to_run = os.listdir(target_event_log_dir)
    test = [to_run[0], to_run[1]]

    common_output_dir = r'D:\LLM_Experiments\validation\output'

    with open(PBPM_APPROACHES_CONFIG_PATH, 'r') as f:
        model_config = yaml.safe_load(f)

    approaches_dir = LOCAL_APPROACHES_WORKSPACE

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = DeterminismMode(seed=SEED, mode=ReproducibilityMode.CPU_MODE)

    for r in test:
        output_dir = os.path.join(common_output_dir, event_log, r)
        input_dir = os.path.join(target_event_log_dir, r)

        run_ppm_pipeline(input_dir=input_dir,
                         output_dir=output_dir,
                         approaches=approaches_to_use,
                         determinism=determinism_mode)



