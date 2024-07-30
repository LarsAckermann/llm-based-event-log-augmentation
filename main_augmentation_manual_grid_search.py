import datetime
import json
import os
import typing

import logging
import optuna
import pandas as pd
from langchain import globals as lc_globals

import api_key
# from utils import toy_examples, event_log_utils
from augmentation.experiment.ll_models import Models, ModelInformation
from errors.pipeline_errors import UnexpectedAugmentationStepError
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.pipeline import AugmentationPipeline
# from augmentation import generators
# import openapi_key
from pipelines.default_aug_pipeline import ParameterizedDefaultAugPipeline
from pipelines.evaluation.steps.generic_evaluation import GenericEvaluation


def run_augmentation_pipeline():
    lc_globals.set_debug(False)
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    # CONFIGURABLE PARAMETERS
    prompt = 'prompts/champions/order_to_cash_process/prompt_lars_tmp_0_8_top_p_-1_0_04_07_2024.txt'
    output_format_spec_path = 'formatting/compat_event_chain_cot_light_placeholder_acts_04_07_2024.txt'
    input_folder = 'data/logs/artificial/Order_to_Cash_Process'
    input_file = f'{input_folder}/order_to_cash_process.xes'
    number_of_runs = 1
    number_of_retries_per_run = 2
    model_information = Models.Llama_3_1_405B.value
    eval_measure = PrefixF1Score()
    date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder_prefix = f'hp_llama_3_1_405B_order-to-cash_process_{date_formatted}'
    output_folder = f'{input_folder}/{output_folder_prefix}/'
    os.makedirs(output_folder)

    # Minimum aug factor step size to have at least one trace more or less with each trial.
    # For Helpdesk: derived based on a training_size of 0.01
    # For FormProcess: derived based on a training_size of 0.05
    # For Order-to-Cash:
    # For Sepsis:
    aug_factor_step_sizes = {
        'data/logs/reallife/Helpdesk/Helpdesk.xes': 0.021739130,
        'data/logs/artificial/Form_Process/form_processNew.xes': 0.02,
        'data/logs/artificial/Order_to_Cash_Process/order_to_cash_process.xes': 0.02,
        'data/logs/reallife/Sepsis/Sepsis.xes': 0.019230769
    }
    training_sizes = {
        'data/logs/reallife/Helpdesk/Helpdesk.xes': 0.01,
        'data/logs/artificial/Form_Process/form_processNew.xes': 0.05,
        'data/logs/artificial/Order_to_Cash_Process/order_to_cash_process.xes': 0.05,
        'data/logs/reallife/Sepsis/Sepsis.xes': 0.05
    }
    assert aug_factor_step_sizes[input_file] is not None, 'Step size for augmentation factor required'

    # SET API KEY
    api_key.set_llm_api_key(model=model_information.model_name)
    logging.basicConfig(level=logging.ERROR, filename=f'{output_folder}/error.log', encoding='utf-8')

    pipeline = ParameterizedDefaultAugPipeline(
        prompt=prompt,
        number_of_runs=number_of_runs,
        number_of_retries_per_run=number_of_retries_per_run,
        input_file=input_file,
        input_folder=input_folder,
        training_size=training_sizes[input_file],
        output_format_spec_path=output_format_spec_path,
        model_information=model_information,
        output_folder_prefix=output_folder_prefix,
        evaluation_measure=eval_measure,
        validate_prompt=True
    )
    study = optuna.create_study(direction='maximize')
    study.optimize(
        lambda trial: objective(trial, pipeline, aug_factor_step_sizes[input_file], model_info=model_information),
        n_trials=15)
    optuna_result_file = os.path.join(output_folder, 'optuna_best.json')
    optuna_trials_file = os.path.join(output_folder, 'optuna_trials.json')

    with open(optuna_result_file, 'w') as f:
        json.dump({
            'best_params': study.best_params,
            'best_value': study.best_value
        }, f)

    print('OPTUNA: Best params')
    print(study.best_params)
    print('OPTUNA: Best value')
    print(study.best_value)

    with open(optuna_trials_file, 'w') as f2:
        json.dump({
            'trials': [trial.__repr__() for trial in study.trials]
        }, f2)


def get_measure_to_optimize(pipeline: AugmentationPipeline, aug_factor: float) -> typing.Union[float, int]:
    steps = pipeline.get_steps()
    generic_measurement = None
    for step in steps:
        if Evaluation.get_name() == step.get_name():
            assert isinstance(step, Evaluation)
            for measurement in step.get_steps():
                if GenericEvaluation.get_name() == measurement.get_name():
                    generic_measurement = measurement
    if generic_measurement is None:
        raise ValueError('Pipeline has to contain an Evaluation step for using hp search!')
    assert isinstance(generic_measurement, GenericEvaluation)
    return generic_measurement.result[f'{aug_factor}'][generic_measurement.metric.get_name()]


def objective(trial: optuna.Trial, default_pipeline: ParameterizedDefaultAugPipeline, aug_factor_step_size: float,
              model_info: ModelInformation):
    # CHANGE the following parameters if you want to change the hp search space
    augmentation_factor = trial.suggest_float(name='augmentation_factor', low=1.0 + aug_factor_step_size, high=2.0,
                                              step=aug_factor_step_size)
    # history currently only varies between on (aka -1) and off (aka 0). If it is on, the whole history is taken. However, this might cause "token overflow issues" as all results are appended to the message history.
    history_window_size = trial.suggest_categorical(name='history', choices=[0, -1])
    # Claude can only take temperature values between 0 and 1.
    if model_info.model_name == Models.CLAUDE_3_OPUS_20240229.value.model_name:
        temperature = trial.suggest_float(name='temperature', low=0.0, high=1.0)
    else:
        temperature = trial.suggest_float(name='temperature', low=0.0, high=2.0)

    print(f'TRIAL \n'
          f'\taugmentation_factor:\t {augmentation_factor}\n'
          f'\ttemperature:\t {temperature}\n'
          f'\thistory:\t {history_window_size}')
    try:
        pipeline = default_pipeline.run(
            augmentation_factor=augmentation_factor,
            history_window_size=history_window_size,
            temperature=temperature,
        )
        return get_measure_to_optimize(pipeline=pipeline, aug_factor=augmentation_factor)
    except UnexpectedAugmentationStepError as Argument:
        print('Error during trial! Skipping this trial.')
        logging.exception(f'Error during trial! Skipping this trial.')
        return 0.0


if __name__ == '__main__':
    # augmentation
    run_augmentation_pipeline()
