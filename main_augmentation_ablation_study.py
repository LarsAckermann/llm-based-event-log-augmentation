import dataclasses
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


@dataclasses.dataclass
class AugParameterization:
    aug_factor: float
    temp: float
    history: int


def run_augmentation_pipeline():
    lc_globals.set_debug(False)
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    # CONFIGURABLE PARAMETERS
    output_format_spec_path = 'formatting/compat_event_chain_cot_light_placeholder_acts_04_07_2024.txt'
    input_folder = 'data/logs/artificial/Form_Process'
    input_file = f'{input_folder}/form_processNew.xes'
    number_of_runs = 1
    number_of_retries_per_run = 2
    model_information = Models.GPT_4o_2024_05_13.value
    eval_measure = PrefixF1Score()


    aug_parameters: typing.Dict[str, AugParameterization] = {
        'data/logs/reallife/Helpdesk/Helpdesk.xes': AugParameterization(temp=0.0, aug_factor=0.0, history=0),
        'data/logs/artificial/Form_Process/form_processNew.xes': AugParameterization(temp=1.5, aug_factor=1.2,
                                                                                     history=0),
    }

    training_sizes = {
        'data/logs/reallife/Helpdesk/Helpdesk.xes': 0.01,
        'data/logs/artificial/Form_Process/form_processNew.xes': 0.05,
    }

    ablation_prompts = {
        'data/logs/artificial/Form_Process/form_processNew.xes': [
            # 'prompts/champions/form_process/ablation_study/no_chain_of_thoughts_prompt_lars_tmp_0_8_top_p_-1_0_04.07.2024.txt',
            'prompts/champions/form_process/ablation_study/no_domain_knowledge_prompt_lars_tmp_0_8_top_p_-1_0_04.07.2024.txt',
            # 'prompts/champions/form_process/ablation_study/no_event_log_description_prompt_lars_tmp_0_8_top_p_-1_0_04.07.2024.txt',
            'prompts/champions/form_process/ablation_study/no_format_description_prompt_lars_tmp_0_8_top_p_-1_0_04.07.2024.txt',
        ],
        'data/logs/reallife/Helpdesk/Helpdesk.xes': [
            'prompts/champions/helpdesk/ablation_study/no_chain_of_thoughts_prompt_lars_tmp_0_0_0_1_top_p_-1_0_04_07_2024.txt',
            'prompts/champions/helpdesk/ablation_study/no_domain_knowledge_prompt_lars_tmp_0_0_0_1_top_p_-1_0_04_07_2024.txt',
            'prompts/champions/helpdesk/ablation_study/no_event_log_description_prompt_lars_tmp_0_0_0_1_top_p_-1_0_04_07_2024.txt',
            'prompts/champions/helpdesk/ablation_study/no_format_description_prompt_lars_tmp_0_0_0_1_top_p_-1_0_04_07_2024.txt',
        ]
    }

    # SET API KEY
    api_key.set_llm_api_key(model=model_information.model_name)

    overall_results = {}
    for prompt in ablation_prompts[input_file]:
        date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_folder_prefix = f'ablation_{date_formatted}'
        output_folder = f'{input_folder}/{output_folder_prefix}/'
        os.makedirs(output_folder)
        logging.basicConfig(level=logging.ERROR, filename=f'{output_folder}/error.log', encoding='utf-8')
        try:
            for run_idx in range(number_of_runs):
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
                    validate_prompt=False
                )
                params = aug_parameters[input_file]
                pipeline = pipeline.run(
                    augmentation_factor=params.aug_factor,
                    history_window_size=params.history,
                    temperature=params.temp,
                    run_idx=run_idx
                )
                result = get_measure_to_optimize(pipeline=pipeline, aug_factor=params.aug_factor)
                overall_results[f'{prompt}_run_{run_idx}'] = result
        except UnexpectedAugmentationStepError as Argument:
            overall_results[prompt] = -1.0
            logging.error(f'Exception occurred for running the following prompt: {prompt}')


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


def persist_results(results: typing.Dict[str, float], output_folder: str):
    with open(f'{output_folder}results.json') as f:
        json.dump(results, f)


if __name__ == '__main__':
    # augmentation
    run_augmentation_pipeline()
