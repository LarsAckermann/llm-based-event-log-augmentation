import datetime
import uuid

import pandas as pd
from langchain import globals as lc_globals

import api_key
# from utils import toy_examples, event_log_utils
from augmentation.experiment.ll_models import Models
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
# from augmentation import generators
# import openapi_key
from pipelines.default_aug_pipeline import ParameterizedDefaultAugPipeline


def run_augmentation_pipeline():
    lc_globals.set_debug(False)
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    # CONFIGURABLE PARAMETERS
    training_size = 0.01
    # scarce_training_size = 0.2
    #
    # assert training_size > scarce_training_size, 'Scarce version of the training data cannot be as big as the full training split!'

    augmentation_factor = 1.2
    prompt = 'prompts/champions/form_process/prompt_lars_tmp_0_8_top_p_-1_0_04.07.2024.txt'
    output_format_spec_path = 'formatting/compat_event_chain_cot_light_placeholder_acts_04_07_2024.txt'
    history_window_size = -1
    input_folder = 'data/logs/artificial/Form_Process'
    input_file = f'{input_folder}/form_processNew.xes'
    model_information = Models.Llama_3_1_405B_AIML.value
    temperature = 1.1
    number_of_runs = 1
    number_of_retries_per_run = 1

    # SET API KEY
    api_key.set_llm_api_key(model=model_information.model_name)
    date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    ParameterizedDefaultAugPipeline(
        prompt=prompt,
        number_of_runs=number_of_runs,
        number_of_retries_per_run=number_of_retries_per_run,
        input_file=input_file,
        input_folder=input_folder,
        training_size=training_size,
        output_format_spec_path=output_format_spec_path,
        model_information=model_information,
        output_folder_prefix=date_formatted,
        evaluation_measure=PrefixF1Score(),
        validate_prompt=True
    ).run(
        augmentation_factor=augmentation_factor,
        history_window_size=history_window_size,
        temperature=temperature,
    )


if __name__ == '__main__':
    # augmentation
    run_augmentation_pipeline()
