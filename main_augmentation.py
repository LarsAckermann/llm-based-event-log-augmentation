import datetime
import logging
import os

import pandas as pd
from langchain import globals as lc_globals

import api_key
# from utils import toy_examples, event_log_utils
from augmentation.augmenter import Augmenter, ZeroShotLLMAugmentation, AugmentationConfig
from augmentation.experiment.ll_models import Models
# from augmentation import generators
# import openapi_key
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import load_prompt, output_parser
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.logger import ConfigLogger
from pipelines.augmentation.pipeline import AugmentationPipeline
from preprocessing.preprocessor import Preprocessor
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


def run_augmentation_pipeline():
    lc_globals.set_debug(False)
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    # CONFIGURABLE PARAMETERS
    training_size = 0.05
    # scarce_training_size = 0.2
    #
    # assert training_size > scarce_training_size, 'Scarce version of the training data cannot be as big as the full training split!'

    augmentation_factor = 1.5
    prompt = 'prompts/champions/form_process/prompt_lars_tmp_0_8_top_p_-1_0_22_05_2024.txt'
    output_format_spec_path = 'formatting/compact_event_chain_cot_light_placeholder_acts.txt'
    history_window_size = 0
    input_folder = 'data/logs/artificial/Form_Process'
    input_file = f'{input_folder}/form_processNew.xes'
    model_information = Models.GPT_4_0125.value
    temperature = 0.8
    number_of_runs = 1
    number_of_retries_per_run = 0

    # SET API KEY
    api_key.set_llm_api_key(model=model_information.model_name)

    # PARAMETERS/FUNCTION CALLS YOU SHOULD NOT CHANGE
    for run_idx in range(number_of_runs):
        # The following uses number of retries + 1 because the first iteration is no retry but the first attempt.
        for attempt in range(number_of_retries_per_run + 1):
            # try:
                date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                output_folder = f'{input_folder}/{date_formatted}_train_{training_size}_aug_{augmentation_factor}_full_history'
                if attempt > 0:
                    output_folder = f'{output_folder}_retry_{attempt}'
                os.makedirs(output_folder)
                logging_path = os.path.join(output_folder, 'config.json')
                logging.basicConfig(level=logging.INFO, filename=os.path.join(output_folder, 'auto.log'))
                raw_result_log_file_path = f'{os.path.join(output_folder, "raw_results.log")}'
                messages_log_file_path = f'{os.path.join(output_folder, "messages")}'
                format_instructions = load_prompt.load_file_content(output_format_spec_path)

                augmentation_pipeline = AugmentationPipeline(
                    [
                        Loader(file_path=input_file),
                        Preprocessor(),
                        Splitter(
                            splitter_config=SplitterConfiguration(
                                name='time',
                                training_size=training_size,
                                by=TimeSortingOption.FIRST,
                                repetitions=1,
                                seeds=[42],
                                folds=1
                            ),
                            target_dir=output_folder
                        ),
                        # ScalingSubSplitter(
                        #     splitter_config=SplitterConfiguration(
                        #         name='time',
                        #         training_size=scarce_training_size,
                        #         by=TimeSortingOption.FIRST,
                        #         repetitions=1,
                        #         seeds=[42],
                        #         folds=1
                        #     ),
                        #     target_dir='',
                        #     scaling=training_size
                        # ),
                        Augmenter(
                            augmentations=[
                                AugmentationConfig(
                                    augmentation=ZeroShotLLMAugmentation,
                                    task_description=TaskDescription(
                                        prompt_name=prompt,
                                        task_instructions=load_prompt.load(prompt_path=prompt)),
                                    parser=output_parser.CompactEventChainOutputParser(
                                        formatting_instructions=format_instructions),
                                    model_information=model_information,
                                    augmentation_factor=augmentation_factor,
                                    temperature=temperature,
                                    raw_results_log_file_path=raw_result_log_file_path,
                                    messages_log_file_path=messages_log_file_path,
                                    history_window_size=history_window_size
                                )
                            ],
                        ),
                        Evaluation(evaluations_dir=output_folder,
                                   augmentation_factors=[augmentation_factor],
                                   evaluation_steps=Evaluation.get_available_evaluations(),
                                   console_only=False,
                                   process_model=None),
                        XesWriter(target_dir=output_folder,
                                  file_name=format_train_file_name('train_aug', augmentation_factor))],
                    dry_run=False,
                    logger=ConfigLogger(storage=logging_path)
                )
                augmentation_pipeline.run()
                # Important: Do not remove the break if you keep the retry mechanism!
                break
            # except Exception as e:
            #     # If retries are > 0 then
            #     print('ERROR during augmentation run!')
            #     print(e)
            #     continue


def format_train_file_name(file_basename: str, aug_factor: float):
    aug_factor_part = '{:.1f}'.format(aug_factor).replace('.', '')
    return f'{file_basename}_{aug_factor_part}'


if __name__ == '__main__':
    # augmentation
    run_augmentation_pipeline()
