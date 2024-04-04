import argparse
import datetime
import logging
from pythonjsonlogger import jsonlogger
import os
import typing

import pandas as pd
from langchain import globals as lc_globals

import openapi_key
# from utils import toy_examples, event_log_utils
from approaches.approach import Approach
from augmentation.augmenter import Augmenter, ZeroShotLLMAugmentation, AugmentationConfig
from augmentation.experiment.ll_models import Models
from augmentation.experiment.prompts import TaskPrompts
# from augmentation import generators
# import openapi_key
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import load_prompt, output_parser
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.logger import ConfigLogger
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from preprocessing.preprocessor import Preprocessor
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


def setup_logging() -> logging.Logger:
    logger = logging.getLogger()

    log_handler = logging.StreamHandler()
    formatter = jsonlogger.JsonFormatter()
    log_handler.setFormatter(formatter)
    logger.addHandler(log_handler)
    return logger


def run_augmentation_pipeline():
    lc_globals.set_debug(True)
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    training_size = 0.5
    augmentation_factor = 1.5
    input_folder = './data/toyexample_english'
    input_file = f'{input_folder}/Form_Sample_50_modified.xes'
    date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = f'{input_folder}/train_{training_size}_aug_{augmentation_factor}_{date_formatted}'
    os.makedirs(output_folder)

    logging_path = os.path.join(output_folder, 'config.log')
    logging.basicConfig(level=logging.INFO, filename=os.path.join(output_folder, 'auto.log'))
    temperature = 0.8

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
            Augmenter(
                augmentations=[
                    AugmentationConfig(
                        augmentation=ZeroShotLLMAugmentation,
                        task_description=TaskDescription(
                            task_instructions=load_prompt.load('prompts/combined_prompt_liberal.txt')),
                        parser=output_parser.CompactEventChainOutputParser(),
                        model_information=Models.GPT_4.value,
                        augmentation_factor=augmentation_factor,
                        temperature=temperature
                    )
                ],
                full_log=Loader(file_path=f'{input_folder}/Complete_Groundtruth_modified.xes').run(pd.DataFrame())
            ),
            Evaluation(data_dir=output_folder,
                       evaluations_dir=output_folder,
                       file_path=input_file,
                       augmentation_factors=[augmentation_factor],
                       evaluation_steps=Evaluation.get_available_evaluations(),
                       console_only=False),
            XesWriter(target_dir=output_folder,
                      file_name=format_train_file_name('train_aug', augmentation_factor))],
        dry_run=False,
        logger=ConfigLogger(storage=logging_path)
    )
    augmentation_pipeline.run()


def format_train_file_name(file_basename: str, aug_factor: float):
    aug_factor_part = '{:.1f}'.format(aug_factor).replace('.', '')
    return f'{file_basename}_{aug_factor_part}'


if __name__ == '__main__':
    # augmentation
    openapi_key.set_open_api_key()
    run_augmentation_pipeline()
