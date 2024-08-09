import pandas as pd
import os
import datetime
import logging

from augmentation.easy.augmentors import RandomInsertion, RandomDeletion, ParallelSwap, FragmentAugmentation, \
    ReworkActivity, RandomReplacement, DeleteReworkActivity, RandomSwap, LoopAugmentation
from augmentation.eda_augmenter import EdaAugmentationConfig, EdaAugmentation, EdaAugmenter
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.logger import ConfigLogger
from pipelines.augmentation.pipeline import AugmentationPipeline
from preprocessing.preprocessor import Preprocessor
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


def run_eda_augmentation_pipeline(augmentation_factor, repetition):
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    date_formatted = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # CONFIGURABLE PARAMETERS
    training_size = 0.05
    input_folder = r'D:\LLM_Experiments\eda_new\input\Sepsis'
    input_file = f'{input_folder}/full_event_log.xes'

    # PARAMETERS/FUNCTION CALLS YOU SHOULD NOT CHANGE
    output_folder = f'{input_folder}/{date_formatted}_train_{training_size}_eda_aug_{augmentation_factor}_{repetition}'
    os.makedirs(output_folder)
    logging_path = os.path.join(output_folder, 'config.json')
    logging.basicConfig(level=logging.INFO, filename=os.path.join(output_folder, 'auto.log'))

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
            EdaAugmenter(
                augmentations=[
                    EdaAugmentationConfig(
                        augmentation=EdaAugmentation,
                        augmentors=[
                            RandomInsertion(),
                            RandomDeletion(),
                            ParallelSwap(),
                            FragmentAugmentation(),
                            ReworkActivity(),
                            DeleteReworkActivity(),
                            RandomReplacement(),
                            RandomSwap(),
                            LoopAugmentation(max_additional_repetitions=4, duration_tolerance=0.2)
                        ],
                        augmentation_factor=augmentation_factor,
                        allow_multiple=True,
                        record_augmentation=True
                    )
                ],
            ),
            Evaluation(evaluations_dir=output_folder,
                       augmentation_factors=[augmentation_factor],
                       evaluation_steps=Evaluation.get_available_evaluations(),
                       console_only=False,
                       process_model=None,
                       metric=PrefixF1Score),
            XesWriter(target_dir=output_folder,
                      file_name=format_train_file_name('train_aug', augmentation_factor, 'eda'))],
        dry_run=False,
        logger=ConfigLogger(storage=logging_path)
    )
    augmentation_pipeline.run()


def format_train_file_name(file_basename: str, aug_factor: float, aug_type: str):
    aug_factor_part = '{:.1f}'.format(aug_factor).replace('.', '')
    return f'{file_basename}_{aug_type}_{aug_factor_part}'


if __name__ == '__main__':
    aug_factors = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
    repetition = [1, 2, 3, 4, 5]

    for aug_factor in aug_factors:
        for rep in repetition:
            run_eda_augmentation_pipeline(aug_factor, rep)
