import datetime
import logging
import os
import uuid

from augmentation.augmenter import Augmenter, AugmentationConfig, ZeroShotLLMAugmentation
from augmentation.experiment.ll_models import ModelInformation
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import load_prompt, output_parser
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.logger import ConfigLogger
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.evaluation.steps.generic_evaluation import GenericEvaluation
from preprocessing.preprocessor import Preprocessor
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


class ParameterizedDefaultAugPipeline:

    def __init__(self, prompt: str, model_information: ModelInformation, number_of_runs: int,
                 number_of_retries_per_run: int, training_size: float, input_folder: str, input_file: str,
                 output_format_spec_path: str, output_folder_prefix: str = ''):
        super().__init__()
        self._prompt = prompt
        self._input_file = input_file
        self._input_folder = input_folder
        self._training_size = training_size
        self._number_of_retries_per_run = number_of_retries_per_run
        self._output_format_spec_path = output_format_spec_path
        self._number_of_runs = number_of_runs
        self._model_information = model_information
        self._output_folder_base = output_folder_prefix

    def run(self, augmentation_factor: float, temperature: float, history_window_size: int) -> AugmentationPipeline:
        for run_idx in range(self._number_of_runs):
            # The following uses number of retries + 1 because the first iteration is no retry but the first attempt.
            for attempt in range(self._number_of_retries_per_run + 1):
                # try:
                    output_folder = f'{self._input_folder}/{self._output_folder_base}/train_{self._training_size}_aug_{augmentation_factor}_temp_{temperature}'
                    if attempt > 0:
                        output_folder = f'{output_folder}_retry_{attempt}'
                    os.makedirs(output_folder)
                    logging_path = os.path.join(output_folder, 'config.json')
                    logging.basicConfig(level=logging.INFO, filename=os.path.join(output_folder, 'auto.log'))
                    raw_result_log_file_path = f'{os.path.join(output_folder, "raw_results.log")}'
                    messages_log_file_path = f'{os.path.join(output_folder, "messages")}'
                    format_instructions = load_prompt.load_file_content(self._output_format_spec_path)

                    augmentation_pipeline = AugmentationPipeline(
                        [
                            Loader(file_path=self._input_file),
                            Preprocessor(),
                            Splitter(
                                splitter_config=SplitterConfiguration(
                                    name='time',
                                    training_size=self._training_size,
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
                                            prompt_name=self._prompt,
                                            task_instructions=load_prompt.load(prompt_path=self._prompt)),
                                        parser=output_parser.CompactEventChainOutputParser(
                                            formatting_instructions=format_instructions),
                                        model_information=self._model_information,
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
                                       metric=TraceVariantF1Score(),
                                       console_only=False,
                                       process_model=None),
                            XesWriter(target_dir=output_folder,
                                      file_name=format_train_file_name('train_aug', augmentation_factor))],
                        dry_run=False,
                        logger=ConfigLogger(storage=logging_path)
                    )
                    augmentation_pipeline.run()
                    # Important: Do not remove the return statement if you keep the retry mechanism!
                    return augmentation_pipeline
                # except Exception as e:
                #     # If retries are > 0 then another attempt is about to start
                #     print('ERROR during augmentation run!')
                #     print(e)
                #     continue
        # raise UnexpectedPipelineTerminationError(
        #     'Should not be reached and mostly means that a parsing error occurred.')


def format_train_file_name(file_basename: str, aug_factor: float):
    aug_factor_part = '{:.1f}'.format(aug_factor).replace('.', '')
    return f'{file_basename}_{aug_factor_part}'


class UnexpectedPipelineTerminationError(Exception):
    pass
