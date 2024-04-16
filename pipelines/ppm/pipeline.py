import os
import typing

from pipelines.ppm.approach import Approach
from creator.groundtruth_creator import PredictionTask, TimeUnit
from pipelines.ppm.executor.job import DeterminismMode
from pipelines.ppm.steps import LoadingStep, TestSampleCreationStep, GroundTruthCreationStep, TrainStep, \
    TrainTestSplitStep


"""
output_folder
    base (no_scarcity(
        Khan
        Bhuksh
    scarce
    aug_1.2
    aug_1.5
    ...


    full_event_log.xes
    train_base.xes
    test.xes
    test_pref.xes
    test_suf.xes
    train_scarce
    train_aug_1.2.xes
    train_aug_1.5.xes
    true_result.csv
"""

FULL_EVENT_LOG = 'full_event_log.xes'
TRAIN_SCARCE_EVENT_LOG = 'train_scarce.xes'


class PpmPipeline:
    def __init__(self, input_dir: str, output_dir: str, min_pref_length: int, training_size: float,
                 approaches: typing.List[Approach],
                 prediction_tasks: typing.List[PredictionTask],
                 time_unit: TimeUnit,
                 determinism: DeterminismMode = None):
        assert 0 <= training_size <= 1, f'training_size must be >= 0 and <=1 but was {training_size}'
        self._input_dir = input_dir
        self._output_dir = output_dir

        self._min_pref_length = min_pref_length
        self._approaches = approaches
        self._predictionTasks = prediction_tasks
        self._time_unit = time_unit

        self._loadingStep = LoadingStep(input_dir=self._input_dir, output_dir=self._output_dir)
        self._splittingStep = TrainTestSplitStep(output_dir=self._output_dir,
                                                 training_size=training_size,
                                                 by='first')

        self._testSampleCreationStep = TestSampleCreationStep(min_pref_length=self._min_pref_length,
                                                              output_dir=self._output_dir)
        self._groundTruthCreationStep = GroundTruthCreationStep(output_dir=self._output_dir,
                                                                prediction_tasks=self._predictionTasks,
                                                                time_unit=self._time_unit)

        self._determinism = determinism

        self._trainStep = TrainStep(approaches=self._approaches,
                                    output_dir=self._output_dir,
                                    deterministic=self._determinism)

    def check_completeness(self):
        assert os.path.exists(os.path.join(self._input_dir, FULL_EVENT_LOG)), f'File {FULL_EVENT_LOG} is missing'
        assert os.path.exists(
            os.path.join(self._input_dir, TRAIN_SCARCE_EVENT_LOG)), f'File {TRAIN_SCARCE_EVENT_LOG} is missing'

    def run(self):
        # Check if all required files are available in the input directory
        self.check_completeness()

        # Load and store relevant data in the output directory
        data = self._loadingStep.run()

        # Extract test data
        train_base_log_path, test_log_path = self._splittingStep.run(data.path_full_event_log)

        # Create concrete test samples
        prefix_log_path, suffix_log_path = self._testSampleCreationStep.run(test_log_path=test_log_path)

        # Create ground truth values for test samples
        ground_truth_file_path = self._groundTruthCreationStep.run(prefix_log_path=prefix_log_path,
                                                                   suffix_log_path=suffix_log_path)

        # Train models
        self._trainStep.run(full_event_log_path=data.path_full_event_log,
                            train_base_path=train_base_log_path,
                            train_scarce_path=data.path_train_scarce_log,
                            test_samples_path=prefix_log_path,
                            augmented_data_paths=data.augmented_data)
