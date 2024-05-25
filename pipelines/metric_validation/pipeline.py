import os
import typing

from model.approach import Approach
from creator.groundtruth_creator import PredictionTask, TimeUnit
from executor.determinism_mode import DeterminismMode
from pipelines.metric_validation.steps import TrainStep, PreparationStep
from pipelines.ppm.steps import TestSampleCreationStep, GroundTruthCreationStep, TrainTestSplitStep


class MetricValidationPipeline:
    def __init__(self,
                 input_dir: str,
                 output_dir: str,
                 min_pref_length: int,
                 training_size: float,
                 approaches: typing.List[Approach],
                 prediction_tasks: typing.List[PredictionTask],
                 time_unit: TimeUnit,
                 determinism: DeterminismMode = None):
        self._input_dir = input_dir
        self._output_dir = output_dir
        self._min_pref_length = min_pref_length
        self._training_size = training_size
        self._approaches = approaches
        self._prediction_tasks = prediction_tasks
        self._time_unit = time_unit
        self._determinism = determinism

        self._preparationStep = PreparationStep(output_dir=self._output_dir,
                                                input_dir=self._input_dir)
        self._splittingStep = TrainTestSplitStep(output_dir=self._output_dir,
                                                 training_size=training_size,
                                                 by='first')

        self._testSampleCreationStep = TestSampleCreationStep(min_pref_length=self._min_pref_length,
                                                              output_dir=self._output_dir)
        self._groundTruthCreationStep = GroundTruthCreationStep(output_dir=self._output_dir,
                                                                prediction_tasks=self._prediction_tasks,
                                                                time_unit=self._time_unit)
        self._trainStep = TrainStep(approaches=self._approaches,
                                    output_dir=self._output_dir,
                                    deterministic=self._determinism)

    def run(self):
        all_prompts = [prompt_dir for prompt_dir in os.listdir(self._input_dir)
                       if os.path.isdir(os.path.join(self._input_dir, prompt_dir))]
        #all_prompts.remove('cot')
        #print(all_prompts)

        # Prepare output directory
        os.makedirs(self._output_dir, exist_ok=True)
        self._preparationStep.run(all_prompts=all_prompts,
                                  full_event_log_path=os.path.join(self._input_dir, 'full_event_log.xes'),
                                  train_scarce_log_path=os.path.join(self._input_dir, 'train_scarce.xes'))

        # Extract test data
        train_base_log_path, test_log_path = self._splittingStep.run(os.path.join(self._output_dir, 'full_event_log.xes'))

        # Create concrete test samples
        prefix_log_path, suffix_log_path = self._testSampleCreationStep.run(test_log_path=test_log_path)

        # Create ground truth values for test samples
        ground_truth_file_path = self._groundTruthCreationStep.run(prefix_log_path=prefix_log_path,
                                                                   suffix_log_path=suffix_log_path)

        # Train Models
        self._trainStep.run(full_event_log_path=os.path.join(self._output_dir, 'full_event_log.xes'),
                            train_base_log_path=train_base_log_path,
                            train_scarce_log_path=os.path.join(self._output_dir, 'train_scarce.xes'),
                            test_samples_path=prefix_log_path,
                            all_prompts=all_prompts)






