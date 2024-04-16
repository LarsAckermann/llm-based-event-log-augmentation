import os
import typing
import uuid

from pipelines.ppm.approach import Approach
from creator.groundtruth_creator import PredictionTask, TimeUnit
from pipelines.ppm.steps import LoadingStep, TestSampleCreationStep, GroundtruthCreationStep, TrainStep


class PpmPipeline:
    def __init__(self, data_dir: str, min_pref_length: int, approaches: typing.List[Approach],
                 prediction_tasks: typing.List[PredictionTask], time_unit: TimeUnit, job_directory: str):
        self._data_dir = data_dir
        self._min_pref_length = min_pref_length
        self._approaches = approaches
        self._predictionTasks = prediction_tasks
        self._time_unit = time_unit
        self._job_directory = os.path.join(job_directory, str(uuid.uuid4()))
        os.makedirs(self._job_directory, exist_ok=True)

        self._loadingStep = LoadingStep()
        self._testSampleCreationStep = TestSampleCreationStep(min_pref_length=self._min_pref_length,
                                                              target_dir=self._data_dir)
        self._groundTruthCreationStep = GroundtruthCreationStep(target_dir=self._data_dir,
                                                                prediction_tasks=self._predictionTasks,
                                                                time_unit=self._time_unit)
        self._trainStep = TrainStep(approaches=self._approaches,
                                    data_dir=self._data_dir,
                                    job_directory=self._job_directory)

    def run(self):
        test_log = self._loadingStep.run(os.path.join(self._data_dir, 'test.xes'))
        prefix_log, suffix_log = self._testSampleCreationStep.run(test_log=test_log)
        self._groundTruthCreationStep.run(prefix_log=prefix_log, suffix_log=suffix_log)
        self._trainStep.run()
