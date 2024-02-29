import os.path
import typing
import pm4py
from pm4py.objects.log.obj import EventLog

from approaches.approach import Approach
from creator.groundtruth_creator import SimpleGroundTruthFileCreator, PredictionTask, TimeUnit
from creator.sample_creator import PrefixCreator
from abc import ABC

from executor.job import Job
from executor.job_executor import JobExecutor
from persistence.xes_writer import XesExporter


class BasePipelineStep(ABC):

    def run(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()


class LoadingStep(BasePipelineStep):

    def run(self, test_log_file: str):
        assert os.path.isfile(test_log_file), f'The required file {test_log_file} does not exist'
        test_log_df = pm4py.read_xes(test_log_file)
        test_log = pm4py.convert_to_event_log(test_log_df)

        return test_log

    @staticmethod
    def get_name() -> str:
        return 'LoadingStep'


class TestSampleCreationStep(BasePipelineStep):

    def __init__(self, min_pref_length: int, target_dir: str):
        self._min_pref_length = min_pref_length
        self._target_dir = target_dir

    def run(self, test_log: EventLog):
        creator = PrefixCreator(self._min_pref_length)
        prefix_log, suffix_log = creator.create_samples(test_log)

        XesExporter.write_xes(self._target_dir, 'test_pref', prefix_log)
        XesExporter.write_xes(self._target_dir, 'test_suf', suffix_log)

        return prefix_log, suffix_log

    @staticmethod
    def get_name() -> str:
        return 'TestSampleCreationStep'


class GroundtruthCreationStep(BasePipelineStep):

    def __init__(self, target_dir: str, prediction_tasks: typing.List[PredictionTask], time_unit: TimeUnit = TimeUnit.DAYS):
        self._target_dir = target_dir
        self._prediction_tasks = prediction_tasks
        self._time_unit = time_unit

    def run(self, prefix_log: EventLog, suffix_log: EventLog):
        creator = SimpleGroundTruthFileCreator(prediction_targets=self._prediction_tasks, time_unit=self._time_unit)
        true_result_df = creator.create_ground_truth_file(prefix_log=prefix_log, suffix_log=suffix_log)

        true_result_df.to_csv(os.path.join(self._target_dir, 'true_result.csv'), sep='\t', index=False)

        return None

    @staticmethod
    def get_name() -> str:
        return 'GroundtruthCreationStep'


class TrainStep(BasePipelineStep):
    def __init__(self, approaches: typing.List[Approach], data_dir: str, job_directory: str):
        self._approaches = approaches
        self._data_dir = data_dir
        self._job_directory = job_directory

    @staticmethod
    def parse_file_name(file_name: str) -> str:
        parts = file_name.split('_')
        assert len(parts) == 2, f'Incorrect format, expected a file name of form train_augfactor'
        return parts[1].split('.')[0]

    def run(self):
        train_runs = [f for f in os.listdir(self._data_dir)
                      if os.path.isfile(os.path.join(self._data_dir, f)) and f.startswith('train')]
        test_samples = os.path.join(self._data_dir, 'test_pref.xes')
        complete_log = os.path.join(self._data_dir, 'preprocessed.xes')

        augmentation_factors = []
        print(train_runs)
        for train_file in train_runs:
            augmentation_factors.append(TrainStep.parse_file_name(train_file))

        print(augmentation_factors)

        jobs = []
        for aug_factor in augmentation_factors:
            aug_dir = os.path.join(self._data_dir, aug_factor)
            os.makedirs(aug_dir, exist_ok=True)

            for approach in self._approaches:
                approach_dir = os.path.join(aug_dir, approach.name)
                os.makedirs(approach_dir, exist_ok=True)

                jobs.append(Job(
                    approach=approach,
                    dataset='',
                    iteration=0,
                    fold=0,
                    path_training_file=os.path.join(self._data_dir, f'train_{aug_factor}.xes'),
                    path_test_file=test_samples,
                    path_complete_log=complete_log,
                    job_directory=approach_dir,
                    seed=42,
                    metadata={}
                ))


        executor = JobExecutor(self._job_directory, jobs)
        executor.run()

    @staticmethod
    def get_name() -> str:
        return 'TrainStep'
