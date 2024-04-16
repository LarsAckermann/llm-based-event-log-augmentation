import dataclasses
import os.path
import typing
import pm4py
import re

from pipelines.ppm.approach import Approach
from creator.groundtruth_creator import SimpleGroundTruthFileCreator, PredictionTask, TimeUnit
from creator.sample_creator import PrefixCreator
from abc import ABC

from pipelines.ppm.executor.job import Job, DeterminismMode
from pipelines.ppm.executor.job_executor import JobExecutor
from splitting.splitter.time_splitter import TimeSplitter


@dataclasses.dataclass
class InputData:
    path_full_event_log: str
    path_train_scarce_log: str
    augmented_data: typing.Dict[float, str]


class BasePipelineStep(ABC):

    def run(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()


class LoadingStep(BasePipelineStep):
    def __init__(self, input_dir, output_dir):
        self._input_dir = input_dir
        self._output_dir = output_dir

    @staticmethod
    def extract_augmentation_factor(file_name: str) -> float:
        # Regex pattern to capture a floating point number following '_aug_'
        pattern = r'_aug_([0-9]*\.?[0-9]+)\.xes'
        match = re.search(pattern, file_name)

        if match:
            # Return augmentation factor
            return float(match.group(1))
        else:
            # If no match is found, raise an exception
            raise Exception('Expected file_name of form <>_aug_<factor>.xes')

    def load_and_store_full_event_log(self) -> str:
        path = os.path.join(self._input_dir, 'full_event_log.xes')
        assert os.path.isfile(path), f'The required file {path} does not exist'

        full_event_log = pm4py.read_xes(path)
        full_event_log_path = os.path.join(self._output_dir, 'full_event_log.xes')
        pm4py.write_xes(full_event_log, full_event_log_path)

        return full_event_log_path

    def load_and_store_scarce_event_log(self) -> str:
        path = os.path.join(self._input_dir, 'train_scarce.xes')
        assert os.path.isfile(path), f'The required file {path} does not exist'

        scarce_event_log = pm4py.read_xes(path)
        scarce_event_log_path = os.path.join(self._output_dir, 'train_scarce.xes')
        pm4py.write_xes(scarce_event_log, scarce_event_log_path)

        return scarce_event_log_path

    def load_and_store_augmented_data(self) -> typing.Dict[float, str]:
        augmented_logs = [f for f in os.listdir(self._input_dir)
                          if os.path.isfile(os.path.join(self._input_dir, f)) and f.startswith('train_aug')]

        augmented_data = {}
        for augmented_file in augmented_logs:
            augmented_log = pm4py.read_xes(os.path.join(self._input_dir, augmented_file))

            augmented_log_path = os.path.join(self._output_dir, augmented_file)
            pm4py.write_xes(augmented_log, augmented_log_path)

            augmentation_factor = LoadingStep.extract_augmentation_factor(augmented_file)
            augmented_data[augmentation_factor] = augmented_log_path

        return augmented_data

    def run(self) -> InputData:
        os.path.join(self._input_dir, 'full_event_log.xes')
        os.path.join(self._input_dir, 'train_scarce.xes')
        return InputData(
            path_full_event_log=self.load_and_store_full_event_log(),
            path_train_scarce_log=self.load_and_store_scarce_event_log(),
            augmented_data=self.load_and_store_augmented_data()
        )

    @staticmethod
    def get_name() -> str:
        return 'LoadingStep'


class TrainTestSplitStep(BasePipelineStep):
    def __init__(self, output_dir: str, training_size: float, by: str):
        self._output_dir = output_dir
        self._training_size = training_size
        self._by = by

    def run(self, event_log_path: str) -> typing.Tuple[str, str]:
        event_log = pm4py.read_xes(event_log_path)
        splitter = TimeSplitter()
        split_result = splitter.split(event_log=event_log, training_size=self._training_size, by=self._by)

        assert len(split_result) == 1, f'Something got wrong during splitting, expected exactly one split ' \
                                       f'result but got {len(split_result)}'

        train_base_log = pm4py.convert_to_dataframe(split_result[0].train_log)
        test_log = pm4py.convert_to_dataframe(split_result[0].test_log)

        train_base_log_path = os.path.join(self._output_dir, 'train_base.xes')
        pm4py.write_xes(train_base_log, train_base_log_path)

        test_log_path = os.path.join(self._output_dir, 'test.xes')
        pm4py.write_xes(test_log, test_log_path)

        return train_base_log_path, test_log_path

    @staticmethod
    def get_name() -> str:
        return 'TrainTestSplitStep'


class TestSampleCreationStep(BasePipelineStep):

    def __init__(self, min_pref_length: int, output_dir: str):
        self._min_pref_length = min_pref_length
        self._output_dir = output_dir

    def run(self, test_log_path: str) -> typing.Tuple[str, str]:
        creator = PrefixCreator(self._min_pref_length)

        test_log = pm4py.read_xes(test_log_path)
        prefix_log, suffix_log = creator.create_samples(pm4py.convert_to_event_log(test_log))

        prefix_log_path = os.path.join(self._output_dir, 'test_pref.xes')
        pm4py.write_xes(prefix_log, prefix_log_path)

        suffix_log_path = os.path.join(self._output_dir, 'test_suf.xes')
        pm4py.write_xes(suffix_log, suffix_log_path)

        return prefix_log_path, suffix_log_path

    @staticmethod
    def get_name() -> str:
        return 'TestSampleCreationStep'


class GroundTruthCreationStep(BasePipelineStep):

    def __init__(self, output_dir: str,
                 prediction_tasks: typing.List[PredictionTask],
                 time_unit: TimeUnit = TimeUnit.DAYS):
        self._output_dir = output_dir
        self._prediction_tasks = prediction_tasks
        self._time_unit = time_unit

    def run(self, prefix_log_path: str, suffix_log_path: str) -> str:
        creator = SimpleGroundTruthFileCreator(prediction_targets=self._prediction_tasks,
                                               time_unit=self._time_unit)

        prefix_log = pm4py.read_xes(prefix_log_path)
        suffix_log = pm4py.read_xes(suffix_log_path)

        true_result_df = creator.create_ground_truth_file(prefix_log=pm4py.convert_to_event_log(prefix_log),
                                                          suffix_log=pm4py.convert_to_event_log(suffix_log))

        ground_truth_file_path = os.path.join(self._output_dir, 'true_result.csv')
        true_result_df.to_csv(ground_truth_file_path, sep='\t', index=False)

        return ground_truth_file_path

    @staticmethod
    def get_name() -> str:
        return 'GroundTruthCreationStep'


class TrainStep(BasePipelineStep):
    def __init__(self,
                 approaches: typing.List[Approach],
                 output_dir: str,
                 deterministic: DeterminismMode | None
                 ):

        self._approaches = approaches
        self._output_dir = output_dir
        self._job_dir = os.path.join(self._output_dir, '.jobs')
        os.makedirs(self._job_dir, exist_ok=True)

        self._deterministic = deterministic

    def create_jobs(self,
                    run_dir: str,
                    training_file_path: str,
                    test_samples_file_path: str,
                    full_event_log_path: str) -> typing.List[Job]:
        jobs = []
        # Create jobs and subdirectories for approaches
        for approach in self._approaches:
            approach_dir = os.path.join(run_dir, approach.name)
            os.makedirs(approach_dir, exist_ok=True)

            jobs.append(Job(
                approach=approach,
                dataset='',
                path_training_file=training_file_path,
                path_test_file=test_samples_file_path,
                path_complete_log=full_event_log_path,
                job_directory=approach_dir,
                metadata={},
                determinism=self._deterministic
            ))
        return jobs

    def run(self,
            full_event_log_path: str,
            train_base_path: str,
            train_scarce_path: str,
            test_samples_path: str,
            augmented_data_paths: typing.Dict[float, str]):

        jobs = []

        # Create directory and jobs for base run
        base_run_dir = os.path.join(self._output_dir, 'base')
        os.makedirs(base_run_dir, exist_ok=True)
        jobs.extend(self.create_jobs(run_dir=base_run_dir,
                                     training_file_path=train_base_path,
                                     test_samples_file_path=test_samples_path,
                                     full_event_log_path=full_event_log_path))

        # Create directory and jobs for scarcity run
        scarce_run_dir = os.path.join(self._output_dir, 'scarce')
        os.makedirs(scarce_run_dir, exist_ok=True)
        jobs.extend(self.create_jobs(run_dir=scarce_run_dir,
                                     training_file_path=train_scarce_path,
                                     test_samples_file_path=test_samples_path,
                                     full_event_log_path=full_event_log_path))

        # Create directories for augmented runs
        for augmented_run in augmented_data_paths.keys():
            augmented_run_dir = os.path.join(self._output_dir, f'aug_{augmented_run}')
            os.makedirs(augmented_run_dir, exist_ok=True)

            # Create jobs and subdirectories for approaches
            for approach in self._approaches:
                approach_dir = os.path.join(augmented_run_dir, approach.name)
                os.makedirs(approach_dir, exist_ok=True)

                jobs.extend(self.create_jobs(run_dir=approach_dir,
                                             training_file_path=augmented_data_paths[augmented_run],
                                             test_samples_file_path=test_samples_path,
                                             full_event_log_path=full_event_log_path))

        executor = JobExecutor(self._job_dir, jobs, verbose=True)
        executor.run()

    @staticmethod
    def get_name() -> str:
        return 'TrainStep'
