import os
import typing
import shutil
from abc import ABC

from executor.determinism_mode import DeterminismMode
from executor.job import Job
from executor.job_executor import JobExecutor
from model.approach import Approach


class BasePipelineStep(ABC):

    def run(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()


class PreparationStep(BasePipelineStep):
    def __init__(self, output_dir: str, input_dir: str):
        self._output_dir = output_dir
        self._input_dir = input_dir

    def extract_relevant_runs(self, prompt_dir: str) -> typing.List[str]:
        required_files = [
            'process_model_conformance_results.json',
            'trace_variants_evaluation_metrics.json',
            'event_log_characteristics_evaluation.json'
        ]

        all_runs = os.listdir(prompt_dir)
        relevant_runs = []
        for run in all_runs:
            exists = True
            for required_file in required_files:
                if os.path.exists(os.path.join(prompt_dir, run, required_file)) is False:
                    exists = False
            if exists:
                relevant_runs.append(run)

        print(f'All runs: {len(all_runs)}')
        print(f'Relevant runs: {len(relevant_runs)}')
        return relevant_runs

    def convert_aug_factor_to_float(self, aug_factor: str) -> float:
        return int(aug_factor.split('.')[0]) / 10

    def rename_train_aug(self, file_name) -> str:
        parts = file_name.split('_')
        if len(parts) == 3:
            return f'{parts[0]}_{parts[1]}_gpt_{self.convert_aug_factor_to_float(parts[2])}.xes'
        if len(parts) == 4:
            return f'{parts[0]}_{parts[1]}_{parts[2]}_{self.convert_aug_factor_to_float(parts[3])}.xes'
        raise ValueError(f'Invalid file name {file_name}')

    def run(self, all_prompts: typing.List[str], full_event_log_path: str, train_scarce_log_path: str):
        # Copy full event log and train_scarce
        shutil.copy(src=full_event_log_path,
                    dst=os.path.join(self._output_dir, 'full_event_log.xes'))
        shutil.copy(src=train_scarce_log_path,
                    dst=os.path.join(self._output_dir, 'train_scarce.xes'))

        # Create folders for runs and copy dataset statistic and augmented files
        for prompt in all_prompts:
            relevant_runs_for_prompt = self.extract_relevant_runs(os.path.join(self._input_dir, prompt))
            for relevant_run in relevant_runs_for_prompt:
                source_run_dir = os.path.join(self._input_dir, prompt, relevant_run)
                target_run_dir = os.path.join(self._output_dir, prompt, relevant_run)

                os.makedirs(target_run_dir, exist_ok=True)

                shutil.copy(src=os.path.join(source_run_dir, 'event_log_characteristics_evaluation.json'),
                            dst=os.path.join(target_run_dir, 'event_log_characteristics_evaluation.json'))
                shutil.copy(src=os.path.join(source_run_dir, 'process_model_conformance_results.json'),
                            dst=os.path.join(target_run_dir, 'process_model_conformance_results.json'))
                shutil.copy(src=os.path.join(source_run_dir, 'trace_variants_evaluation_metrics.json'),
                            dst=os.path.join(target_run_dir, 'trace_variants_evaluation_metrics.json'))

                files = [f for f in os.listdir(source_run_dir) if os.path.isfile(os.path.join(source_run_dir, f))]
                augmented_files = [f for f in files if f.startswith('train_aug')]
                for aug_file in augmented_files:
                    shutil.copy(src=os.path.join(source_run_dir, aug_file),
                                dst=os.path.join(target_run_dir, self.rename_train_aug(aug_file)))


    @staticmethod
    def get_name() -> str:
        return 'PreparationStep'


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

    @staticmethod
    def get_augmented_files(directory: str):
        files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
        augmented_files = [f for f in files if f.startswith('train_aug')]
        return augmented_files

    def run(self,
            full_event_log_path: str,
            train_base_log_path: str,
            train_scarce_log_path: str,
            test_samples_path: str,
            all_prompts: typing.List[str]
            ):

        jobs = []
        # Create jobs for base
        base_run_dir = os.path.join(self._output_dir, 'base')
        os.makedirs(base_run_dir, exist_ok=True)
        jobs.extend(self.create_jobs(run_dir=base_run_dir,
                                     training_file_path=train_base_log_path,
                                     test_samples_file_path=test_samples_path,
                                     full_event_log_path=full_event_log_path))

        # Create jobs for scarce
        scarce_run_dir = os.path.join(self._output_dir, 'scarce')
        os.makedirs(scarce_run_dir, exist_ok=True)
        jobs.extend(self.create_jobs(run_dir=scarce_run_dir,
                                     training_file_path=os.path.join(self._output_dir, 'train_scarce.xes'),
                                     test_samples_file_path=test_samples_path,
                                     full_event_log_path=full_event_log_path))

        # Create jobs for the different augmentations
        for prompt in all_prompts:
            prompt_dir = os.path.join(self._output_dir, prompt)
            runs_for_prompt = os.listdir(prompt_dir)
            for run in runs_for_prompt:
                for aug_file in self.get_augmented_files(os.path.join(prompt_dir, run)):
                    jobs.extend(self.create_jobs(
                        run_dir=os.path.join(prompt_dir, run),
                        training_file_path=os.path.join(prompt_dir, run, aug_file),
                        test_samples_file_path=test_samples_path,
                        full_event_log_path=full_event_log_path))

        print(jobs)
        print(len(jobs))

        executor = JobExecutor(self._job_dir, jobs, verbose=True)
        executor.run()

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

    @staticmethod
    def get_name() -> str:
        return 'TrainStep'
