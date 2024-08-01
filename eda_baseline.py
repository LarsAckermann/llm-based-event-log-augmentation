import os
import typing
import shutil

from executor.determinism_mode import DeterminismMode
from executor.job import Job
from model.approach import Approach


def train_augmentations(event_log_dir: str):

    trials = [d for d in os.listdir(run_dir)
              if os.path.isdir(os.path.join(run_dir, d))]

    jobs = []
    for trial in trials:
        for approach in approaches:
            approach_dir = os.path.join(run_dir, trial, approach.name)
            os.makedirs(approach_dir, exist_ok=True)

            files = [d for d in os.listdir(os.path.join(run_dir, trial)) if d.startswith('train_aug')]

            if len(files) == 1:
                shutil.copy(src=os.path.join(run_dir, trial, files[0]),
                            dst=os.path.join(output_dir, run, trial, files[0]))

                jobs.append(Job(
                    approach=approach,
                    dataset='',
                    path_training_file=os.path.join(run_dir, trial, files[0]),
                    path_test_file=test_file_path,
                    path_complete_log=full_event_log_path,
                    job_directory=approach_dir,
                    metadata={},
                    determinism=determinism
                ))
            else:
                print(f'WARNING: {os.path.join(run_dir, trial)} contains no augmented file')
