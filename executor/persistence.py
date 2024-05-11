import typing
import json
import os

from pipelines.ppm.executor.job import Job


class JsonJobExporter:
    def __init__(self, target_file: str):
        self._target_file = target_file

    def save(self, jobs: typing.List[Job], verbose=False):
        if verbose:
            print(f'Storing {len(jobs)} jobs in {self._target_file}.')
        os.makedirs(os.path.dirname(self._target_file), exist_ok=True)
        with open(self._target_file, 'w', encoding='utf8') as f:
            for job in jobs:
                line = json.dumps(job.to_dict())
                f.write(f'{line}\n')
        if verbose:
            print(f'Done!')


class JsonJobImporter:
    def __init__(self, file_path: str):
        self._file_path = file_path

    def load(self, verbose=False) -> typing.List[Job]:
        if verbose:
            print(f'Loading jobs from {self._file_path}')

        jobs: typing.List[Job] = []
        with open(self._file_path, 'r', encoding='utf8') as f:
            for line in f:
                data = json.loads(line)
                jobs.append(Job.from_dict(data))

        if verbose:
            print('Done!')
        return jobs
