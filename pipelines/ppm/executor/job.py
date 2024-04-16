import dataclasses
import typing

from pipelines.ppm.executor.determinism_mode import DeterminismMode
from pipelines.ppm.pipeline import Approach


@dataclasses.dataclass
class Job:
    approach: Approach
    dataset: str
    path_training_file: str
    path_test_file: str
    path_complete_log: str
    job_directory: str
    metadata: typing.Dict[str, typing.Any]
    determinism: typing.Optional[DeterminismMode]

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return {
            'approach': self.approach.to_dict(),
            'dataset': self.dataset,
            'path_training_file': self.path_training_file,
            'path_test_file': self.path_test_file,
            'path_complete_log': self.path_complete_log,
            'job_directory': self.job_directory,
            'metadata': self.metadata,
            'determinism': self.determinism.to_dict() if self.determinism is not None else None
        }

    @staticmethod
    def from_dict(data) -> 'Job':
        return Job(
            approach=Approach.from_dict(data['approach']),
            dataset=data['dataset'],
            path_training_file=data['path_training_file'],
            path_test_file=data['path_test_file'],
            path_complete_log=data['path_complete_log'],
            job_directory=data['job_directory'],
            metadata=data['metadata'],
            determinism=DeterminismMode.from_dict(data['determinism']) if 'determinism' in data.keys() else None
        )

    def get_conda_command(self):
        params = f'--original_data {self.path_complete_log} ' \
                 f'--train_data {self.path_training_file} ' \
                 f'--test_data {self.path_test_file} ' \
                 f'--result_dir {self.job_directory} '

        if self.determinism is not None:
            params = params + f'--seed {self.determinism.seed} ' \
                              f'--mode {self.determinism.mode.value} '

        for param in self.approach.hyperparameter.keys():
            params = params + f'--{param} {str(self.approach.hyperparameter[param])} '

        return f'conda run --no-capture-output -n {self.approach.env_name} python {self.approach.dir} {params}'

