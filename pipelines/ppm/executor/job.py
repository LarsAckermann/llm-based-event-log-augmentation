import dataclasses
import typing

from pipelines.ppm.pipeline import Approach


@dataclasses.dataclass
class Job:
    approach: Approach
    dataset: str
    iteration: int
    fold: int
    path_training_file: str
    path_test_file: str
    path_complete_log: str
    job_directory: str
    seed: int
    metadata: typing.Dict[str, typing.Any]

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return {
            'approach': self.approach.to_dict(),
            'dataset': self.dataset,
            'iteration': self.iteration,
            'fold': self.fold,
            'path_training_file': self.path_training_file,
            'path_test_file': self.path_test_file,
            'path_complete_log': self.path_complete_log,
            'job_directory': self.job_directory,
            'seed': self.seed,
            'metadata': self.metadata
        }

    @staticmethod
    def from_dict(data) -> 'Job':
        return Job(
            approach=Approach.from_dict(data['approach']),
            dataset=data['dataset'],
            iteration=data['iteration'],
            fold=data['fold'],
            path_training_file=data['path_training_file'],
            path_test_file=data['path_test_file'],
            path_complete_log=data['path_complete_log'],
            job_directory=data['job_directory'],
            seed=data['seed'],
            metadata=data['metadata']
        )

    def get_conda_command(self):
        params = f'--original_data {self.path_complete_log} ' \
                 f'--train_data {self.path_training_file} ' \
                 f'--test_data {self.path_test_file} ' \
                 f'--result_dir {self.job_directory} '
             #    f'--seed {self.seed} '
        for param in self.approach.hyperparameter.keys():
            params = params + f'--{param} {str(self.approach.hyperparameter[param])} '

        return f'conda run --no-capture-output -n {self.approach.env_name} python {self.approach.dir} {params}'

