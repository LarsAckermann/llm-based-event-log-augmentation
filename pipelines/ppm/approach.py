import dataclasses
import typing


@dataclasses.dataclass
class Approach:
    name: str
    env_name: str
    dir: str
    hyperparameter: typing.Dict[str, typing.Union[str, int, float]]

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return {
            'name': self.name,
            'env_name': self.env_name,
            'dir': self.dir,
            'hyperparameter': self.hyperparameter
        }

    @staticmethod
    def from_dict(data) -> 'Approach':
        return Approach(
            name=data['name'],
            env_name=data['env_name'],
            dir=data['dir'],
            hyperparameter=data['hyperparameter']
        )
