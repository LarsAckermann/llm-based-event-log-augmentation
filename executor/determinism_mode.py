import dataclasses
import typing
from enum import Enum


class ReproducibilityMode(Enum):
    GPU_MODE = 'GPU'
    CPU_MODE = 'CPU'


@dataclasses.dataclass
class DeterminismMode:
    seed: int
    mode: ReproducibilityMode

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return {
            'seed': self.seed,
            'mode': self.mode.value
        }

    @staticmethod
    def from_dict(data) -> 'DeterminismMode':
        return DeterminismMode(
            seed=data['seed'],
            mode=ReproducibilityMode(data['mode'])
        )
