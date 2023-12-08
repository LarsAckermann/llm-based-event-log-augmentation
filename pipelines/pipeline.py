from abc import ABC


class BasePipeline(ABC):

    def __init__(self, steps):
        self._steps = steps

    def run(self):
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()