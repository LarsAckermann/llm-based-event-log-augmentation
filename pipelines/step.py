from abc import ABC


class BasePipelineStep(ABC):

    def run(self):
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()


