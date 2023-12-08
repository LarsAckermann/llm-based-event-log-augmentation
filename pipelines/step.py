from abc import ABC


class BasePipelineStep(ABC):

    def run(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def get_name(self) -> str:
        raise NotImplementedError()


