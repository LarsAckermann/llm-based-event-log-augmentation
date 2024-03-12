from abc import ABC
from utils.viz import PlotExporter


class BaseEvaluationPipelineStep(ABC):

    def run(self):
        raise NotImplementedError()

    def print_to_console(self):
        raise NotImplementedError()

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        raise NotImplementedError()

    @staticmethod
    def get_name() -> str:
        raise NotImplementedError()
