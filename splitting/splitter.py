
from pipelines.step import BasePipelineStep
from splitting.splitter.configuration import SplitterConfiguration


class Splitter(BasePipelineStep):

    def __init__(self, configuration: SplitterConfiguration, verbose=False):
        self._configuration = configuration
        self._verbose = verbose

    def run(self):
        pass

    @staticmethod
    def get_name() -> str:
        return 'TrainTest Split'







