from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep


class ConformanceEvaluation(BaseEvaluationPipelineStep):

    def run(self, **kwargs):
        pass

    @staticmethod
    def get_name() -> str:
        return 'ConformanceEvaluation'
