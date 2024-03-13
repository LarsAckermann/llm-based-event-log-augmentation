import pandas as pd
import typing
import os
import json
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from utils import event_log_utils
from utils.viz import PlotExporter


class TraceVariantsEvaluation(BaseEvaluationPipelineStep):

    def __init__(self,
                 original_event_log: pd.DataFrame,
                 augmented_event_logs: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str]):
        assert len(augmented_event_logs) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(augmented_event_logs)} ' \
                                                                       f'and {len(augmentation_factors)}'
        self.original_event_log = original_event_log
        self.augmented_event_logs = augmented_event_logs
        self.augmentation_factors = augmentation_factors

        # Results
        self.new_variants = {}

    def run(self):
        original_variants = event_log_utils.get_variants(self.original_event_log)

        for event_log, aug_factor in zip(self.augmented_event_logs, self.augmentation_factors):
            event_log_variants = event_log_utils.get_variants(event_log)
            new_variants = event_log_variants.difference(original_variants)
            self.new_variants[aug_factor] = [v for v in new_variants]

    def print_to_console(self):
        report = '\n########################################\n TRACE VARIANTS EVALUATION ' \
                 '\n########################################\n'

        for aug_factor in self.new_variants.keys():
            report = report + f'Aug. Factor {aug_factor}: {len(self.new_variants[aug_factor])} new variants found\n'
            for variant in self.new_variants[aug_factor]:
                report = report + f'\t\t {variant} \n'

        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        with open(os.path.join(result_dir, 'trace_variants_evaluation.json'), 'w', encoding='utf8') as f:
            json.dump(self.new_variants, f)

    @staticmethod
    def get_name() -> str:
        return 'TraceVariantsEvaluation'


