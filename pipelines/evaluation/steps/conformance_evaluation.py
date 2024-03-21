import pandas as pd
import dataclasses
import pm4py
import typing
import json
import os

from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from pm4py.objects.bpmn.obj import BPMN
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from utils import event_log_utils
from utils.viz import PlotExporter


@dataclasses.dataclass
class ConformanceCheckResult:
    case_id: str
    valid: bool
    fitness: float


class ConformanceEvaluation(BaseEvaluationPipelineStep):

    def __init__(self, original_event_log: pd.DataFrame,
                 augmented_event_logs: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str],
                 reference_log: typing.Optional[pd.DataFrame] = None,
                 process_model: typing.Optional[BPMN] = None):
        assert len(augmented_event_logs) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(augmented_event_logs)} ' \
                                                                       f'and {len(augmentation_factors)}'
        self.original_event_log = original_event_log
        self.augmented_event_logs = augmented_event_logs
        self.augmentation_factors = augmentation_factors
        self.reference_log = reference_log
        self.process_model = process_model

        # Results
        self.process_model_conformance = {}
        self.reference_conformance = {}

    def run(self):
        if self.process_model is not None:
            for event_log, aug_factor in zip(self.augmented_event_logs, self.augmentation_factors):
                results_df = self.check_conformance_against_process_model(event_log, self.process_model)
                self.process_model_conformance[aug_factor] = {
                    'Accuracy': self.get_accuracy(results_df)
                }

        if self.reference_log is not None:
            for event_log, aug_factor in zip(self.augmented_event_logs, self.augmentation_factors):
                results_df = self.check_conformance_against_event_log(event_log, self.reference_log)
                self.reference_conformance[aug_factor] = {
                    'Accuracy': self.get_accuracy(results_df)
                }

        return self.reference_conformance, self.process_model_conformance

    def print_to_console(self):
        report = '\n########################################\n CONFORMANCE EVALUATION ' \
                 '\n########################################\n'
        report = report + 'PROCESS MODEL CONFORMANCE RESULTS: \n'
        for key in self.process_model_conformance.keys():
            report = report + f'Augmentation Factor: {key} \n'
            for metric in self.process_model_conformance[key].keys():
                report = report + f'\t{metric}: {self.process_model_conformance[key][metric]}\n'

        report = report + 'REFERENCE LOG CONFORMANCE RESULTS: \n'
        for key in self.reference_conformance.keys():
            report = report + f'Augmentation Factor: {key} \n'
            for metric in self.reference_conformance[key].keys():
                report = report + f'\t{metric}: {self.reference_conformance[key][metric]}\n'

        print(report)

    def store_results(self, result_dir: str, visualizer: PlotExporter):
        with open(os.path.join(result_dir, 'process_model_conformance_results.json'), 'w', encoding='utf8') as f:
            json.dump(self.process_model_conformance, f)

        with open(os.path.join(result_dir, 'reference_log_conformance_results.json'), 'w', encoding='utf8') as f:
            json.dump(self.reference_conformance, f)

    @staticmethod
    def get_accuracy(results_df: pd.DataFrame):
        return sum(results_df['valid']) / len(results_df)

    @staticmethod
    def check_conformance_against_event_log(event_log: pd.DataFrame, reference_event_log: pd.DataFrame):
        all_trace_variants = event_log_utils.get_variants(reference_event_log)

        results = []
        for case_id, trace in event_log.groupby('case:concept:name'):
            variant = ' '.join([event['concept:name'] + "|" for _, event in trace.iterrows()])
            if variant in all_trace_variants:
                results.append(ConformanceCheckResult(case_id=case_id, valid=True, fitness=-1))
            else:
                results.append(ConformanceCheckResult(case_id=case_id, valid=False, fitness=-1))

        return pd.DataFrame(results)

    @staticmethod
    def check_conformance_against_process_model(event_log: pd.DataFrame, process_model: BPMN):
        petri_net, initial_marking, final_marking = pm4py.convert_to_petri_net(process_model)
        replayed_traces = token_replay.apply(event_log, petri_net, initial_marking, final_marking)

        results = []
        for i, (case_id, _) in enumerate(event_log.groupby('case:concept:name')):
            results.append(ConformanceCheckResult(case_id=case_id,
                                                  valid=replayed_traces[i]['trace_is_fit'],
                                                  fitness=replayed_traces[i]['trace_fitness']))
        return pd.DataFrame(results)

    @staticmethod
    def get_name() -> str:
        return 'ConformanceEvaluation'
