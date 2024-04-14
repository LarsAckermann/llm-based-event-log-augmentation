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

    def __init__(self, event_log_full: pd.DataFrame,
                 train_scarcity: pd.DataFrame,
                 train_aug: typing.List[pd.DataFrame],
                 augmentation_factors: typing.List[str],
                 process_model: typing.Optional[BPMN] = None):
        assert len(train_aug) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(train_aug)} ' \
                                                                       f'and {len(augmentation_factors)}'
        self.event_log_full = event_log_full
        self.train_aug = train_aug
        self.augmentation_factors = augmentation_factors
        self.process_model = process_model
        self.train_scarcity = train_scarcity

        # Results
        self.process_model_conformance = {}
        self.reference_conformance = {}

    def get_only_augmented_traces(self, aug_event_log: pd.DataFrame, event_log: pd.DataFrame):
        non_aug_traces = event_log_utils.get_case_ids(event_log)
        return aug_event_log.loc[~aug_event_log['case:concept:name'].isin(non_aug_traces)]

    def run(self):
        if self.process_model is not None:
            for event_log, aug_factor in zip(self.train_aug, self.augmentation_factors):
                results_df = self.check_conformance_against_process_model(event_log, self.process_model)

                only_augmented_traces = self.get_only_augmented_traces(event_log, self.train_scarcity)
                results_only_augmented_df = self.check_conformance_against_process_model(only_augmented_traces, self.process_model)

                self.process_model_conformance[aug_factor] = {
                    'Anteil korrekter Traces [gesamt] (Accuracy)': self.get_accuracy(results_df),
                    'Anteil korrekter Traces [in den augmentierten Daten] (Accuracy)': self.get_accuracy(results_only_augmented_df)
                }

        if self.event_log_full is not None:
            for event_log, aug_factor in zip(self.train_aug, self.augmentation_factors):
                results_df = self.check_conformance_against_event_log(event_log, self.event_log_full)

                only_augmented_traces = self.get_only_augmented_traces(event_log, self.train_scarcity)
                print(only_augmented_traces)
                results_only_augmented_df = self.check_conformance_against_event_log(only_augmented_traces,
                                                                                         self.event_log_full)
                self.reference_conformance[aug_factor] = {
                    'Anteil korrekter Traces [gesamt} (Accuracy)': self.get_accuracy(results_df),
                    'Anteil korrekter Traces [in den augmentierten Daten] (Accuracy)': self.get_accuracy(
                        results_only_augmented_df)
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
        if len(results_df) > 0:
            return sum(results_df['valid']) / len(results_df)
        return None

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
