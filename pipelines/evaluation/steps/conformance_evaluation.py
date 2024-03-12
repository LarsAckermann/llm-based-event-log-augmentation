import pandas as pd
import dataclasses
import pm4py
import typing

from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep
from pm4py.objects.bpmn.obj import BPMN
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from utils import event_log_utils


@dataclasses.dataclass
class ConformanceCheckResult:
    case_id: str
    valid: bool
    fitness: float


class ConformanceEvaluation(BaseEvaluationPipelineStep):

    def run(self, original_event_log: pd.DataFrame,
            augmented_event_logs: typing.List[pd.DataFrame],
            augmentation_factors: typing.List[str],
            reference_log: typing.Optional[pd.DataFrame] = None,
            process_model: typing.Optional[BPMN] = None
            ):

        process_model_conformance = {}
        if process_model is not None:
            for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
                results_df = self.check_conformance_against_process_model(event_log, process_model)
                process_model_conformance[aug_factor] = {
                    'Accuracy': self.get_accuracy(results_df)
                }

        reference_conformance = {}
        if reference_log is not None:
            for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
                results_df = self.check_conformance_against_event_log(event_log, reference_log)
                reference_conformance[aug_factor] = {
                    'Accuracy': self.get_accuracy(results_df)
                }

        return reference_conformance, process_model_conformance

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
