import dataclasses
import typing
import pm4py

from pm4py.objects.bpmn.obj import BPMN
from pm4py.objects.log.obj import EventLog
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay


@dataclasses.dataclass
class ConformanceCheckResult:
    case_id: str
    valid: bool
    fitness: float


class ConformanceEvaluator:

    @staticmethod
    def check_conformance_of_log(process_model: BPMN, event_log: EventLog) -> typing.List[ConformanceCheckResult]:
        
        petri_net, initial_marking, final_marking = pm4py.convert_to_petri_net(process_model)
        replayed_traces = token_replay.apply(event_log, petri_net, initial_marking, final_marking)
        results = []
        for i in range(len(event_log)):
            results.append(ConformanceCheckResult(event_log[i].attributes["concept:name"],
                                                  replayed_traces[i]['trace_is_fit'],
                                                  replayed_traces[i]['trace_fitness']))

        return results
