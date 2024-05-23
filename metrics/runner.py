import pm4py

from metrics.levenshtein_distance import LevenstheinSimilarityMetric
from metrics.partial_conformance import DfgDataMetric
from metrics.prefix_suffix_similarity import PrefixSuffixMetric
from metrics.trace_recall import TraceRecall

metrics = [
    PrefixSuffixMetric(),
    LevenstheinSimilarityMetric(),
    DfgDataMetric(),
    TraceRecall()
]

full_event_log = pm4py.read_xes(r'D:\LLM_Experiments\f1Score14\full_event_log.xes')
scarce_event_log = pm4py.read_xes(r'D:\LLM_Experiments\f1Score14\scarce_event_log.xes')
augmented_event_log = pm4py.read_xes(r'D:\LLM_Experiments\f1Score14\2024-05-22_18-50-24_train_0.05_aug_1.5_refactored_5_runs\train_aug_15.xes')

for metric in metrics:
    print(f'{metric.get_name()}:')
    score = metric.calculate(full_event_log=full_event_log,
                             scarce_event_log=scarce_event_log,
                             augmented_event_log=augmented_event_log)
    print(score)
