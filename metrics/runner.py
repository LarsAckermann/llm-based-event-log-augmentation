import pm4py

from metrics.data.edit_metrics.levenshtein_distance import LevenstheinSimilarityMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score, PrefixPrecision, PrefixRecall
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score, SuffixPrecision, SuffixRecall
from metrics.data.replay_metrics.partial_conformance import DfgDataMetric
from metrics.data.prefix_suffix_metrics.prefix_suffix_similarity import PrefixSuffixMetric
from metrics.data.trace_variant_metrics.trace_recall import TraceRecall
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.data.trace_variant_metrics.trace_variant_precision import TraceVariantPrecision
from metrics.data.trace_variant_metrics.trace_variant_recall import TraceVariantRecall


def calculate_f1_score(precision: float, recall: float) -> float:
    print(precision)
    print(recall)
    print("---")
    if precision == 0 and recall == 0:
        return 0.0
    else:
        return 2 * ((precision * recall) / (precision + recall))


metrics = [
    PrefixSuffixMetric(),
  #  LevenstheinSimilarityMetric(),
  #  DfgDataMetric(),
    TraceRecall()
]

full_event_log = pm4py.read_xes(r'D:\LLM_Experiments\f1Score14\full_event_log.xes')
scarce_event_log = pm4py.read_xes(r'D:\LLM_Experiments\f1Score14\scarce_event_log.xes')
augmented_event_log = pm4py.read_xes(
    r'D:\LLM_Experiments\f1Score14\2024-05-22_18-50-24_train_0.05_aug_1.5_refactored_5_runs\train_aug_15.xes')

total_results = {}
for metric in metrics:
    #print(f'{metric.get_name()}:')
    total_results[metric.get_name()] = metric.calculate(full_event_log=full_event_log,
                                                        scarce_event_log=scarce_event_log,
                                                        augmented_event_log=augmented_event_log)



#total_results['new_f1_score'] = {
#    'scarce': {
#        'f1_score_prefix': calculate_f1_score(
#            precision=total_results['PrefixSuffixMetric']['scarce']['prefix_accuracy'],
#            recall=total_results['TraceRecall']['scarce']['recall']),
#        'f1_score_suffix': calculate_f1_score(
#            precision=total_results['PrefixSuffixMetric']['scarce']['suffix_accuracy'],
#            recall=total_results['TraceRecall']['scarce']['recall'])
#    },
#    'augmented': {
#        'f1_score_prefix': calculate_f1_score(
#            precision=total_results['PrefixSuffixMetric']['augmented']['prefix_accuracy'],
#            recall=total_results['TraceRecall']['augmented']['recall']),
#        'f1_score_suffix': calculate_f1_score(
#            precision=total_results['PrefixSuffixMetric']['augmented']['suffix_accuracy'],
#            recall=total_results['TraceRecall']['augmented']['recall'])
#    }
#}

print("OLD")
for metric in total_results.keys():
    print(metric)
    print(total_results[metric])

print("NEW")
new_metrics = [
    TraceVariantRecall(),
    TraceVariantPrecision(),
    TraceVariantF1Score(),
    PrefixRecall(),
    PrefixPrecision(),
    PrefixF1Score(),
    SuffixRecall(),
    SuffixPrecision(),
    SuffixF1Score()
]

total_results = {}
for metric in new_metrics:
    #print(f'{metric.get_name()}:')
    total_results[metric.get_name()] = metric.calculate(full_event_log=full_event_log,
                                                        event_log=augmented_event_log)
print("AUGMENTED")
for metric in total_results.keys():
    print(metric)
    print(total_results[metric])

total_results = {}
for metric in new_metrics:
    #print(f'{metric.get_name()}:')
    total_results[metric.get_name()] = metric.calculate(full_event_log=full_event_log,
                                                        event_log=scarce_event_log)
print("Scarce")
for metric in total_results.keys():
    print(metric)
    print(total_results[metric])

