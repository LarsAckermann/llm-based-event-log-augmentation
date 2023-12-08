# Keep this import to set API keys
import pandas as pd

import generators
#import openapi_key
import toy_examples
import traces
import pm4py
from evaluation.data_quality import conformance, directly_follow_graphs
from pm4py.objects.log.importer.xes import importer

def create_sorted_event_log(event_log_df: pd.DataFrame, by: str) -> pd.DataFrame:
    event_log = pm4py.convert_to_event_log(event_log_df)

    data = []
    for trace in event_log:
        if len(trace) > 0:
            time = trace[0]['time:timestamp'] if by == 'first' else trace[-1]['time:timestamp']
            data.append([trace.attributes['concept:name'], time])

    df = pd.DataFrame(data, columns=['case_id', 'time'])
    df = df.sort_values(by=['time']).reset_index(drop=True)
    print(df)
    return df


if __name__ == '__main__':
    complete_log = pm4py.read_xes("./data/preprocessed.xes")

    create_sorted_event_log(complete_log, 'first')



    exit(-1)
    train_log = pm4py.read_xes("./data/train.xes")
    aug_log = pm4py.read_xes("./data/train_aug.xes")

    directly_follow_graphs.DirectlyFollowGraphsEvaluator.apply(complete_log, train_log, aug_log)


    #log = pm4py.read_xes("./data/test_log.xes", return_legacy_log_object=True)
    #model = pm4py.read_bpmn('./data/diagram_1.bpmn')
    #conformance.ConformanceEvaluator.check_conformance_of_log(model, log)

    exit(-1)
    # Some setup stuff (API key, pandas configuration)
    #openapi_key.set_open_api_key()
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    # ABSTRACT TOY EXAMPLE
    toy_example_abstract_ab_and_c_xor_d = toy_examples.toy_example_abstract_ab_and_c_xor_d()
    from_prefix_generator = generators.PrefixCompletionTraceGenerator(
        activities=traces.get_unique_activities(toy_example_abstract_ab_and_c_xor_d),
        resources=traces.get_unique_resources(toy_example_abstract_ab_and_c_xor_d),
    )
    toy_example_abstract_ab_and_c_xor_d_augmented = from_prefix_generator.generate_trace([
        toy_examples.example_trace()
    ], pd.DataFrame.from_dict(
        data={'row1': ['4', 'A', '2023-11-10 10:44', 'Max']},
        orient='index',
        columns=['case:concept:name',
                 'concept:name',
                 'time:timestamp',
                 'org:resource']
    ))
    print(toy_example_abstract_ab_and_c_xor_d_augmented)

    toy_example_abstract_ab_and_c_xor_d.to_csv('./data/toy_example_abstract_ab_and_c_xor_d.csv')

    # REALISTIC TOY EXAMPLE
    toy_example_realistic_ab_and_c_xor_d = toy_examples.toy_example_realistic_ab_and_c_xor_d()
    from_prefix_generator2 = generators.PrefixCompletionTraceGenerator(
        activities=traces.get_unique_activities(toy_example_realistic_ab_and_c_xor_d),
        resources=traces.get_unique_resources(toy_example_realistic_ab_and_c_xor_d),
    )
    toy_example_realistic_ab_and_c_xor_d_augmented = from_prefix_generator2.generate_trace([
        toy_examples.example_trace()
    ], pd.DataFrame.from_dict(
        data={'row1': ['4', 'Print form', '2023-11-10 10:44', 'Max']},
        orient='index',
        columns=['case:concept:name',
                 'concept:name',
                 'time:timestamp',
                 'org:resource']
    ))
    print(toy_example_realistic_ab_and_c_xor_d_augmented)

    toy_example_realistic_ab_and_c_xor_d.to_csv('./data/toy_example_realistic_ab_and_c_xor_d.csv')
