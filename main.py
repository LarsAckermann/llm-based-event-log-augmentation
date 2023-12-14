# Keep this import to set API keys
import pandas as pd
import pm4py

import generators
# import openapi_key
import toy_examples
import traces
from approaches.approach import Approach
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from profile import AbstractProfile
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import DummySplitter
from augmentation.augmenter import DummyAugmentation, Augmenter
from persistence.xes_writer import XesWriter


# from evaluation.data_quality import conformance, directly_follow_graphs


def run_toy_example():
    complete_log = pm4py.read_xes("data/preprocessed.xes")
    train_log = pm4py.read_xes("data/train.xes")
    aug_log = pm4py.read_xes("data/train_aug.xes")

    # directly_follow_graphs.DirectlyFollowGraphsEvaluator.apply(complete_log, train_log, aug_log)

    # log = pm4py.read_xes("./data/test_log.xes", return_legacy_log_object=True)
    # model = pm4py.read_bpmn('./data/diagram_1.bpmn')
    # conformance.ConformanceEvaluator.check_conformance_of_log(model, log)

    exit(-1)
    # Some setup stuff (API key, pandas configuration)
    # openapi_key.set_open_api_key()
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


def run_ppm_pipeline(local: bool = True):
    if local:
        profile = LocalProfile()
    else:
        profile = ServerProfile()

    ppm_pipeline = PpmPipeline(
        data_dir='D:\Workspace\llm-based-event-log-augmentation\data\event_log_1',
        min_pref_length=2,

        approaches=[Approach(
            'Buksh',
            'process-transformer',
            profile.get_approach_dir('Buksh'),
            {
            'task': 'next_activity',
            'epochs': 10,
            'batch_size': 12,
            'learning_rate': 0.001,
            'gpu': 0,
            })],
        prediction_tasks=[PredictionTask.NEXT_ACTIVITY_PREDICTION, PredictionTask.NEXT_TIMESTAMP_PREDICTION],
        time_unit=TimeUnit.DAYS,
        job_directory=r'D:Workspace\llm-based-event-log-augmentation\data\runs'
    )

    ppm_pipeline.run()


if __name__ == '__main__':
    run_ppm_pipeline()

    exit(-1)
    augmentation_pipeline = AugmentationPipeline(
        [
            Loader(file_path='./data/running-example.xes'),
            # Splitter(
            #     splitter_config=SplitterConfiguration(
            #         name='time',
            #         training_size=0.8,
            #         by=TimeSortingOption.FIRST,
            #         repetitions=1,
            #         seeds=[42],
            #         folds=1
            #     ),
            #     target_dir='./data/test'
            # ),
            DummySplitter(),
            Augmenter(augmentations=[DummyAugmentation()]),
            XesWriter(target_dir='./data/train', file_name='train.xes')
        ]
    )
    augmentation_pipeline.run()
