# Keep this import to set API keys
import pandas as pd
import pm4py
from langchain import globals as lc_globals
from langchain.schema import Generation

import openapi_key
# from augmentation import generators
#import openapi_key
import utils.event_log_utils as log_utils
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import output_parser
from experiment.prompts import TaskPrompts
# from utils import toy_examples, event_log_utils
from approaches.approach import Approach
from augmentation.augmenter import Augmenter, ZeroShotLLMAugmentation, AugmentationConfig
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


# from evaluation.data_quality import conformance, directly_follow_graphs


# def run_toy_example():
#     complete_log = pm4py.read_xes("data/preprocessed.xes")
#     train_log = pm4py.read_xes("data/train.xes")
#     aug_log = pm4py.read_xes("data/train_aug.xes")
#
#     # directly_follow_graphs.DirectlyFollowGraphsEvaluator.apply(complete_log, train_log, aug_log)
#
#     # log = pm4py.read_xes("./data/test_log.xes", return_legacy_log_object=True)
#     # model = pm4py.read_bpmn('./data/diagram_1.bpmn')
#     # conformance.ConformanceEvaluator.check_conformance_of_log(model, log)
#
#     # Some setup stuff (API key, pandas configuration)
#     # openapi_key.set_open_api_key()
#     pd.set_option('display.max_columns', None)
#     pd.set_option('display.max_rows', None)
#
#     # ABSTRACT TOY EXAMPLE
#     toy_example_abstract_ab_and_c_xor_d = toy_examples.toy_example_abstract_ab_and_c_xor_d()
#     from_prefix_generator = generators.PrefixCompletionTraceGenerator(
#         activities=log_utils.get_activities(toy_example_abstract_ab_and_c_xor_d),
#         resources=log_utils.get_resources(toy_example_abstract_ab_and_c_xor_d),
#     )
#     toy_example_abstract_ab_and_c_xor_d_augmented = from_prefix_generator.generate_trace([
#         toy_examples.example_trace()
#     ], pd.DataFrame.from_dict(
#         data={'row1': ['4', 'A', '2023-11-10 10:44', 'Max']},
#         orient='index',
#         columns=['case:concept:name',
#                  'concept:name',
#                  'time:timestamp',
#                  'org:resource']
#     ))
#     print(toy_example_abstract_ab_and_c_xor_d_augmented)
#
#     toy_example_abstract_ab_and_c_xor_d.to_csv('./data/toy_example_abstract_ab_and_c_xor_d.csv')
#
#     # REALISTIC TOY EXAMPLE
#     toy_example_realistic_ab_and_c_xor_d = toy_examples.toy_example_realistic_ab_and_c_xor_d()
#     from_prefix_generator2 = generators.PrefixCompletionTraceGenerator(
#         activities=log_utils.get_unique_activities(toy_example_realistic_ab_and_c_xor_d),
#         resources=log_utils.get_unique_resources(toy_example_realistic_ab_and_c_xor_d),
#     )
#     toy_example_realistic_ab_and_c_xor_d_augmented = from_prefix_generator2.generate_trace([
#         toy_examples.example_trace()
#     ], pd.DataFrame.from_dict(
#         data={'row1': ['4', 'Print form', '2023-11-10 10:44', 'Max']},
#         orient='index',
#         columns=['case:concept:name',
#                  'concept:name',
#                  'time:timestamp',
#                  'org:resource']
#     ))
#     print(toy_example_realistic_ab_and_c_xor_d_augmented)
#
#     toy_example_realistic_ab_and_c_xor_d.to_csv('./data/toy_example_realistic_ab_and_c_xor_d.csv')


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


def run_augmentation_pipeline():
    lc_globals.set_debug(True)
    lc_globals.set_verbose(True)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    augmentation_pipeline = AugmentationPipeline(
        [
            Loader(file_path='./data/Helpdesk.xes'),
            Splitter(
                splitter_config=SplitterConfiguration(
                    name='time',
                    training_size=0.8,
                    by=TimeSortingOption.FIRST,
                    repetitions=1,
                    seeds=[42],
                    folds=1
                ),
                target_dir='./data/test'
            ),
            Augmenter(augmentations=[
                AugmentationConfig(
                    augmentation=ZeroShotLLMAugmentation,
                    task_description=TaskDescription(system_prompt=TaskPrompts.prefix_simple_multi_trace.value),
                    model_name='gpt-3.5-turbo'
                )
            ]),
            XesWriter(target_dir='./data/train', file_name='train_aug.xes')
        ]
    )
    augmentation_pipeline.run()


if __name__ == '__main__':
    # run_ppm_pipeline()
    openapi_key.set_open_api_key()
    run_augmentation_pipeline()

    # result_text = f'register request|2010-12-30 10:02:00+00:00 > examine thoroughly|2010-12-31 09:06:00+00:00 > check ticket|2011-01-05 14:12:00+00:00 > decide|2011-01-06 10:18:00+00:00 > reject request|2011-01-07 13:24:00+00:00 > reinitiate request|2011-01-07 14:30:00+00:00 > examine casually|2011-01-07 15:36:00+00:00 > check ticket|2011-01-10 10:42:00+00:00 > decide|2011-01-11 10:48:00+00:00 > pay compensation|2011-01-15 15:24:00+00:00\\nregister request|2010-12-30 10:32:00+00:00 > check ticket|2010-12-30 11:12:00+00:00 > examine casually|2010-12-30 13:16:00+00:00 > decide|2011-01-05 10:22:00+00:00 > pay compensation|2011-01-08 11:05:00+00:00 > reinitiate request|2011-01-08 12:11:00+00:00 > examine thoroughly|2011-01-08 13:17:00+00:00 > check ticket|2011-01-10 08:23:00+00:00 > decide|2011-01-12 08:29:00+00:00 > pay compensation|2011-01-16 13:05:00+00:00\\nregister request|2010-12-30 13:32:00+00:00 > examine casually|2010-12-30 14:06:00+00:00 > check ticket|2010-12-30 15:34:00+00:00 > decide|2011-01-06 08:18:00+00:00 > reinitiate request|2011-01-06 11:18:00+00:00 > examine thoroughly|2011-01-06 12:06:00+00:00 > check ticket|2011-01-08 10:43:00+00:00 > decide|2011-01-09 08:55:00+00:00 > pay compensation|2011-01-15 09:45:00+00:00 > reinitiate request|2011-01-15 10:51:00+00:00 > examine casually|2011-01-15 11:57:00+00:00 > check ticket|2011-01-18 07:03:00+00:00 > decide|2011-01-20 07:09:00+00:00 > reject request|2011-01-21 10:15:00+00:00\\nregister request|2011-01-06 08:02:00+00:00 > examine casually|2011-01-07 09:16:00+00:00 > check ticket|2011-01-08 10:22:00+00:00 > decide|2011-01-10 12:28:00+00:00 > reinitiate request|2011-01-11 15:18:00+00:00 > check ticket|2011-01-14 13:33:00+00:00 > examine casually|2011-01-16 14:50:00+00:00 > decide|2011-01-19 10:18:00+00:00 > reinitiate request|2011-01-20 11:48:00+00:00 > examine casually|2011-01-21 08:06:00+00:00 > check ticket|2011-01-21 10:34:00+00:00 > decide|2011-01-23 12:12:00+00:00 > reject request|2011-01-24 13:56:00+00:00 > reinitiate request|2011-01-24 15:02:00+00:00 > examine thoroughly|2011-01-24 16:08:00+00:00 > check ticket|2011-01-27 11:14:00+00:00 > decide|2011-01-29 11:20:00+00:00 > pay compensation|2011-02-03 15:56:00+00:00'
    # result = Generation(text=result_text)
    # parser = output_parser.CompactEventChainOutputParser()
    # parsing_result = parser.parse(result_text)
    # print(parsing_result)


    # run_toy_example()
