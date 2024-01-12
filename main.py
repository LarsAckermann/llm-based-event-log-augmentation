# Keep this import to set API keys
from enum import Enum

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
from utils import event_log_utils


# from evaluation.data_quality import conformance, directly_follow_graphs

class GPT_MODELS(Enum):
    GPT_3_5 = 'gpt-3.5-turbo'
    GPT_4 = 'gpt-4-1106-preview'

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
            Loader(file_path='./data/plg_scarcity_processed (1).xes'),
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
                    task_description=TaskDescription(system_prompt=TaskPrompts.prefix_oversimplified_multi_trace.value),
                    model_name=GPT_MODELS.GPT_3_5.value,
                    augmentation_factor=1.2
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
    # result_text = f'Formular entwerfen|1970-01-01 00:00:00+00:00 > Formular ausdrucken|1970-01-01 02:18:25.374941+00:00 > Stammdaten eintragen|1970-01-01 03:18:17.994291+00:00 > Maßnahmen ausfüllen|1970-01-01 06:42:28.124650+00:00 > Formular kontrollieren (optional)|1970-01-01 07:16:02.035459+00:00 > Formular versenden|1970-01-01 07:50:11.392652+00:00 > Formular kontrollieren (optional)|1970-01-01 08:20:11.392652+00:00 > Formular versenden|1970-01-01 08:50:11.392652+00:00\nFormular entwerfen|1970-01-01 00:00:00+00:00 > Formular ausdrucken|1970-01-01 02:18:25.374941+00:00 > Stammdaten eintragen|1970-01-01 03:18:17.994291+00:00 > Maßnahmen ausfüllen|1970-01-01 06:42:28.124650+00:00 > Formular kontrollieren (optional)|1970-01-01 07:16:02.035459+00:00 > Formular versenden|1970-01-01 07:50:11.392652+00:00 > Formular versenden|1970-01-01 08:20:11.392652+00:00 > Formular versenden|1970-01-01 08:50:11.392652+00:00\nFormular entwerfen|1970-01-01 00:00:00+00:00 > Formular ausdrucken|1970-01-01 02:18:25.374941+00:00 > Stammdaten eintragen|1970-01-01 03:18:17.994291+00:00 > Maßnahmen ausfüllen|1970-01-01 06:42:28.124650+00:00 > Formular kontrollieren (optional)|1970-01-01 07:16:02.035459+00:00 > Formular kontrollieren (optional)|1970-01-01 07:46:02.035459+00:00 > Formular kontrollieren (optional)|1970-01-01 08:16:02.035459+00:00 > Formular versenden|1970-01-01 08:46:02.035459+00:00\nFormular entwerfen|1970-01-01 00:00:00+00:00 > Formular ausdrucken|1970-01-01 02:18:25.374941+00:00 > Stammdaten eintragen|1970-01-01 03:18:17.994291+00:00 > Maßnahmen ausfüllen|1970-01-01 06:42:28.124650+00:00 > Formular kontrollieren (optional)|1970-01-01 07:16:02.035459+00:00 > Formular kontrollieren (optional)|1970-01-01 07:46:02.035459+00:00 > Formular versenden|1970-01-01 08:16:02.035459+00:00 > Formular versenden|1970-01-01 08:46:02.035459+00:00 > Formular versenden|1970-01-01 09:16:02.035459+00:00\nFormular entwerfen|1970-01-01 00:00:00+00:00 > Formular ausdrucken|1970-01-01 02:18:25.374941+00:00 > Stammdaten eintragen|1970-01-01 03:18:17.994291+00:00 > Maßnahmen ausfüllen|1970-01-01 06:42:28.124650+00:00 > Formular kontrollieren (optional)|1970-01-01 07:16:02.035459+00:00 > Formular kontrollieren (optional)|1970-01-01 07:46:02.035459+00:00 > Formular versenden|1970-01-01 08:16:02.035459+00:00 > Formular versenden|1970-01-01 08:46:02.035459+00:00 > Formular versenden|1970-01-01 09:16:02.035459+00:00 > Formular versenden|1970-01-01 09:46:02.035459+00:00'
    # result = Generation(text=result_text)
    # parser = output_parser.CompactEventChainOutputParser()
    # parsing_result = parser.parse(result_text)
    # print(parsing_result)


    # run_toy_example()
