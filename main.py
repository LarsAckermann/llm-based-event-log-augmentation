# Keep this import to set API keys

import pandas as pd
from langchain import globals as lc_globals

import openapi_key
# from utils import toy_examples, event_log_utils
from approaches.approach import Approach
from augmentation.augmenter import Augmenter, ZeroShotLLMAugmentation, AugmentationConfig
from augmentation.experiment.ll_models import Models
from augmentation.experiment.prompts import TaskPrompts
# from augmentation import generators
# import openapi_key
from augmentation.model.llm_input_output import TaskDescription
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from preprocessing.preprocessor import Preprocessor
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption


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
    lc_globals.set_verbose(False)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    augmentation_pipeline = AugmentationPipeline(
        [
            Loader(file_path='./data/toyexample_formulare/toy_example_formulare.xes'),
            Preprocessor(),
            Splitter(
                splitter_config=SplitterConfiguration(
                    name='time',
                    training_size=0.9,
                    by=TimeSortingOption.FIRST,
                    repetitions=1,
                    seeds=[42],
                    folds=1
                ),
                target_dir='./data/toyexample_formulare/test'
            ),
            Augmenter(augmentations=[
                AugmentationConfig(
                    augmentation=ZeroShotLLMAugmentation,
                    task_description=TaskDescription(system_prompt=TaskPrompts.PREFIX_DETAILED_MULTI_TRACE_CONCRETE.value),
                    model_information=Models.GPT_3_5_updated.value,
                    augmentation_factor=2.0
                )
            ]),
            XesWriter(target_dir='./data/toyexample_formulare/train', file_name='train_aug')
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
