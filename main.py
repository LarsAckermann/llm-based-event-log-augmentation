# Keep this import to set API keys
import os.path
import typing

import pandas as pd
import generators
# import openapi_key
import toy_examples
import traces
import argparse

from approaches.approach import Approach
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import DummySplitter
from augmentation.augmenter import DummyAugmentation, Augmenter
from persistence.xes_writer import XesWriter


def run_toy_example():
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


def run_ppm_pipeline(approaches: typing.List[Approach], data_dir: str, result_dir: str, min_pref_length: int = 2):
    assert os.path.exists(data_dir), f'The given directory {data_dir} does not exist'

    os.makedirs(result_dir, exist_ok=True)

    ppm_pipeline = PpmPipeline(
        data_dir=data_dir,
        min_pref_length=min_pref_length,
        approaches=approaches,
        prediction_tasks=[PredictionTask.NEXT_ACTIVITY_PREDICTION, PredictionTask.NEXT_TIMESTAMP_PREDICTION],
        time_unit=TimeUnit.DAYS,
        job_directory=result_dir
    )

    ppm_pipeline.run()


parser = argparse.ArgumentParser(description='LLM Based Event Log Augmentation')
parser.add_argument('--local', action=argparse.BooleanOptionalAction)

args = parser.parse_args()

if __name__ == '__main__':
    if args.local:
        profile = LocalProfile()
    else:
        profile = ServerProfile()

    approaches = [
        Approach(
            name='Buksh',
            env_name='process-transformer',
            dir=profile.get_approach_dir('Buksh'),
            hyperparameter={
                'seed': 123,
                'mode': 'CPU',
                'task': 'next_activity',
                'epochs': 10,
                'batch_size': 12,
                'learning_rate': 0.001,
                'gpu': 0,
            }),
        Approach(
            name='Pasquadibisceglie',
            env_name='pasquadibisceglie',
            dir=profile.get_approach_dir('Pasquadibisceglie'),
            hyperparameter={
                'seed': 123,
                'mode': 'CPU',
                'batch_size': 128,
                'epochs': 500,
                'n_layers': 2,
                'reg': 0.0001,
                'validation_split': 0.2,
                'patience': 6
            }),
        Approach(name='Theis',
                 env_name='theis-pydream',
                 dir=profile.get_approach_dir('Theis'),
                 hyperparameter={
                     'seed': 123,
                     'mode': 'CPU',
                     'epochs': 100,
                     'batch_size': 64,
                     'dropout_rate': 0.2,
                     'eval_size': 0.1,
                     'activation_function': 'relu'
                 }),
        Approach(name='Tax',
                 env_name='tax',
                 dir=profile.get_approach_dir('Tax'),
                 hyperparameter={
                     'seed': 123,
                     'mode': 'CPU',
                     'prediction_task': 'ACT_TIME',
                     'epochs': 500,
                     'validation_split': 0.2,
                     'learning_rate': 0.002,
                     'schedule_decay': 0.004,
                     'clipvalue': 3,
                     'patience': 10,
                     'prediction_size': 3
        }),
        Approach(name='Camargo',
                 env_name='camargo',
                 dir=profile.get_approach_dir('Camargo'),
                 hyperparameter={
                     'seed': 123,
                     'mode': 'CPU',
                     'n_gram_size': 5,
                     'model_type': 'shared_categorical',
                     'l_size': 100,
                     'imp': 2,
                     'lstm_act': 'tanh',
                     'optim': 'Nadam',
                     'epochs': 200,
                     'emb_epochs': 100,
                     'batch_size': 32,
                     'dense_act': None,
                     'rp_sim': 0.85
        }),
        Approach(name='Mauro',
                 env_name='mauro',
                 dir=profile.get_approach_dir('Mauro'),
                 hyperparameter={
                     'seed': 123,
                     'mode': "CPU",
                     'iterations': 20,
                     'model_type': 'ACT',
                     'epochs': 200,
                     'validation_split': 0.2,
                     'patience': 20
        }),
        Approach(name='Khan',
                 env_name='khan',
                 dir=profile.get_approach_dir('Khan'),
                 hyperparameter={
                     'seed': 123,
                     'mode': "CPU",
                     'iterations': 1000,  # 20000,
                     'hidden_controller_dim': 100,
                     'use_emb': False,
                     'use_mem': True,
                     'decoder_mode': True,
                     'dual_controller': True,
                     'write_protect': True,
                     'attend_dim': 0,
                     'batch_size': 1,
                     'sequence_max_length': 100,
                     'words_count': 5,
                     'word_size': 20,
                     'read_heads': 1
        }),
    ]

    run_ppm_pipeline(approaches=approaches,
                     data_dir=r'D:\Workspace\llm-based-event-log-augmentation\data\small_log',
                     result_dir=r'D:\Workspace\llm-based-event-log-augmentation\data\runs',
                     min_pref_length=2)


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
