import argparse
import datetime
import logging
import os
import pandas as pd
import typing
from langchain import globals as lc_globals
from pythonjsonlogger import jsonlogger

import openapi_key
from approaches.approach import Approach
from augmentation.augmenter import Augmenter, ZeroShotLLMAugmentation, AugmentationConfig
from augmentation.experiment.ll_models import Models
from augmentation.experiment.prompts import TaskPrompts
from augmentation.model.llm_input_output import TaskDescription
from creator.groundtruth_creator import PredictionTask, TimeUnit
from persistence.loader import Loader
from persistence.xes_writer import XesWriter
from pipelines.augmentation.evaluation_step import Evaluation
from pipelines.augmentation.pipeline import AugmentationPipeline
from pipelines.ppm.pipeline import PpmPipeline
from preprocessing.preprocessor import Preprocessor
from profile.local import LocalProfile
from profile.server import ServerProfile
from splitting.split import Splitter
from splitting.splitter.configuration import SplitterConfiguration
from splitting.splitter.time_splitter import TimeSortingOption

parser = argparse.ArgumentParser(description='LLM Based Event Log Augmentation - PBPM Evaluation')
parser.add_argument('--local', action=argparse.BooleanOptionalAction)

args = parser.parse_args()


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


def run_evaluation_pipeline(given_profile: any):
    approaches = [
        Approach(
            name='Buksh',
            env_name='process-transformer',
            dir=given_profile.get_approach_dir('Buksh'),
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
            dir=given_profile.get_approach_dir('Pasquadibisceglie'),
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
                 dir=given_profile.get_approach_dir('Theis'),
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
                 dir=given_profile.get_approach_dir('Tax'),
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
        # Approach(name='Camargo',
        #         env_name='camargo',
        #         dir=given_profile.get_approach_dir('Camargo'),
        #         hyperparameter={
        #             'seed': 123,
        #             'mode': 'CPU',
        #             'n_gram_size': 5,
        #             'model_type': 'shared_categorical',
        #             'l_size': 100,
        #             'imp': 2,
        #             'lstm_act': 'tanh',
        #             'optim': 'Nadam',
        #             'epochs': 200,
        #             'emb_epochs': 100,
        #             'batch_size': 32,
        #             'dense_act': None,
        #             'rp_sim': 0.85
        #         }),
        # Approach(name='Mauro',
        #         env_name='mauro',
        #         dir=given_profile.get_approach_dir('Mauro'),
        #         hyperparameter={
        #             'seed': 123,
        #             'mode': "CPU",
        #             'iterations': 20,
        #             'model_type': 'ACT',
        #             'epochs': 200,
        #             'validation_split': 0.2,
        #             'patience': 20
        #         }),
        # Approach(name='Khan',
        #         env_name='khan',
        #         dir=given_profile.get_approach_dir('Khan'),
        #         hyperparameter={
        #             'seed': 123,
        #             'mode': "CPU",
        #             'iterations': 1000,  # 20000,
        #             'hidden_controller_dim': 100,
        #             'use_emb': False,
        #             'use_mem': True,
        #             'decoder_mode': True,
        #             'dual_controller': True,
        #             'write_protect': True,
        #             'attend_dim': 0,
        #             'batch_size': 1,
        #             'sequence_max_length': 100,
        #             'words_count': 5,
        #             'word_size': 20,
        #             'read_heads': 1
        #         }),
    ]

    run_ppm_pipeline(approaches=approaches,
                     data_dir=r'./data/Helpdesk/001',
                     result_dir=r'D:\Workspace\llm-based-event-log-augmentation\data\runs',
                     min_pref_length=2)


def format_train_file_name(file_basename: str, aug_factor: float):
    aug_factor_part = '{:.1f}'.format(aug_factor).replace('.', '')
    return f'{file_basename}_{aug_factor_part}'


if __name__ == '__main__':
    if args.local:
        profile = LocalProfile()
    else:
        profile = ServerProfile()

    # evaluation
    if args.local:
        profile = LocalProfile()
    else:
        profile = ServerProfile()
    run_evaluation_pipeline(given_profile=profile)

    augmented_xes = pm4py.read_xes('./data/toyexample_formulare/train/train_aug.xes')
    vars1 = utils.event_log_utils.get_variants(augmented_xes)

    augmented_xes2 = pm4py.read_xes(
        r'E:\nextcloudNeu\AI4-Cloud\Publications\NewPublications\2023-DSS-Task-Agnostic-Event-Log-Augmentation\results\toyexample_formulare_first_trial_gpt_4\train\train_aug.xes')
    vars2 = utils.event_log_utils.get_variants(augmented_xes2)

    diff = vars1.symmetric_difference(vars2)
    if len(diff) > 0:
        for trace in diff:
            print(trace)
    else:
        print(f'Sets are equal!')
