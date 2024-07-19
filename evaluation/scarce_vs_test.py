import pandas as pd
import pm4py
import os
from utils import event_log_utils


def analyze_trace_variants(full_event_log: pd.DataFrame, scarce_event_log: pd.DataFrame, train_base_event_log: pd.DataFrame,
                           test_event_log: pd.DataFrame, output_file: str):
    variants_full_event_log = event_log_utils.get_variants(full_event_log)
    variants_scarce_event_log = event_log_utils.get_variants(scarce_event_log)

    variants_train_event_log = event_log_utils.get_variants(train_base_event_log)
    variants_test_event_log = event_log_utils.get_variants(test_event_log)

    future_variants = variants_full_event_log.difference(variants_scarce_event_log)
    train_only_variants = future_variants.difference(variants_test_event_log)

    test_only_variants = variants_full_event_log.difference(variants_train_event_log)

    scarce_and_test = variants_scarce_event_log.intersection(variants_test_event_log)

    only_scarce = variants_scarce_event_log.difference(variants_test_event_log)

    with open(output_file, 'w') as file:
        file.write('VARIANTS THAT OCCUR ONLY IN TEST DATA\n')
        for i, v in enumerate(test_only_variants):
            file.write(f'{i}: {v}\n')

        file.write('\n' + '-' * 40 + '\n\n')

        file.write('VARIANTS THAT OCCUR ONLY IN TRAIN (NEITHER IN TEST NOR IN SCARCE)\n')
        for i, v in enumerate(train_only_variants):
            file.write(f'{i}: {v}\n')

        file.write('\n' + '-' * 40 + '\n\n')

        file.write('VARIANTS THAT OCCUR ONLY IN SCARCE NOT IN TEST\n')
        for i, v in enumerate(only_scarce):
            file.write(f'{i}: {v}\n')

        file.write('\n' + '-' * 40 + '\n\n')

        file.write('VARIANTS THAT OCCUR IN SCARCE AND TEST\n')
        for i, v in enumerate(scarce_and_test):
            file.write(f'{i}: {v}\n')


INPUT_DIR = r'D:\Workspace\llm-based-event-log-augmentation\data\logs\reallife\2024-05-27_13-52-44_train_0.05_aug_1.5'
analyze_trace_variants(full_event_log=pm4py.read_xes(os.path.join(INPUT_DIR, 'full_event_log.xes')),
                       scarce_event_log=pm4py.read_xes(os.path.join(INPUT_DIR, 'train_scarce.xes')),
                       train_base_event_log=pm4py.read_xes(os.path.join(INPUT_DIR, 'train_base.xes')),
                       test_event_log=pm4py.read_xes(os.path.join(INPUT_DIR, 'test.xes')),
                       output_file=os.path.join(INPUT_DIR, 'sepsis_variants_analysis.txt'))
