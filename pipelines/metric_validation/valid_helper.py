# This script prunes an augmented file and keeps only valid process executions (only for validation issues, do not use productive)
import os

import pandas as pd
import pm4py


def clean_event_log(augmented_log: pd.DataFrame, full_event_log: pd.DataFrame) -> pd.DataFrame:
    all_valid_variants = []
    for case_id, trace in full_event_log.groupby('case:concept:name'):
        variant = ' '.join([event['concept:name'] + "|" for _, event in trace.iterrows()])
        all_valid_variants.append(variant)

    all_valid_variants = set(all_valid_variants)

    valid_cases = []
    for case_id, trace in augmented_log.groupby('case:concept:name'):
        variant = ' '.join([event['concept:name'] + "|" for _, event in trace.iterrows()])
        if variant in all_valid_variants:
            valid_cases.append(case_id)

    # Filter event log by case id
    df_filtered = augmented_log.loc[(augmented_log['case:concept:name'].isin(valid_cases))]
    return df_filtered


def clean_directory(full_event_log_df: pd.DataFrame, prompt_directory: str):
    runs = os.listdir(prompt_directory)

    for run in runs:
        aug_log_path = os.path.join(prompt_directory, run, 'train_aug_15.xes')
        augmented_event_log_df = pm4py.read_xes(aug_log_path)
        cleaned_log_df = clean_event_log(augmented_event_log_df, full_event_log_df)
        pm4py.write_xes(cleaned_log_df, aug_log_path)
        print(f'{len(cleaned_log_df["case:concept:name"].unique())} / {len(augmented_event_log_df["case:concept:name"].unique())}')




#augmented_event_log_df = pm4py.read_xes(r'D:\LLM_Experiments\validation\input\Form_Process\lars\2024-05-08_16-15-42_train_0.05_aug_1.5\train_aug_15.xes')

#cleaned_log_df = clean_event_log(augmented_event_log_df, full_event_log_df)

#print(len(augmented_event_log_df['case:concept:name'].unique()))
#print(len(cleaned_log_df['case:concept:name'].unique()))

log_df = pm4py.read_xes(r'D:\LLM_Experiments\only_valid_check\input\Form_Process\full_event_log.xes')

prompts = ['lars', 'meta', 'sven']
for prompt in prompts:
    clean_directory(log_df, os.path.join(r'D:\LLM_Experiments\only_valid_check\input\Form_Process', prompt))
