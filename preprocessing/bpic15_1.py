import pandas as pd
import pm4py

pd.set_option('display.max_columns', None)


def check_conformance(event_log_df: pd.DataFrame):
    mapping = {concept_name: [] for concept_name in event_log_df['concept:name'].unique()}
    for _, row in event_log_df.iterrows():
        concept_attribute = row['concept:name']
        en_activity_name = row['activityNameEN']

        if en_activity_name not in mapping[concept_attribute]:
            mapping[concept_attribute].append(en_activity_name)

    for key in mapping.keys():
        if len(mapping[key]) > 1:
            print(f'{key}: {mapping[key]}')


def overwrite_concept_name_attribute(event_log_df: pd.DataFrame):
    event_log_modified_df = event_log_df.copy()
    event_log_modified_df['indicators'] = event_log_modified_df['concept:name']
    event_log_modified_df['concept:name'] = event_log_modified_df['activityNameEN']

    return event_log_modified_df


bpic15_df = pm4py.read_xes(r'D:\Workspace\llm-based-event-log-augmentation\data\BPIC15_1.xes')

modified_df = overwrite_concept_name_attribute(bpic15_df)

pm4py.write_xes(modified_df, r'D:\Workspace\llm-based-event-log-augmentation\data\BPIC15_1_modified.xes')

print(len(bpic15_df['concept:name'].unique()))
print(len(modified_df['concept:name'].unique()))

