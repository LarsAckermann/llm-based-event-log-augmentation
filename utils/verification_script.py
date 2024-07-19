import typing

import pandas as pd
import pm4py


def correct_activity_names(to_correct: pd.DataFrame, activity_mapping: typing.Dict[str, str]) -> pd.DataFrame:
    corrected_df = to_correct.__deepcopy__()
    corrected_df['concept:name'] = corrected_df['concept:name'].replace(activity_mapping)
    print(corrected_df)
    return corrected_df




def verify(full_event_log: pd.DataFrame, augmented_event_log: pd.DataFrame):
    valid_activities = set([activity for activity in full_event_log['concept:name'].unique()])
    print(valid_activities)
    augmented_activities = set([activity for activity in augmented_event_log['concept:name'].unique()])

    invalid_activities = augmented_activities.difference(valid_activities)
    print(invalid_activities)


mapping = {'Schedule interventio': 'Schedule intervention',
           'Invalid': 'INVALID',
           'Verified': 'VERIFIED',
           'Verify': 'VERIFIED',
           'Duplicate': 'DUPLICATE'}

corr = correct_activity_names(to_correct=pm4py.read_xes(r'D:\LLM_Experiments\helpdesk\output\Helpdesk\declare_prompt\2024-05-24_23-45-08_train_0.05_aug_1.5\train_aug_gpt_1.5.xes'),
                       activity_mapping=mapping)
verify(full_event_log=pm4py.read_xes(r'D:\LLM_Experiments\helpdesk\output\Helpdesk\full_event_log.xes'),
       augmented_event_log=corr)

pm4py.write_xes(corr, r'D:\LLM_Experiments\helpdesk\output\Helpdesk\declare_prompt\2024-05-24_23-45-08_train_0.05_aug_1.5\train_aug_gpt_1.5.xes')

exit(-1)

verify(full_event_log=pm4py.read_xes(r'D:\LLM_Experiments\helpdesk\output\Helpdesk\full_event_log.xes'),
       augmented_event_log=pm4py.read_xes(r'D:\LLM_Experiments\helpdesk\output\Helpdesk\declare_prompt\2024-05-24_23-45-08_train_0.05_aug_1.5\train_aug_gpt_1.5.xes'))


