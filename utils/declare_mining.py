import typing

import pandas as pd
import pm4py


def mine_declare_constraints(event_log: pd.DataFrame):
    constraints = pm4py.discovery.discover_declare(log=event_log, min_support_ratio=0.1, min_confidence_ratio=0.1)

    n_traces = event_log['case:concept:name'].nunique()

    for constraint in constraints.keys():
        print(f'{constraint}:')
        for rule in constraints[constraint].keys():
            print(
                f'\tRule: {rule} | [supp: {constraints[constraint][rule]["support"] / n_traces}, '
                f'conf: {constraints[constraint][rule]["confidence"] / n_traces}]')

    return constraints


def get_constraint_types(full_log_constraints, scarce_log_constraints) -> typing.Set[str]:
    full_log_templates = set(full_log_constraints.keys())
    scarce_log_templates = set(scarce_log_constraints.keys())

    return full_log_templates.union(scarce_log_templates)


def compare_unary_constraint(full_log_constraints, scarce_log_constraints, constraint: str):
    activities_full = set(full_log_constraints[constraint].keys())
    activities_scarce = set(scarce_log_constraints[constraint].keys())

    all_activities = activities_full.union(activities_scarce)
    both = activities_full.intersection(activities_scarce)
    full_only = all_activities.difference(activities_scarce)
    scarce_only = all_activities.difference(full_only)

    return both, full_only, scarce_only


def compare_binary_constraint(full_log_constraints, scarce_log_constraints, constraint: str):
    activities_full = set(full_log_constraints[constraint].keys())
    activities_scarce = set(scarce_log_constraints[constraint].keys())

    all_activities = activities_full.union(activities_scarce)
    both = activities_full.intersection(activities_scarce)
    full_only = all_activities.difference(activities_scarce)
    scarce_only = all_activities.difference(full_only)

    return both, full_only, scarce_only



def compare_for_constraint(full_log_constraints, scarce_log_constraints, constraint: str):

    return []

def get_differences(full_log_constraints, scarce_log_constraints):
    pass


full_event_log_path = r'D:\Data\Real_Life_Event_Logs\Sepsis.xes'
#scarce_event_log_path = r'D:\Shallow_Test\decl\train_scarce.xes'


full_event_log = pm4py.read_xes(full_event_log_path)
#scarce_event_log = pm4py.read_xes(scarce_event_log_path)

print('FULL EVENT LOG:')
full_constraints = mine_declare_constraints(full_event_log)
exit(-1)
print('SCARCE EVENT LOG:')
#scarce_constraints = mine_declare_constraints(scarce_event_log)


UNARY = ['existence', 'exactly_one', 'init', 'absence']
BINARY = ['coexistence', 'chainsuccession', 'altsuccession', 'succession', 'chainprecedence', 'altprecedence', 'chainresponse', 'altresponse', 'precedence', 'response', 'responded_existence']

print("############ ANALSYE")
#for b in BINARY:
#    both, full_only, scarce_only = compare_binary_constraint(full_constraints, scarce_constraints, b)
    #print('BOTH')
    #print(both)
    #print('FULL')
#    print(b)
#    print(full_only)
    #print('SCARCE')
    #print(scarce_only)

#for u in UNARY:
#    both, full_only, scarce_only = compare_unary_constraint(full_constraints, scarce_constraints, u)
    #print('BOTH')
    #print(both)
    #print('FULL')
#    print(u)
#    print(full_only)
    #print('SCARCE')
    #print(scarce_only)




#print(get_constraint_types(full_constraints, scarce_constraints))
