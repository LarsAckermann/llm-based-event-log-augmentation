from executor.job_executor import JobExecutor

from itertools import permutations
import pandas as pd
import pm4py


# create 10 example, where the second activity is different
def sequenz_event_log():
    activities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K']
    resource = ['res_1', 'res_2', 'res_3', 'res_4', 'res_5', 'res_6', 'res_7', 'res_8', 'res_9', 'res_10']

    for i in range(10):
        event_log = generate_sequenz(activities, resource)
        resource.pop(-1)
        filename = r'D:\example_sequenz' + str(
            i + 1) + '.xes'
        get_xes_format(event_log, filename)


def generate_sequenz(activities: list[str], resourcen: list[str]) -> pd.DataFrame:
    timestamp = '2010-12-30T11:02:00.000+01:00'

    while len(resourcen) < len(activities) - 1:
        resourcen = resourcen + resourcen

    event_log = []
    for i in range(len(activities) - 1):
        first_event = [i, timestamp, activities[0], resourcen[i]]
        event_log.append(first_event)
        second_event = [i, timestamp, activities[i + 1], resourcen[i]]
        event_log.append(second_event)

    return pd.DataFrame(event_log, columns=['case:concept:name', 'time:timestamp', 'concept:name', 'org:resource'])


# create 8 activities, where the sequenz has different combinations after the first activities
def endcombination_event_log():
    activities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']
    resource = ['res_1', 'res_2', 'res_3', 'res_4', 'res_5', 'res_6', 'res_7', 'res_8']

    for i in range(8):
        event_log = different_combinations(activities, resource)
        resource.pop(-1)
        filename = '/Users/lisamueller/Desktop/EventLogs-Testen/EventLogs_Endcombinations/example_sequenz' + str(
            i + 1) + '.xes'
        get_xes_format(event_log, filename)


def different_combinations(activities: list[str], resource: list[str]) -> pd.DataFrame:
    activities_combination = activities.copy()
    activities_combination.pop(0)
    # print(activities_combination)

    p = list(permutations(activities_combination))
    # p = list(permutations(activities_combination, len(activities_combination) - 1))
    # print(p)

    event_log = []
    for i in range(len(p)):
        first_event = [i, activities[0]]
        event_log.append(first_event)
        index = 0
        for j in p[i]:
            next_event = [i, j]
            event_log.append(next_event)
            index = index + 1
    # print(event_log)

    # get_ressourcen(activities, resource, activities_combination, event_log)
    event_log = get_different_endcombinations(activities, resource, event_log)
    return pd.DataFrame(event_log, columns=['case:concept:name', 'time:timestamp', 'concept:name', 'org:resource'])


# the ressoures and the timestamp are added here
def get_different_endcombinations(activities: list[str], resource: list[str], event_log: list[list[str]]) -> \
        list[list[str]]:
    # print(activities)
    # print(resource)

    while len(resource) < len(activities) - 1:
        resource = resource + resource

    activities_combination = activities.copy()
    activities_combination.pop(0)

    p1 = list(permutations(activities_combination))
    # activities_combination = activities.copy()
    for k in range(len(activities) - 1):
        # print(k)
        numb = len(activities_combination)
        # print(numb)

        index = 0
        for i in range(len(p1)):
            # print(event_log[k + i * len(activities)])
            # if i == 0:
            event_log[k + i * len(activities)].append(resource[index])
            # print(event_log[k + i * len(activities)])

            if i < len(p1) - 1 and len(activities_combination) > 1:
                # print(event_log[k + 1 + i * len(activities)][1])
                # print(event_log[k + 1 + (i + 1) * len(activities)][1])
                if event_log[k + 1 + i * len(activities)][1] != event_log[k + 1 + (i + 1) * len(activities)][1]:
                    index = index + 1
            if index == numb:
                index = 0

        activities_combination.pop(0)

    timestamp = '2010-12-30T11:02:00.000+01:00'
    for i in event_log:
        if len(i) < 3:
            i.append(resource[0])
        i.insert(1, timestamp)

    # print(event_log)

    return event_log


# create 10 example, with different length of the loop consists of B and C
def loop_event_log():
    activities = ['A', 'B', 'C']
    resource = ['res_1', 'res_2', 'res_3', 'res_4', 'res_5', 'res_6', 'res_7', 'res_8', 'res_9', 'res_10']
    number_loops = 10

    for i in range(10):
        event_log = generate_loop(activities, resource, number_loops)
        resource.pop(-1)
        filename = '/Users/lisamueller/Desktop/EventLogs-Testen/EventLogs_Loops/example_loop' + str(i + 1) + '.xes'
        get_xes_format(event_log, filename)


def generate_loop(activities: list[str], resource: list[str], number_loops: int) -> pd.DataFrame:
    timestamp = '2010-12-30T11:02:00.000+01:00'
    activities_in_loop = activities.copy()
    activities_in_loop.pop(0)

    while len(resource) < number_loops:
        resource = resource + resource

    event_log = []
    number = 1
    for i in range(number_loops):
        first_event = [i, timestamp, activities[0], resource[number - 1]]
        event_log.append(first_event)
        for k in range(number):
            for j in range(len(activities_in_loop)):
                next_event = [i, timestamp, activities_in_loop[j], resource[number - 1]]
                event_log.append(next_event)
        number = number + 1

    return pd.DataFrame(event_log, columns=['case:concept:name', 'time:timestamp', 'concept:name', 'org:resource'])


# transform the pd.Dataframe into xes format
def get_xes_format(event_log: pd.DataFrame, filename: str):
    event_log = pm4py.format_dataframe(event_log, case_id='case:concept:name', activity_key='concept:name',
                                       timestamp_key='time:timestamp')
    pm4py.write_xes(event_log, filename)


if __name__ == "__main__":
    sequenz_event_log()
   # loop_event_log()
   # endcombination_event_log()


#if __name__ == '__main__':
#    JOB_DIR = r'D:\LLM_Experiments\helpdesk\output\Helpdesk\.jobs'

#    executor = JobExecutor(JOB_DIR)
#    print(executor._jobs_done)
#    print(executor._jobs_failed)
#    print(executor._jobs_waiting)

#    executor.retry_failed_executions()