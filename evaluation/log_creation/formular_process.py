from pm4py.objects.log.obj import EventLog
import datetime
import random
import pm4py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils import event_log_utils

DURATIONS = {
    'Select form': (5, 120),
    'Download form': (2, 20),
    'Search for information': (360, 560),
    'Check information for completeness': (240, 1800),
    'Enter master data in form': (120, 560),
    'Enter measures in the form': (560, 1800),
    'Check completed form (optional)': (300,600),
    'Print form': (20,60),
    'Send form analog': (180,520),
    'Send form digitally': (10,60)
}

COLORS = {
    'Select form': '#FF5733',  # Leuchtendes Rot
    'Download form': '#33FF57',  # Leuchtendes Grün
    'Search for information': '#3357FF',  # Leuchtendes Blau
    'Check information for completeness': '#FF33FF',  # Magenta
    'Enter master data in form': '#FFFF33',  # Gelb
    'Enter measures in the form': '#33FFFF',  # Cyan
    'Check completed form (optional)': '#FF9933',  # Orange
    'Print form': '#9933FF',  # Violett
    'Send form analog': '#33FF99',  # Mintgrün
    'Send form digitally': '#FF3399'   # Rosa
}


DURATIONS_DE = {
    'Formular auswählen': (5, 120),
    'Formular downloaden': (2, 20),
    'Informationen suchen': (360, 560),
    'Informationen auf Vollständigkeit prüfen': (240, 1800),
    'Stammdaten in Formular eintragen': (120, 560),
    'Maßnahmen im Formular eintragen': (560, 1800),
    'Ausgefülltes Formular kontrollieren (optional)': (300,600),
    'Formular ausdrucken': (20,60),
    'Formular analog versenden': (180,520),
    'Formular digital versenden': (10,60)
}

COLORS_DE = {
    'Formular auswählen': '#FF5733',  # Leuchtendes Rot
    'Formular downloaden': '#33FF57',  # Leuchtendes Grün
    'Informationen suchen': '#3357FF',  # Leuchtendes Blau
    'Informationen auf Vollständigkeit prüfen': '#FF33FF',  # Magenta
    'Stammdaten in Formular eintragen': '#FFFF33',  # Gelb
    'Maßnahmen im Formular eintragen': '#33FFFF',  # Cyan
    'Ausgefülltes Formular kontrollieren (optional)': '#FF9933',  # Orange
    'Formular ausdrucken': '#9933FF',  # Violett
    'Formular analog versenden': '#33FF99',  # Mintgrün
    'Formular digital versenden': '#FF3399'   # Rosa
}


def random_iso_timestamp(start_date: str, end_date: str) -> datetime:
    """
    Generates a random ISO timestamp between start_date and end_date.

    Parameters:
    - start_date (str): The start date in 'YYYY-MM-DD' format.
    - end_date (str): The end date in 'YYYY-MM-DD' format.

    Returns:
    - str: A random ISO timestamp in 'YYYY-MM-DDTHH:MM:SS' format between the start and end dates.
    """
    start = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.datetime.strptime(end_date, "%Y-%m-%d")

    # Swap dates if start_date is after end_date
    if start > end:
        start, end = end, start

    # Generate a random timestamp between start and end
    random_timestamp = random.randint(int(start.timestamp()), int(end.timestamp()))
    random_date = datetime.datetime.fromtimestamp(random_timestamp)

    # Convert to ISO format
    return random_date


def create_timestamp(event_log: EventLog, start_date: str, end_date: str) -> EventLog:
    modified_log = event_log.__deepcopy__()

    for trace in modified_log:
        timestamp = random_iso_timestamp(start_date, end_date)
        for i in range(0, len(trace)):
            trace[i].__setitem__('time:timestamp', timestamp)
            if trace[i]['concept:name'] == 'Search for information' and (trace[i+2]['concept:name'] == 'Search for information' or trace[i+3]['concept:name'] == 'Search for information'):
                duration = 3600
            else:
                min_duration, max_duration = DURATIONS[trace[i]['concept:name']]
                duration = random.randint(min_duration, max_duration)
            timestamp = timestamp + datetime.timedelta(seconds=duration)

    return modified_log


def assign_unique_case_ids(event_log: EventLog, prefix: str) -> EventLog:
    modified_log = event_log.__deepcopy__()
    for i, trace in enumerate(modified_log):
        trace.attributes['concept:name'] = f'{prefix}_{i}'

    return modified_log


def process_log(event_log: EventLog, start_date: str, end_date: str, prefix: str) -> EventLog:
    event_log_processed = create_timestamp(event_log, start_date, end_date)
    event_log_processed = assign_unique_case_ids(event_log_processed, prefix)

    return event_log_processed


def generate_synthetic_log(scarce_event_log: EventLog, long_time_event_log: EventLog) -> pd.DataFrame:
    start_date = "2023-01-01"
    end_date = "2023-05-30"
    record_end_date = "2024-03-31"

    processed_scarce_event_log = process_log(scarce_event_log, start_date, end_date, 'scarce')
    processed_long_time_event_log = process_log(long_time_event_log, end_date, record_end_date, 'long')

    return pd.concat([pm4py.convert_to_dataframe(processed_scarce_event_log),
                      pm4py.convert_to_dataframe(processed_long_time_event_log)])


scarce_log = pm4py.read_xes(r'D:\synthetic_samples\scarcity.xes', return_legacy_log_object=True)
long_time_log = pm4py.read_xes(r'D:\synthetic_samples\long_term.xes', return_legacy_log_object=True)

synthetic_log = generate_synthetic_log(scarce_log, long_time_log)

print(f"Anzahl total: {len(synthetic_log)}")
print(f"Anzahl varianten scarce: {len(event_log_utils.get_variants(pm4py.convert_to_dataframe(scarce_log)))}")
for bla in event_log_utils.get_variants(pm4py.convert_to_dataframe(scarce_log)):
    print(bla)
    print("\n")
print("----")
print(f"Anzahl varianten long: {len(event_log_utils.get_variants(pm4py.convert_to_dataframe(long_time_log)))}")
print(f"Anzahl varianten complete: {len(event_log_utils.get_variants(synthetic_log))}")



pm4py.write_xes(synthetic_log, r'D:\synthetic_samples\form_process.xes')



"""
def visualize(event_log: EventLog):
    timestamp_list = []
    activities = []

    for trace in event_log:
        t = []
        a = []
        for event in trace:
            t.append((event['time:timestamp']))
            a.append((event['concept:name']))
        timestamp_list.append(t)
        activities.append(a)

    print(timestamp_list)
    print(activities)

    durations = []
    for trace in timestamp_list:
        trace_durations = []
        for i in range(0, len(trace) - 1):
            duration = (trace[i + 1] - trace[i]).total_seconds()
            trace_durations.append(duration)
        durations.append(trace_durations)

    df = pd.DataFrame(durations)
    sns.set_theme()
    ax = df.plot(kind='barh', stacked=True)
    plt.xlabel('Total duration')
    plt.ylabel('Trace')

    plt.title('Distances between events')


    # Über die Events
    for j, container in enumerate(ax.containers):
        # i is trace
        counter = 0
        for i, child in enumerate(container.get_children()):
            activity = None
            try:
                activity = activities[i][j]
            except IndexError:
                pass
            print(f'Trace {i} Event {j} is {activity}')
            if activity is not None:
                child.set_facecolor(COLORS[activity])

    ax.get_legend().remove()
    plt.show()
    """
