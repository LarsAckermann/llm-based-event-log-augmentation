import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

timestamp_lists = [
    ["2023-01-01T00:00:00", "2023-01-01T01:00:00", "2023-01-01T03:00:00", "2023-01-01T04:00:00", "2023-01-01T05:00:00"],
    ["2023-01-02T01:00:00", "2023-01-02T02:00:00", "2023-01-02T05:00:00", "2023-01-02T08:00:00"],
    ["2023-01-03T02:00:00", "2023-01-03T05:00:00"]
]

activities = [
    ['A', 'B', 'A', 'B', 'C'], # trace 0
    ['A', 'D', 'C', 'E'], # trace 1
    ['A', 'B'] # trace 2
]

durations = []
for trace in timestamp_lists:
    trace_durations = []
    for i in range(0, len(trace)-1):
        duration = (datetime.fromisoformat(trace[i+1]) - datetime.fromisoformat(trace[i])).total_seconds()
        trace_durations.append(duration)
    durations.append(trace_durations)

print(durations)

print(zip(durations, activities))
for d, a in zip(durations, activities):
    print(d, a)

df = pd.DataFrame(durations)
ax = df.plot(kind='barh', stacked=True)
plt.xlabel('Total duration')
plt.ylabel('Trace')

# title of plot
plt.title('Distances between events')


activity_colors = {'A': '#A71930', 'B': '#DF4601', 'C': '#a1c472', 'D': '#003278', 'E': '#BA0021'}


colors = ['#A71930', '#DF4601', '#AB0003', '#003278']
#for patch, color in zip(ax.patches, colors):
#    print(patch)
#    patch.set_facecolor(color)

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
            child.set_facecolor(activity_colors[activity])


plt.show()

print(df)
exit(-1)

# Farbkarte für Aktivitäten

# Umwandeln der Zeitstempel in Dauern und Zuordnen zu Aktivitäten
data = []
for row_index, (timestamps, acts) in enumerate(zip(timestamp_lists, activities)):
    start_time = None
    for ts, act in zip(timestamps, acts):
        if ts == 0 or act == '':
            continue
        end_time = datetime.fromisoformat(ts) if ts != 0 else None
        if start_time is not None and end_time is not None:
            duration = (end_time - start_time).total_seconds() / 3600  # Dauer in Stunden
            data.append({'Activity': act, 'Duration': duration, 'Start': start_time, 'Row': row_index})
        start_time = end_time

# Erstellen des DataFrame
df = pd.DataFrame(data)
df.plot(kind='bar', stacked=True, color=['red', 'skyblue', 'green'])
plt.xlabel('Months')
plt.ylabel('Temp ranges in Degree Celsius')

# title of plot
plt.title('Monthly Temperatures in a year')

plt.show()
plt.show()
print(df)

exit(-1)





# create DataFrame
df = pd.DataFrame({'High Temp': [28, 30, 34, 38, 45, 42,
                                 38, 35, 32, 28, 25, 21],
                   'Low Temp': [22, 26, 30, 32, 41, 38,
                                32, 31, 28, 22, 15, 15],
                   'Avg Temp': [25, 28, 32, 35, 43, 40,
                                35, 33, 30, 25, 20, 18]},
                  index=['Jan', 'Feb', 'Mar', 'Apr', 'May',
                         'Jun', 'Jul', 'Aug', 'Sep', 'Oct',
                         'Nov', 'Dec'])

print(df)
# create stacked bar chart for monthly temperatures
df.plot(kind='bar', stacked=True, color=['red', 'skyblue', 'green'])

# labels for x & y axis
plt.xlabel('Months')
plt.ylabel('Temp ranges in Degree Celsius')

# title of plot
plt.title('Monthly Temperatures in a year')

plt.show()

exit(-1)
# Angenommene Zeitstempel-Daten (als Beispiel)
timestamp_lists = [
    ["2023-01-01T00:00:00", "2023-01-01T01:00:00", "2023-01-01T03:00:00"],
    ["2023-01-02T01:00:00", "2023-01-02T02:00:00", "2023-01-02T05:00:00", "2023-01-02T08:00:00"],
    ["2023-01-03T02:00:00", "2023-01-03T05:00:00"]
]

# Konvertiere die Zeitstempel in Dauern und erstelle ein DataFrame
durations = []
for list_index, timestamps in enumerate(timestamp_lists):
    timestamps = pd.to_datetime(timestamps)
    differences = timestamps.to_series().diff().dt.total_seconds() / 3600  # Differenz in Stunden
    for difference in differences[1:]:  # Ignoriere den ersten NaN-Wert
        durations.append({'Liste': list_index, 'Dauer': difference})

df = pd.DataFrame(durations)
print(df)

# Visualisierung mit Seaborn
sns.barplot(x="Dauer", y="Liste", data=df, orient="h", dodge=False)
plt.xlabel("Dauer (Stunden)")
plt.ylabel("Liste")
plt.title("Zeitdauer zwischen Zeitstempeln in verschiedenen Listen")
plt.show()