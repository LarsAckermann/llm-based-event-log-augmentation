import pm4py
import pandas as pd
import random
import datetime as dt
from datetime import datetime
from pm4py.objects.log.obj import EventLog

from evaluation.log_creation import ProcessInformation
from evaluation.log_creation.plg import PlgProcessor
from utils import event_log_utils
from utils.event_log_utils import get_variants

def transform_iso_timestamp(iso_timestamp):
    # Parse the ISO timestamp into a datetime object
    dt_object = datetime.fromisoformat(iso_timestamp)

    # Format the datetime object without timezone and milliseconds
    concise_format = dt_object.strftime('%Y-%m-%d %H:%M:%S')

    return concise_format

def transform_datetime(dt_object):
    # Format the datetime object without timezone and milliseconds
    concise_format = dt_object.strftime('%Y-%m-%d %H:%M:%S')
    concise_dt_object = datetime.strptime(concise_format, '%Y-%m-%d %H:%M:%S')

    return concise_dt_object

def only_control_flow(trace) -> str:
    return ' '.join([event['concept:name'] + "|" for event in trace])


def correct_timestamps(event_log: EventLog, durations):
    processed_event_log = event_log.__deepcopy__()
    for trace in processed_event_log:
        for i in range(0, len(trace) - 1):
            deviation = random.uniform(0.8, 1.2)
            trace[i + 1]['time:timestamp'] = trace[i]['time:timestamp'] + dt.timedelta(
                minutes=durations[trace[i]['concept:name']] * 60 * deviation)


    return processed_event_log

pv_2 = ProcessInformation(
                               role_mapping={},
                               activity_role_mapping={},
                               activity_durations={
                                   'Formular entwerfen': 2,
                                   'Formular ausdrucken': 1,
                                   'Stammdaten eintragen': 3,
                                   'Maßnahmen ausfüllen': 0.5,
                                   'Formular kontrollieren (optional)': 0.5,
                                   'Formular versenden': 1
                               },
                               timestamp_correction=correct_timestamps,
                                target_size=1000)

#test_df = pm4py.read_xes(r'D:/Workspace/llm-based-event-log-augmentation/data/synthetic/train_aug.xes')
#get_variants(test_df)

model = pm4py.read_bpmn(r'D:/Workspace/llm-based-event-log-augmentation/data/synthetic/process_model_real.bpmn')
print(model.get_nodes())
model.get_flows()
for node in model.get_nodes():
    print(node.id)


#self.__name = name
#            self.__in_arcs = list() if in_arcs is None else in_arcs
#            self.__out_arcs = list() if out_arcs is None else out_arcs
#            self.__process = DEFAULT_PROCESS if process == None else process
#            self.__layout = BPMNLayout()

print(model)

exit(-1)
def correctSubtitleEncoding(filename, newFilename, encoding_from, encoding_to='UTF-8'):
    with open(filename, 'r', encoding=encoding_from) as fr:
        with open(newFilename, 'w', encoding=encoding_to) as fw:
            for line in fr:
                fw.write(line[:-1]+'\r\n')




# Example usage
#iso_timestamp = '2010-12-30T14:32:00.000+01:00'
#result = transform_iso_timestamp(iso_timestamp)
#print(result)



#exit(-1)

#log = pm4py.read_xes(r'D:\Data\Real_Life_Event_Logs\converted.xes')

#pm4py.write_xes(log, r'D:\Data\Real_Life_Event_Logs\BPI_Challenge_2018.xes', encoding='utf8')


event_log_df = pm4py.read_xes(r'D:/Workspace/llm-based-event-log-augmentation/data/synthetic/plg_scarcity.xes')
event_log = pm4py.convert_to_event_log(event_log_df)

processor = PlgProcessor(event_log, pv_2)
processed_log = processor.run()

pm4py.write_xes(processed_log, r'D:/Workspace/llm-based-event-log-augmentation/data/synthetic/plg_scarcity_processed.xes', encoding='utf-8')




#model = pm4py.read_bpmn(r'D:/Workspace/llm-based-event-log-augmentation/data/synthetic/process_model.bpmn')