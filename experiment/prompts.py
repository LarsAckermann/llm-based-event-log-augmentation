from enum import Enum


class TaskPrompts(Enum):
    prefix_simple = """You are a business process management expert,
    tasked with completing event log traces.\n
    The following encoding description must be used.
    Each trace consists of events, separated by >>, 
    each event consists of attributes, 
    separated by | and enclosed in ".\n
    The first attribute is the Activity, 
    describing what was done in this event. 
    The second attribute is the Resource, 
    that triggered the event. 
    The third attribute is the Timestamp, 
    that describes when the event was triggered.\n
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log is:
    {event_log}
    Complete traces, so that they are similar to the ones 
    you created already.\n
    You should not change the initial trace prefix, 
    only add more events.\n"""

