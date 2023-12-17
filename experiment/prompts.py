from enum import Enum


class TaskPrompts(Enum):
    prefix_simple_single_trace = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Complete the given trace, so that it is similar to the ones from the current event log. 
    Rigorously follow the output format instructions generating your JSON output. You should not change the given trace prefix if one is given, 
    only add more events. For creating events you have to use only valid activities and valid resources.
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log we want to augment is:
    {event_log}"""

# The following encoding description must be used.
#     Each trace consists of events, separated by >>,
#     each event consists of attributes,
#     separated by | and enclosed in ".\n
#     The first attribute is the Activity,
#     describing what was done in this event.
#     The second attribute is the Resource,
#     that triggered the event.
#     The third attribute is the Timestamp,
#     that describes when the event was triggered.\n
