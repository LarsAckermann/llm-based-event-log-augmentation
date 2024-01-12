from enum import Enum


class TaskPrompts(Enum):
    prefix_simple_single_trace = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Complete the given trace so that they are similar to those in the current event log, but at the same time unique. 
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.  
    For creating events you have to use only valid activities and valid resources.
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log we want to augment is:
    {event_log}"""

    prefix_simple_multi_trace = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Complete the given traces so that they are similar to those in the current event log, but at the same time unique. 
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.  
    For creating events you have to use only valid activities and valid resources.
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log we want to augment is:
    {event_log}"""

    prefix_oversimplified_multi_trace = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Generate {amount} traces so that they are similar to those in the current event log, but at the same time unique. 
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.
    Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when making your decisions.
    For creating events you have to use only valid activities and valid resources. Set milliseconds for timestamps always to zero!
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log we want to augment is:
    {event_log}"""
