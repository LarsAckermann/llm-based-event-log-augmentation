from enum import Enum


class TaskPrompts(Enum):
    PREFIX_DETAILED_MULTI_TRACE = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Generate a specified number of traces so that they are similar to those in the current event log, but at the same time unique. 
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.
    Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when making your decisions.
    For creating events you have to use only valid activities and valid resources. 
    Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace lengths.
    Do never exceed the specified number of traces to be generated!
    The list of valid activities is:
    {activities}
    The current event log we want to augment is:"""

    PREFIX_DETAILED_MULTI_TRACE_CONCRETE = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Generate a specified number of traces so that they are similar to those in the current event log, but at the same time unique.
    Überlege dir für diesen Prozess nun verschiedene sinnvolle Ausführungsvarianten. Achte hierbei insbesondere auf 
    Aktivitäten deren Ausführungsreihenfolge vertauscht werden kann oder Aktivitäten die übersprungen werden können. 
    Wichtig ist, dass diese Ausführungsvarianten auch in der Praxis sinnvoll sind. Beachte, dass nicht jede Vertauschung 
    der Ausführungsreihenfolge sinnvoll ist. Es würde beispielsweise keinen Sinn machen eine Aktivität A, welche 
    Resultate einer anderen Aktivität B benötigt, vor B auszuführen.   
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.
    Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when making your decisions.
    For creating events you have to use only valid activities and valid resources. 
    Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace lengths.
    Do never exceed the specified number of traces to be generated!
    The list of valid activities is:
    {activities}
    Es geht um einen Prozess wo ein Formular entworfen wird und anschließend bearbeitet wird. Beispielhafte Abläufe sind
    gegeben, stellen jedoch nur mögliche Abläufe dar. Darüber hinaus sind zahlreiche weitere Abläufe denkbar. Die gegebenen 
    Traces aus einem Ereignisprotokoll sind:"""

    PREFIX_DETAILED_MULTI_TRACE_CONCRETE2 = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Generate a specified number of traces, where at least a certain portion should be unique.
    Now think about different meaningful execution variants for this process. Pay particular attention to activities whose execution sequence can be reversed or activities that can be skipped. It is important that these execution variants also make sense in practice. Note that not every swapping of the of the execution sequence makes sense. For example, it would not make sense to execute activity A, which results of another activity B to be executed before B. Furthermore, only skip activities if you are sure they are neglectable!
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.
    Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when making your decisions.
    For creating events you have to use only valid activities and valid resources. 
    Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace lengths.
    Do never exceed the specified number of traces to be generated!
    The list of valid activities is:
    {activities}
    It is a process where a form is designed and then processed in paper form. Exemplary processes are are given, but are only possible processes. Numerous other processes are also conceivable. The given traces from an event log are:
    """

    PREFIX_DETAILED_MULTI_TRACE_W_RESOURCES = """You are a process mining expert, tasked with completing event log traces.\n
    Task: Generate a specified number of traces so that they are similar to those in the current event log, but at the same time unique. 
    Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
    only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet seen in the given event log.
    Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when making your decisions.
    For creating events you have to use only valid activities and valid resources. Set milliseconds for timestamps always to zero!
    Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace lengths.
    The list of valid activities is:
    {activities}
    The list of valid resources is:
    {resources}
    The current event log we want to augment is:"""


class ProvideInputPrompts(Enum):
    START_LOADING_EVENT_LOG = 'Now start loading the event log iteratively:'
    CONTINUE_LOADING_EVENT_LOG = 'Continue loading:'
    DONE_LOADING_EVENT_LOG = '[DONE ALREADY]'
