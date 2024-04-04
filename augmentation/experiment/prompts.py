import dataclasses
from enum import Enum


@dataclasses.dataclass
class TaskInitAndRefreshPrompt:
    task_prompt: str
    refresh_prompt: str


class TaskPrompts(Enum):
    PREFIX_DETAILED_MULTI_TRACE_HELPDESK = TaskInitAndRefreshPrompt(
        task_prompt="""You are a process mining expert, tasked with completing event log traces.\n
        Task: Generate a specified number of traces, where at least a certain portion should be unique.
        Now think about different meaningful execution variants for this process. Variants can be created by modifying 
        existing tracks. Possible modifications are in particular: Inserting, swapping and deleting activities as well 
        as changing the time intervals between activities. However, these modifications must not be arbitrary, but must 
        be based on patterns that you can recognize in the traces of the given event log. It is important that these 
        execution variants also make sense in practice. Note that, for instance, not every swapping of the of the 
        execution sequence makes sense. For example, it would not make sense to execute activity A, which results of 
        another activity B to be executed before B. Furthermore, only skip activities if you are sure they are 
        neglectable! Pay particular attention to connections between the time information about an activity and the type 
        and sequence of subsequent activities. For example, let's assume three activities: A, B and C. A is always 
        followed by B, unless the duration of A exceeds a certain threshold, in which case C must be carried out instead
        of B. When generating the traces, use such patterns, if available. 
        
        Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
        only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet 
        seen in the given event log.
        Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when 
        making your decisions.
        For creating events you have to use only valid activities and valid resources. 
        Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace 
        lengths.
        Do never exceed the specified number of traces to be generated!
        The list of valid activities is:
        {activities}
        It is a process where a form is designed and then processed in paper form. Exemplary processes are are given, 
        but are only possible processes. Numerous other processes are also conceivable. The given traces from an event 
        log are:
        """,

        refresh_prompt="""As a process mining expert, you have already generated event log traces in your answers. 
        Task: You should now continue this task and generate a specified number of traces, where at least a
        certain portion should be unique. Important: Take the previously generated traces as the given event log!
        Now think about different meaningful execution variants for this process. Variants can be created by modifying 
        existing tracks. Possible modifications are in particular: Inserting, swapping and deleting activities as well 
        as changing the time intervals between activities. However, these modifications must not be arbitrary, but must 
        be based on patterns that you can recognize in the traces of the given event log. It is important that these 
        execution variants also make sense in practice. Note that, for instance, not every swapping of the of the 
        execution sequence makes sense. For example, it would not make sense to execute activity A, which results of 
        another activity B to be executed before B. Furthermore, only skip activities if you are sure they are 
        neglectable! Pay particular attention to connections between the time information about an activity and the type 
        and sequence of subsequent activities. For example, let's assume three activities: A, B and C. A is always 
        followed by B, unless the duration of A exceeds a certain threshold, in which case C must be carried out instead
        of B. When generating the traces, use such patterns, if available. 
        
        Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
        only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet 
        seen in the given event log.
        Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when 
        making your decisions.
        For creating events you have to use only valid activities and valid resources. 
        Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace 
        lengths.
        Do never exceed the specified number of traces to be generated!
        The list of valid activities is:
        {activities}
        It is a process where a form is designed and then processed in paper form. Exemplary processes are are given by
        the traces you have already generated but are only possible processes. Numerous other processes are also 
        conceivable. 
        """
    )

    PREFIX_DETAILED_MULTI_TRACE_SEPSIS = TaskInitAndRefreshPrompt(
        task_prompt="""You are a process mining expert, tasked with completing event log traces.\n
            Task: Generate a specified number of traces, where at least a certain portion should be unique.
            Now think about different meaningful execution variants for this process. Variants can be created by modifying 
            existing tracks. Possible modifications are in particular: Inserting, swapping and deleting activities as well 
            as changing the time intervals between activities. However, these modifications must not be arbitrary, but must 
            be based on patterns that you can recognize in the traces of the given event log. It is important that these 
            execution variants also make sense in practice. Note that, for instance, not every swapping of the of the 
            execution sequence makes sense. For example, it would not make sense to execute activity A, which results of 
            another activity B to be executed before B. Furthermore, only skip activities if you are sure they are 
            neglectable! Pay particular attention to connections between the time information about an activity and the type 
            and sequence of subsequent activities. For example, let's assume three activities: A, B and C. A is always 
            followed by B, unless the duration of A exceeds a certain threshold, in which case C must be carried out instead
            of B. When generating the traces, use such patterns, if available. 

            Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
            only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet 
            seen in the given event log.
            Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when 
            making your decisions.
            For creating events you have to use only valid activities and valid resources. 
            Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace 
            lengths.
            Do never exceed the specified number of traces to be generated!
            The list of valid activities is:
            {activities}
            This event log contains anonymized records of the treatment of sepsis cases in a hospital. Exemplary processes are are given, 
            but are only possible processes. Numerous other processes are also conceivable. The given traces from an event 
            log are:
            """,

        refresh_prompt="""As a process mining expert, you have already generated event log traces in your answers. 
            Task: You should now continue this task and generate a specified number of traces, where at least a
            certain portion should be unique. Important: Take the previously generated traces as the given event log!
            Now think about different meaningful execution variants for this process. Variants can be created by modifying 
            existing tracks. Possible modifications are in particular: Inserting, swapping and deleting activities as well 
            as changing the time intervals between activities. However, these modifications must not be arbitrary, but must 
            be based on patterns that you can recognize in the traces of the given event log. It is important that these 
            execution variants also make sense in practice. Note that, for instance, not every swapping of the of the 
            execution sequence makes sense. For example, it would not make sense to execute activity A, which results of 
            another activity B to be executed before B. Furthermore, only skip activities if you are sure they are 
            neglectable! Pay particular attention to connections between the time information about an activity and the type 
            and sequence of subsequent activities. For example, let's assume three activities: A, B and C. A is always 
            followed by B, unless the duration of A exceeds a certain threshold, in which case C must be carried out instead
            of B. When generating the traces, use such patterns, if available. 

            Rigorously follow the output format instructions! You should not change the given trace prefix if one is given, 
            only add more events. Try to recognize patterns from the event data provided to generate valid traces not yet 
            seen in the given event log.
            Try to figure out unseen activity orderings that are likely to be valid, too. Consider activity names when 
            making your decisions.
            For creating events you have to use only valid activities and valid resources. 
            Fluctuations in the length of the traces are fine, but should lie within the scatter range of the given trace 
            lengths.
            Do never exceed the specified number of traces to be generated!
            The list of valid activities is:
            {activities}
             This event log contains anonymized records of the treatment of sepsis cases in a hospital. Exemplary processes are are given by
            the traces you have already generated but are only possible processes. Numerous other processes are also 
            conceivable. 
            """
    )

    PREFIX_DETAILED_MULTI_TRACE_W_RESOURCES = TaskInitAndRefreshPrompt(
        task_prompt="""You are a process mining expert, tasked with completing event log traces.\n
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
    The current event log we want to augment is:""",
        refresh_prompt="""TBD"""
    )


class ProvideInputPrompts(Enum):
    START_LOADING_EVENT_LOG = 'Now start loading the event log iteratively:'
    CONTINUE_LOADING_EVENT_LOG = 'Continue loading:'
    DONE_LOADING_EVENT_LOG = '[DONE ALREADY]'
