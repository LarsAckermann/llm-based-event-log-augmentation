import dataclasses
from enum import Enum


@dataclasses.dataclass
class TaskInitAndRefreshPrompt:
    task_prompt: str
    refresh_prompt: str




class ProvideInputPrompts(Enum):
    START_LOADING_EVENT_LOG = 'Now start loading the event log iteratively:'
    CONTINUE_LOADING_EVENT_LOG = 'Continue loading:'
    DONE_LOADING_EVENT_LOG = '[DONE ALREADY]'
