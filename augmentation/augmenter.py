import abc
import dataclasses
import typing

import pandas as pd

from augmentation.model import llm_input_output
from pipelines.augmentation.step import BasePipelineStep

from langchain import memory as lc_memory
from langchain import prompts as lc_prompts
from langchain.prompts import chat as lc_chat

from langchain.chat_models import base, ChatOpenAI
from langchain import output_parsers as lc_output_parsers
from model.llm_input_output import EventLogOutputSchema, TaskDescription
from utils import event_log_utils
from augmentation.utils import conversion


class Augmentation(abc.ABC):
    def __init__(self, activities: typing.List[str], resources: typing.List[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, model_name: str):
        self._model = ChatOpenAI(model_name=model_name)
        self._activities = activities
        self._resources = resources
        self._event_log = event_log
        self._output_parser = lc_output_parsers.PydanticOutputParser(pydantic_object=EventLogOutputSchema)
        self._history = lc_memory.ChatMessageHistory()
        self._history.add_message(self._compose_system_message(task_description))

    def _compose_system_message(self, task_description: TaskDescription):
        system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate(template=task_description.system_prompt,
                                                                                input_variables=['event_log',
                                                                                                 'activities',
                                                                                                 'resources'
                                                                                                 ])
        system_prompt = system_message_prompt_template.format(
            event_log=event_log_utils.format_event_log(self._event_log),
            activities=self._activities,
            resources=self._resources)
        return lc_chat.SystemMessage(template=system_prompt)

    def get_input_message(self, input_trace: pd.DataFrame) -> base.BaseMessage:
        input_trace_as_string = event_log_utils.format_trace(input_trace, 0.0)
        return llm_input_output.input_prompt_template(input_trace_as_string, self._output_parser)

    def augment(self, trace_to_augment: pd.DataFrame) -> pd.DataFrame:
        prompt = self.get_input_message(trace_to_augment)

        print('~~~~~~~~~~~~~~~~~~~')
        print(f'System: {self._history.messages[0]}')

        for message in self._history.messages[1:]:
            print('~~~~~~~~~~~~~~~~~~~~')
            print(f'{message.type}: {message}')

        self._history.add_message(prompt)
        augmented_log = self._model(self._history.messages).content
        return conversion.log_to_dataframe(self._output_parser.parse(augmented_log))


@dataclasses.dataclass
class AugmentationConfig:
    augmentation: typing.Type[Augmentation]
    task_description: TaskDescription
    model_name: str


class Augmenter(BasePipelineStep):

    def __init__(self, augmentations: typing.List[AugmentationConfig]) -> None:
        super().__init__()
        self._augmentations = augmentations

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        activities = []
        resources = []
        event_log = pd.DataFrame()

        all_augmentations = []
        for aug in self._augmentations:
            augmenter = aug.augmentation(activities=activities, resources=resources, event_log=event_log,
                                         task_description=aug.task_description, model_name=aug.model_name)
            all_augmentations.append(augmenter.augment(event_data))
        return all_augmentations


class DummyAugmentation(Augmentation):

    def augment(self, trace_to_augment: pd.DataFrame, example_traces: typing.List[pd.DataFrame] = None) -> pd.DataFrame:
        return trace_to_augment


class ZeroShotLLMAugmentation(Augmentation):
    pass


class OneShotLLMAugmentation(Augmentation):
    def __init__(self, activities: typing.List[str], resources: typing.List[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, model_name: str):
        super().__init__(activities=activities, resources=resources, event_log=event_log,
                         task_description=task_description, model_name=model_name)

        # TODO: Add examples by extending init step! See RecurrentTraceGenerator for an example!
