import abc
import dataclasses
import math
import typing
from operator import itemgetter
from typing import Any

import pandas as pd
import tiktoken
from langchain import memory as lc_memory
from langchain import prompts as lc_prompts
from langchain.callbacks import get_openai_callback
from langchain.chat_models import ChatOpenAI
from langchain.schema import runnable as lc_runnable, BaseMessage
from pydantic.v1 import BaseModel

from augmentation.model import llm_input_output
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import input_formatter
from augmentation.utils.output_parser import CompactEventChainOutputParser
from pipelines.augmentation.step import BasePipelineStep
from utils import event_log_utils


class Augmentation(abc.ABC):
    def __init__(self, activities: typing.Set[str], resources: typing.List[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, model_name: str, number_of_output_traces: int):
        self._model = ChatOpenAI(model_name=model_name)
        self._activities = activities
        self._resources = resources
        self._event_log = event_log
        self._output_parser = CompactEventChainOutputParser()
        self._memory = lc_memory.ConversationBufferMemory(return_messages=True)
        self._chat = self.compose_chat(task_description)
        self._number_of_output_traces = number_of_output_traces

    def compose_chat(self, task_description: TaskDescription) -> lc_runnable.RunnableSerializable[
        dict, BaseModel | BaseModel | Any]:
        context_message = llm_input_output.create_system_message(task_description=task_description,
                                                                 activities=self._activities,
                                                                 resources=self._resources, event_log=self._event_log,
                                                                 number_of_output_traces=self._number_of_output_traces)
        print(
            f'System message\'s number of tokens: {tiktoken.encoding_for_model(self._model.model_name).encode(context_message.content).__len__()}')
        conversation_prompt = lc_prompts.ChatPromptTemplate.from_messages(
            [
                context_message,
                lc_prompts.MessagesPlaceholder(variable_name="history"),
            ]
        )
        print(f'Format instructions: {self._output_parser.get_format_instructions()}')
        return (
                lc_runnable.RunnablePassthrough.assign(
                    history=lc_runnable.RunnableLambda(self._memory.load_memory_variables) | itemgetter("history")
                )
                | conversation_prompt
                | self._model
                | self._output_parser
        )

    def get_input_message(self, input_trace: pd.DataFrame) -> BaseMessage:
        input_trace_for_llm = input_formatter.format_trace(input_trace, 0.0)
        return llm_input_output.create_input_message_prompt_template(parser=self._output_parser,
                                                                     input_trace=input_trace_for_llm)

    def augment(self, trace_to_augment: pd.DataFrame) -> pd.DataFrame:
        prompt = self.get_input_message(trace_to_augment)

        # print('~~~~~~~~~~~~~~~~~~~')
        # print(f'System: {self._memory.messages[0]}')
        #
        # for message in self._memory.messages[1:]:
        #     print('~~~~~~~~~~~~~~~~~~~~')
        #     print(f'{message.type}: {message}')

        # self._history.add_message(prompt)
        with get_openai_callback() as cb:
            augmented_log = self._chat.invoke(
                {
                    'input': prompt
                }
            )

        # augmented_log = self._model(self._history.messages).content
        print(cb)
        return pd.concat([self._event_log, augmented_log])


@dataclasses.dataclass
class AugmentationConfig:
    augmentation: typing.Type[Augmentation]
    task_description: TaskDescription
    model_name: str
    augmentation_factor: float


class Augmenter(BasePipelineStep):

    def __init__(self, augmentations: typing.List[AugmentationConfig]) -> None:
        super().__init__()
        self._augmentations = augmentations

    def run(self, event_data: typing.Union[typing.List[pd.DataFrame], pd.DataFrame]) -> typing.Union[
        typing.List[pd.DataFrame], pd.DataFrame]:
        activities = event_log_utils.get_activities(event_log=event_data)
        resources = event_log_utils.get_resources(event_log=event_data)
        # TODO: Assertion just for testing purposes ... make clean!
        assert isinstance(event_data, pd.DataFrame)
        all_augmentations = []
        for aug in self._augmentations:
            augmenter = aug.augmentation(activities=activities, resources=resources, event_log=event_data,
                                         task_description=aug.task_description, model_name=aug.model_name,
                                         number_of_output_traces=number_of_output_traces)
            augmentation_result = Augmenter.partition_trace_generation(augmenter, event_data)
            # TODO: This is a first trial with a prefix equal to an existing trace. Change this by composing trace prefixes.
            # all_augmentations.append(augmenter.augment(
            #     event_log_utils.sample_traces(event_log=event_data, num_samples=1, strategy='rarity')[0]))
            # TODO: This is a first trial without any prefix. Change this by composing trace prefixes.
            all_augmentations.append(augmenter.augment(pd.DataFrame()))
        return all_augmentations

    @staticmethod
    def partition_trace_generation(aug: Augmentation, event_data: pd.DataFrame) -> typing.List[int]:
        """
        Returns a list specifying the number of traces to generate per step.
        """
        number_of_output_traces = math.ceil(aug.augmentation_factor * len(event_data)) - len(event_data)
        # TODO: Calculate this based on the maximum trace length and a heuristic including a safety buffer
        max_number_of_traces_per_iteration = 10
        number_of_iterations = math.ceil(number_of_output_traces / max_number_of_traces_per_iteration)
        number_of_traces_for_last_iteration = number_of_output_traces - number_of_iterations * max_number_of_traces_per_iteration

        traces_per_iteration = [max_number_of_traces_per_iteration] * number_of_iterations
        if number_of_traces_for_last_iteration > 0:
            traces_per_iteration.append(number_of_traces_for_last_iteration)

        return traces_per_iteration


class DummyAugmentation(Augmentation):

    def augment(self, trace_to_augment: pd.DataFrame, example_traces: typing.List[pd.DataFrame] = None) -> pd.DataFrame:
        return trace_to_augment


class ZeroShotLLMAugmentation(Augmentation):
    pass


class FewShotLLMAugmentation(Augmentation):
    def __init__(self, activities: typing.Set[str], resources: typing.List[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, model_name: str):
        super().__init__(activities=activities, resources=resources, event_log=event_log,
                         task_description=task_description, model_name=model_name)

        # TODO: Add examples by extending init step! See FewShotPromptTemplate from the docu (or the old
        #  RecurrentTraceGenerator for a manually implemented example)!
