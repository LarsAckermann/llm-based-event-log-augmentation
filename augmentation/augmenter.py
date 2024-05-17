import abc
import dataclasses
import typing
from operator import itemgetter
from typing import Any

import langchain_core.messages as lc_c_messages
import pandas as pd
from langchain import memory as lc_memory
from langchain import prompts as lc_prompts
from langchain import schema as lc_schema
from langchain.schema import runnable as lc_runnable
from langchain_community.callbacks import get_openai_callback
from langchain_community.chat_models import ChatOpenAI
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.runnables import RunnableSerializable
from pandas import DataFrame
from tqdm import tqdm

from augmentation.experiment.ll_models import ModelInformation
from augmentation.model import llm_input_output
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import input_formatter
from augmentation.utils.callbacks import GetRawResultCallback
from augmentation.utils.log_partitioner import OutputPartitioner, Partitioning
from augmentation.utils.output_parser import CompactEventChainOutputParser
from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep
from utils import event_log_utils

HISTORY_KEY = 'chat_history'

class Augmentation(abc.ABC):
    _memory = lc_memory.ConversationBufferMemory(memory_key=HISTORY_KEY, return_messages=True)

    def __init__(self, activities: typing.Set[str], resources: typing.Set[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, parser: lc_schema.BaseOutputParser[pd.DataFrame],
                 model_information: ModelInformation, augmentation_factor: float,
                 dry_run: bool, temperature: float, top_p: float):
        self._save_history_callback = GetRawResultCallback()
        self._activities = activities
        self._resources = resources
        self._event_log = event_log
        self._task_description = task_description
        self._augmentation_factor = augmentation_factor
        self._model_information = model_information
        self._model = Augmentation._configure_model(model_information.model_name, temperature, top_p)
        self._output_parser = parser
        self._chat = self.compose_chat(task_description)
        self._dry_run = dry_run

    def compose_chat(self, task_description: TaskDescription) -> RunnableSerializable[dict[str, Any], DataFrame]:
        context_message = llm_input_output.create_system_message(task_description=task_description,
                                                                 activities=self._activities,
                                                                 event_log=self._event_log)
        print(
            f'System message\'s number of tokens: {self._model.get_num_tokens_from_messages([context_message])}')

        messages = [
            context_message
        ]
        messages.extend(self._compose_chat_start_messages())
        conversation_prompt = lc_prompts.ChatPromptTemplate.from_messages(messages=messages)
        print(f'Format instructions: {self._output_parser.get_format_instructions()}')
        return (
                lc_runnable.RunnablePassthrough.assign(
                    chat_history=lc_runnable.RunnableLambda(self._memory.load_memory_variables) | itemgetter(
                        HISTORY_KEY)
                )
                | conversation_prompt
                | self._model
                | self._output_parser
        )

    @staticmethod
    def _configure_model(model_name: str, temperature: float, top_p: float) -> ChatOpenAI:
        if temperature >= 0.0 and top_p < 0.0:
            return ChatOpenAI(model_name=model_name, temperature=temperature)
        elif temperature < 0.0 and top_p >= 0.0:
            return ChatOpenAI(model_name=model_name, top_p=top_p)
        elif temperature >= 0.0 and top_p >= 0.0:
            return ChatOpenAI(model_name=model_name, temperature=temperature, top_p=top_p)
        else:
            return ChatOpenAI(model_name=model_name)

    def _compose_chat_start_messages(self) -> list[MessagesPlaceholder | tuple[str, str]]:

        log_as_input_ai_message_pairs = llm_input_output.create_event_log_messages(event_log=self._event_log,
                                                                                   model_information=self._model_information,
                                                                                   model=self._model)
        for log_query, partial_log in log_as_input_ai_message_pairs:
            self._add_to_history(log_query.content, partial_log.content)
        input_placeholder = llm_input_output.create_input_placeholder_message()

        return [
            lc_prompts.MessagesPlaceholder(variable_name=HISTORY_KEY),
            input_placeholder
        ]

    def _add_to_history(self, human_message: str, ai_message: str):
        self._memory.save_context({'command': human_message},
                                  {'output': ai_message})

    def get_input_message(self, input_trace: pd.DataFrame, number_of_output_traces: int,
                          continuation: bool) -> lc_c_messages.BaseMessage:
        input_trace_for_llm = input_formatter.format_trace(0, input_trace, 0.0)

        if continuation:
            return llm_input_output.create_continuation_input_message_prompt(
                input_trace=input_trace_for_llm,
                number_of_traces_to_generate=number_of_output_traces)

        else:
            return llm_input_output.create_input_message_prompt_with_format_instructions(
                parser=self._output_parser,
                input_trace=input_trace_for_llm,
                number_of_traces_to_generate=number_of_output_traces)

    def augment(self, trace_to_augment: pd.DataFrame) -> pd.DataFrame:

        generation_partitioning = OutputPartitioner.partition_trace_generation(
            augmentation_factor=self._augmentation_factor, event_data=self._event_log,
            model_information=self._model_information, model=self._model)

        if self._dry_run:
            return self._event_log

        augmentation_result = [self._event_log]
        initiation_prompt = self.get_input_message(input_trace=trace_to_augment,
                                                   number_of_output_traces=generation_partitioning.number_of_traces_per_iteration,
                                                   continuation=False)

        with get_openai_callback() as cb:
            # Determining the number of iterations; adding one to also iterate for the augmentation step according to 'rest'
            if generation_partitioning.rest > 0:
                iterations = range(0, generation_partitioning.number_of_iterations + 1)
            else:
                iterations = range(0, generation_partitioning.number_of_iterations + 1)

            last_iteration_index = max(iterations)

            # Starting the generation task
            for i in tqdm(iterations, desc='Executing augmentation steps'):
                # First augmentation step requires different prompt...
                if i == 0:
                    augmented_log = self._invoke_chat(initiation_prompt)
                    augmentation_result.append(augmented_log)

                # Regular iterations with equal number of traces
                elif i < last_iteration_index | generation_partitioning.rest == 0:
                    prompt = self.get_input_message(input_trace=trace_to_augment,
                                                    number_of_output_traces=generation_partitioning.number_of_traces_per_iteration,
                                                    continuation=True)

                    # Now iterate until enough traces are generated
                    self.generate_self_refreshing(current_iteration=i, partitioning=generation_partitioning,
                                                  prompt_without_refreshing=prompt)

                # The rest of the traces to generate (i.e., no "full iteration")
                elif generation_partitioning.rest != 0:
                    prompt = self.get_input_message(input_trace=trace_to_augment,
                                                    number_of_output_traces=generation_partitioning.rest,
                                                    continuation=True)
                    augmentation_result.append(
                        self.generate_self_refreshing(current_iteration=i, partitioning=generation_partitioning,
                                                      prompt_without_refreshing=prompt))
                else:
                    # There is nothing to do anymore!
                    pass

        # augmented_log = self._model(self._history.messages).content
        print(cb)
        return pd.concat(augmentation_result, ignore_index=True)

    def generate_self_refreshing(self, current_iteration: int, partitioning: Partitioning,
                                 prompt_without_refreshing: lc_c_messages.BaseMessage):
        # Do we need to refresh the task description before generating?
        if (current_iteration + 1) == partitioning.refresh_after_iterations:
            refreshing_generation_message = llm_input_output.create_refreshing_input_message_prompt_with_format_instructions(
                refreshing_instructions=self._task_description.task_instructions.refresh_prompt,
                input_trace='',
                number_of_traces_to_generate=partitioning.number_of_traces_per_iteration,
                parser=self._output_parser
            )
            return self._invoke_chat(refreshing_generation_message)
        else:
            return self._invoke_chat(prompt_without_refreshing)

    def _invoke_chat(self, input_message: lc_c_messages.BaseMessage = None) -> pd.DataFrame:
        invocation_result = self._chat.invoke(
            {
                'command': input_message.content
            }
            ,
            {
                'callbacks': [self._save_history_callback]
            }
        )
        self._add_to_history(input_message.content, self._save_history_callback.get_raw_result_text())

        print(self._memory.load_memory_variables({}))
        return invocation_result


@dataclasses.dataclass
class AugmentationConfig:
    augmentation: typing.Type[Augmentation]
    task_description: TaskDescription
    parser: lc_schema.BaseOutputParser[pd.DataFrame]
    model_information: ModelInformation
    augmentation_factor: float
    temperature: float
    top_p: float


class Augmenter(BasePipelineStep):

    def __init__(self, augmentations: typing.List[AugmentationConfig]) -> None:
        super().__init__()
        self._augmentations = augmentations

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> typing.Union[typing.List[pd.DataFrame], pd.DataFrame]:
        # TODO: Assertion just for testing purposes ... make clean!
        assert isinstance(train_aug, pd.DataFrame)
        all_activities, all_resources = Augmenter._get_all_activities_and_resources_in_full_log(context)
        all_augmentations = []
        for aug in self._augmentations:
            augmenter = aug.augmentation(activities=all_activities, resources=all_resources, event_log=train_aug,
                                         task_description=aug.task_description, parser=aug.parser,
                                         model_information=aug.model_information,
                                         augmentation_factor=aug.augmentation_factor, dry_run=dry_run,
                                         temperature=aug.temperature, top_p=aug.top_p)
            # TODO: This is a first trial with a prefix equal to an existing trace. Change this by composing trace prefixes.
            # all_augmentations.append(augmenter.augment(
            #     event_log_utils.sample_traces(event_log=event_data, num_samples=1, strategy='rarity')[0]))
            # TODO: This is a first trial without any prefix. Change this by composing trace prefixes.
            all_augmentations.append(augmenter.augment(pd.DataFrame()))
        return all_augmentations

    @staticmethod
    def get_name() -> str:
        return 'Augmenter'

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        aug_configs = []
        for aug in self._augmentations:
            aug_config_to_log = {
                'aug_name': aug.augmentation.__name__,
                'augmentation factor': aug.augmentation_factor,
                'temperature': aug.temperature,
                'model': aug.model_information.model_name,
                'sys_prompt': aug.task_description.task_instructions.task_prompt,
                'sys_prompt_filename': aug.task_description.prompt_name,
                'refresh_prompt': aug.task_description.task_instructions.refresh_prompt,
                'formatting_prompt': aug.parser.get_format_instructions()
            }
            aug_configs.append(aug_config_to_log)

        return aug_configs

    @staticmethod
    def _get_all_activities_and_resources_in_full_log(context: AbstractPipelineContext) -> typing.Tuple[
        typing.Set[str], typing.Set[str]]:
        full_log = context.get_full_event_log()
        return event_log_utils.get_activities(full_log), event_log_utils.get_resources(full_log)


class ZeroShotLLMAugmentation(Augmentation):
    pass
