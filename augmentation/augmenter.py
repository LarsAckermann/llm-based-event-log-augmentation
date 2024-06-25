import abc
import dataclasses
import typing
from operator import itemgetter
from typing import Any

import langchain_core.callbacks as lc_callbacks
import langchain_core.messages as lc_c_messages
import pandas as pd
from langchain import memory as lc_memory
from langchain import prompts as lc_prompts
from langchain import schema as lc_schema
from langchain_core.runnables import history as lc_history
from langchain_core import chat_history as lc_chat_history
from langchain.schema import runnable as lc_runnable
from langchain_anthropic import ChatAnthropic
from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.runnables import RunnableSerializable
from langchain_openai.chat_models import ChatOpenAI
from langchain_openai.chat_models.base import BaseChatModel
from pandas import DataFrame
from tqdm import tqdm

from augmentation.experiment.ll_models import ModelInformation
from augmentation.model import llm_input_output
from augmentation.model.llm_history import SlidingWindowChatMessageHistory
from augmentation.model.llm_input_output import TaskDescription
from augmentation.utils import input_formatter
from augmentation.utils.callbacks import GetAIResponseMessageCallback, LogInputMessages
from augmentation.utils.log_partitioner import OutputPartitioner
from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep
from utils import event_log_utils

HISTORY_KEY = 'message_history'
INPUT_KEY = 'input'
HARD_CODED_SESSION_ID = '1'


class RunnableWrapper:
    """
    Wraps a runnable (or any other class) and prints all function calls. Wrapping an LLM thus reports all calls as close
    to the actual request as possible.
    """
    def __init__(self, wrapped_class):
        self.wrapped_class = wrapped_class

    def __getattr__(self, attr):
        original_func = getattr(self.wrapped_class, attr)

        def wrapper(*args, **kwargs):
            print(f"Calling function: {attr}")
            print(f"Arguments: {args}, {kwargs}")
            result = original_func(*args, **kwargs)
            print(f"Response: {result}")
            return result

        return wrapper


class Augmentation(abc.ABC):
    def __init__(self, activities: typing.Set[str], resources: typing.Set[str], event_log: pd.DataFrame,
                 task_description: TaskDescription, parser: lc_schema.BaseOutputParser[pd.DataFrame],
                 model_information: ModelInformation, augmentation_factor: float,
                 dry_run: bool, temperature: float, raw_results_log_file_path: str, messages_log_file_path: str,
                 history_window_size: int):
        self._ai_response_access_callback = GetAIResponseMessageCallback()
        self._raw_result_file_path = raw_results_log_file_path
        self._messages_log_file_path = messages_log_file_path
        self._activities = activities
        self._resources = resources
        self._event_log = event_log
        self._task_description = task_description
        self._augmentation_factor = augmentation_factor
        self._model_information = model_information
        self._model = Augmentation.configure_model(model_information=model_information, temperature=temperature,
                                                   messages_log_file_path=messages_log_file_path)
        self._output_parser = parser
        self._dry_run = dry_run
        self._history_window_size = history_window_size
        # self._memory = lc_memory.ConversationBufferMemory(memory_key=HISTORY_KEY, return_messages=True)
        # self._memory.chat_memory = SlidingWindowChatMessageHistory(history_window_size=history_window_size)
        self._history_store = {}
        # TODO: If multiple sessions per run are required, the following constant needs to be a parameter!
        self._session_id = 1

    @staticmethod
    def configure_model(model_information: ModelInformation, temperature: float,
                        messages_log_file_path: str) -> BaseChatModel:
        callbacks = [LogInputMessages(messages_log_file_path)]
        chat_model = Augmentation.init_chat_model(model_information=model_information, callbacks=callbacks)
        if temperature >= 0.0:
            chat_model.temperature = temperature
        return chat_model

    @staticmethod
    def init_chat_model(model_information: ModelInformation,
                        callbacks: typing.List[lc_callbacks.BaseCallbackHandler]) -> BaseChatModel:

        if 'gpt' in model_information.model_name:
            chat_model = ChatOpenAI(model_name=model_information.model_name, callbacks=callbacks)
        elif 'claude' in model_information.model_name:
            chat_model = ChatAnthropic(model=model_information.model_name, max_tokens=model_information.max_tokens,
                                 callbacks=callbacks)
        else:
            raise ValueError(f'Model type currently not supported! Model was: {model_information.model_name}')
        chat_model.client = RunnableWrapper(chat_model.client)
        return chat_model

    def get_session_history(self, session_id: str) -> lc_history.BaseChatMessageHistory:
        if session_id not in self._history_store:
            self._history_store[session_id] = SlidingWindowChatMessageHistory(
                history_window_size=self._history_window_size)
        return self._history_store[session_id]

    # def _add_to_history(self, human_message: str, ai_message: str):
    #     self._memory.save_context({'input': human_message},
    #                               {'output': ai_message})

    def augment(self, trace_to_augment: pd.DataFrame) -> pd.DataFrame:

        # Handling input and output and init chat
        generation_partitioning = OutputPartitioner.partition_trace_generation(
            augmentation_factor=self._augmentation_factor, event_data=self._event_log,
            model_information=self._model_information, model=self._model)

        chat = self._init_chat(task_description=self._task_description,
                               number_of_traces_to_generate_in_first_iteration=generation_partitioning.number_of_traces_per_iteration)

        # Starting the augmentation procedure
        if self._dry_run:
            return self._event_log

        augmentation_result = [self._event_log]

        with get_openai_callback() as cb:
            # Determining the number of iterations; adding one to also iterate for the augmentation step according to 'rest'
            if generation_partitioning.rest > 0:
                iterations = range(0, generation_partitioning.number_of_iterations + 1)
            else:
                iterations = range(0, generation_partitioning.number_of_iterations)

            last_iteration_index = max(iterations)

            # Starting the generation task
            for i in tqdm(iterations, desc='Executing augmentation steps'):
                # First augmentation step requires different prompt...

                if i == 0:
                    if 'gpt' in self._model_information.model_name:
                        # Strange but GPT performs better when starting with an empty input message.
                        augmentation_result.append(
                            self._invoke_chat(
                                input_message=lc_c_messages.HumanMessage(content=''),
                                chat=chat))
                    elif 'claude' in self._model_information.model_name:
                        augmentation_result.append(self._invoke_chat(
                            input_message=lc_c_messages.HumanMessage(content='Now start the generation'), chat=chat))
                    else:
                        raise ValueError(
                            f'Model {self._model_information.model_name} currently not supported by llm-based augmenter.')
                    # The system prompt already contains all information for the first generation round; no input prompt needed

                # Regular iterations with equal number of traces
                elif i < last_iteration_index or generation_partitioning.rest == 0:
                    prompt = self._get_input_message(input_trace=trace_to_augment,
                                                     number_of_output_traces=generation_partitioning.number_of_traces_per_iteration)

                    # Now iterate until enough traces are generated
                    augmentation_result.append(
                        self._invoke_chat(input_message=prompt, chat=chat))

                # The rest of the traces to generate (i.e., no "full iteration")
                elif generation_partitioning.rest != 0:
                    prompt = self._get_input_message(input_trace=trace_to_augment,
                                                     number_of_output_traces=generation_partitioning.rest)
                    augmentation_result.append(
                        self._invoke_chat(input_message=prompt, chat=chat))
                else:
                    # There is nothing to do anymore!
                    pass

        # augmented_log = self._model(self._history.messages).content
        print(cb)
        return pd.concat(augmentation_result, ignore_index=True)

    def _get_input_message(self, input_trace: pd.DataFrame, number_of_output_traces: int) -> lc_c_messages.BaseMessage:
        input_trace_for_llm = input_formatter.format_trace(index=0, trace=input_trace, masking_probability=0.0)

        return llm_input_output.create_continuation_input_message_prompt(
            input_trace=input_trace_for_llm,
            number_of_traces_to_generate=number_of_output_traces)

    def _init_chat(self, task_description: TaskDescription, number_of_traces_to_generate_in_first_iteration: int) -> \
            RunnableSerializable[dict[str, Any], DataFrame]:
        context_message = llm_input_output.create_system_message(task_description=task_description,
                                                                 format_instructions=self._output_parser.get_format_instructions(),
                                                                 activities=self._activities,
                                                                 event_log=self._event_log,
                                                                 model=self._model,
                                                                 model_information=self._model_information,
                                                                 number_of_traces_to_generate_in_first_iteration=number_of_traces_to_generate_in_first_iteration)
        print(
            f'System message\'s number of tokens: {self._model.get_num_tokens_from_messages([context_message])}')

        messages = [
            context_message,
            lc_prompts.MessagesPlaceholder(variable_name=HISTORY_KEY)
        ]
        if 'claude' in self._model_information.model_name:
            # Claude requires at least one input message
            messages.append(("human", "{input}"))
        conversation_prompt = lc_prompts.ChatPromptTemplate.from_messages(messages=messages)
        print(f'Format instructions: {self._output_parser.get_format_instructions()}')
        runnable = (
                conversation_prompt
                | self._model
                | self._output_parser
        )
        return lc_history.RunnableWithMessageHistory(
            runnable,
            self.get_session_history,
            input_messages_key=INPUT_KEY,
            history_messages_key=HISTORY_KEY
        )

    def _invoke_chat(self, chat, input_message: lc_c_messages.BaseMessage) -> pd.DataFrame:
        assert input_message, 'Parameter input_message must not be none! Pass empty message in case you do not have any input!'
        invocation_result = chat.invoke(
            input={
                'input': input_message.content
            }
            ,
            config={
                'callbacks': [self._ai_response_access_callback],
                'configurable': {'session_id': HARD_CODED_SESSION_ID}
            }
        )
        self.get_session_history(HARD_CODED_SESSION_ID).add_message(input_message)
        ai_response = self._ai_response_access_callback.get_ai_response()
        self.get_session_history(HARD_CODED_SESSION_ID).add_message(ai_response)
        # raw_result = self._save_history_callback.get_raw_result_text()
        return invocation_result

    # def _log_input_and_raw_results(self):
    #     with open(self._raw_result_file_path, 'w') as f:
    #         for message in self._memory.chat_memory.messages:
    #             f.write(f'({message.type}):\n{message}')
    #             f.write('\n')
    #             f.write('-' * 20)
    #             f.write('\n')
    #     pass


@dataclasses.dataclass
class AugmentationConfig:
    augmentation: typing.Type[Augmentation]
    task_description: TaskDescription
    parser: lc_schema.BaseOutputParser[pd.DataFrame]
    model_information: ModelInformation
    augmentation_factor: float
    temperature: float
    raw_results_log_file_path: str
    messages_log_file_path: str
    history_window_size: int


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
                                         temperature=aug.temperature,
                                         raw_results_log_file_path=aug.raw_results_log_file_path,
                                         messages_log_file_path=aug.messages_log_file_path,
                                         history_window_size=aug.history_window_size)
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
                'formatting_prompt': aug.parser.get_format_instructions(),
                'history_window_size': aug.history_window_size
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
