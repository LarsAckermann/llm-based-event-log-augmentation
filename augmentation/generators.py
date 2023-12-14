import abc
import typing

import langchain
import pandas as pd
from langchain import chat_models
from langchain import memory as lc_memory
from langchain import prompts as lc_prompts
from langchain.chat_models import base, ChatOpenAI
from langchain.prompts import chat as lc_chat

import utils.event_log_utils as log_utils
from augmentation.model import llm_input_output
from utils import event_log_utils


# class RecurrentTraceGenerator:
#     def __init__(self, activities: typing.List[str], resources: typing.List[str], event_log: pd.DataFrame,
#                  task_description: str):
#         self._event_log = event_log
#         self._activities = activities
#         self._resources = resources
#         self._producer = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
#         self._history = lc_memory.ChatMessageHistory()
#         self._history.add_message(self._compose_system_message(task_description))
#
#     def _compose_system_message(self, task_description: str):
#         RecurrentTraceGenerator._check_system_message_string(task_description)
#         system_message_prompt_template = lc_prompts.SystemMessagePromptTemplate(template=task_description,
#                                                                                 input_variables=['event_log',
#                                                                                                  'activities',
#                                                                                                  'resources'
#                                                                                                  ])
#         system_prompt = system_message_prompt_template.format(event_log=log_utils.format_event_log(self._event_log),
#                                                               activities=self._activities,
#                                                               resources=self._resources)
#         return lc_chat.SystemMessage(template=system_prompt)
#
#     @staticmethod
#     def _check_system_message_string(task_description: str):
#         assert task_description, '"task_description" must not be empty or null"'
#         assert '{event_log}' in task_description, 'Placeholder "event_log" missing!'
#         assert '{activities}' in task_description, 'Placeholder "activities" missing!'
#         assert '{resources}' in task_description, 'Placeholder "resources" missing!'
#
#     @staticmethod
#     def format_input_trace(input_trace: pd.DataFrame) -> str:
#         raise NotImplementedError()
#
#     def add_examples(self, example_traces: typing.List[pd.DataFrame], masking_probability: float):
#         for trace in example_traces:
#             example_trace_as_string = log_utils.format_trace(trace, masking_probability)
#             self._history.add_ai_message...
#
#     # TODO: Replace with sampling from a set of traces?
#     @staticmethod
#     def get_prompt(input_trace: pd.DataFrame) -> base.BaseMessage:
#         input_trace_as_string = log_utils.format_trace(input_trace, 0.0)
#         return llm_input.input_prompt_template(input_trace_as_string)
#
#     def generate_traces(self, input_trace: pd.DataFrame) -> typing.Tuple[str, pd.DataFrame]:
#         prompt = RecurrentTraceGenerator.get_prompt(input_trace)
#
#         print('~~~~~~~~~~~~~~~~~~~')
#         print(f'System: {self._history.messages[0]}')
#
#         for message in self._history.messages[1:]:
#             print('~~~~~~~~~~~~~~~~~~~~')
#             print(f'{message.type}: {message}')
#
#         self._history.add_message(prompt)
#         trace = self._producer(self._history.messages).content
#
#         return trace, log_utils.parse_trace_from_json(trace)


class TraceGenerator(abc.ABC):
    def __init__(self, activities: typing.List[str], resources: typing.List[str]):
        self._producer = self._get_producer()
        self._activities = activities
        self._resources = resources

    def _get_producer(self) -> base.BaseChatModel:
        raise NotImplementedError()

    def _get_prompt(self, example_traces: typing.List[pd.DataFrame],
                    input_trace: pd.DataFrame) -> typing.List[base.BaseMessage]:
        messages = [self._get_system_prompt()]

        for trace in example_traces:
            human_message = f'{self.format_input_trace(trace)}'
            messages.append(langchain.prompts.chat.HumanMessage(content=human_message, example=True))
            messages.append(langchain.prompts.chat.AIMessage(content=log_utils.format_trace(trace), example=True))

        human_message = f'{self.format_input_trace(input_trace)}'
        messages.append(langchain.prompts.chat.HumanMessage(content=human_message))

        return messages

    @staticmethod
    def format_input_trace(input_trace: pd.DataFrame) -> str:
        raise NotImplementedError()

    def _get_system_prompt(self) -> langchain.prompts.chat.SystemMessage:
        raise NotImplementedError()

    def generate_trace(self, example_traces: typing.List[pd.DataFrame],
                       input_trace: pd.DataFrame) -> typing.Tuple[str, pd.DataFrame]:
        prompt = self._get_prompt(example_traces, input_trace)
        print('~~~~~~~~~~~~~~~~~~~')
        print(f'System: {prompt[0]}')

        for h, a in zip(prompt[1:-1:2], prompt[2:-1:2]):
            print('~~~~~~~~~~~~~~~~~~~~')
            print(f'Human: {h}')
            print(f'AI   : {a}')

        trace = self._producer(prompt).content

        return trace, log_utils.parse_trace(trace)


class SynthesizerTraceGenerator(TraceGenerator):

    def _get_system_prompt(self) -> langchain.prompts.chat.SystemMessage:
        return langchain.prompts.chat.SystemMessage(content='You are a business process management expert, '
                                                            'tasked with completing event log traces. '
                                                            'You should not change the initial trace prefix, '
                                                            'only add more events. \n'
                                                            'Each trace consists of events, separated by >>, '
                                                            'each event consists of attributes, '
                                                            'separated by | and enclosed in ".')

    def _get_producer(self) -> base.BaseChatModel:
        return chat_models.ChatOpenAI()

    @staticmethod
    def format_input_trace(input_trace: pd.DataFrame) -> str:
        return log_utils.format_trace(input_trace)


class UnMaskTraceGenerator(TraceGenerator):
    def _get_producer(self) -> langchain.LLMChain:
        llm = chat_models.ChatOpenAI(model_name='gpt-3.5-turbo-0301')
        template = f"""
        You are a business process expert working with process traces contained in an event log.
        The current eventlog of traces looks like this:
        {{event_log}}
        Each trace consists of events, separated by >>, each event consists of attributes, separated by | and enclosed in ".
        Given a trace, where some attributes are masked with a ?, replace ?, so the resulting trace is similar to the ones in the current eventlog. 
        ###
        Masked: {{example_trace}}
        Filled: {{example_completion}}
        ###
        Masked: {{input_trace}}
        Filled: 
        """
        prompt = langchain.PromptTemplate(template=template, input_variables=['event_log', 'activities', 'resources',
                                                                              'example_trace', 'example_completion',
                                                                              'example_length',
                                                                              'input_trace', 'target_length'])
        return langchain.LLMChain(prompt=prompt, llm=llm)

    @staticmethod
    def format_input_trace(input_trace: pd.DataFrame) -> str:
        return log_utils.format_trace(input_trace, masking_probability=.25)


class PrefixCompletionTraceGenerator(TraceGenerator):
    def _get_system_prompt(self) -> langchain.prompts.chat.SystemMessage:
        return langchain.prompts.chat.SystemMessage(content='You are a business process management expert, '
                                                            'tasked with completing event log traces.\n'
                                                            'The following encoding description must be used.'
                                                            'Each trace consists of events, separated by >>, '
                                                            'each event consists of attributes, '
                                                            'separated by | and enclosed in ".\n'
                                                            'The first attribute is the Activity, '
                                                            'describing what was done in this event. '
                                                            'The second attribute is the Resource, '
                                                            'that triggered the event. '
                                                            'The third attribute is the Timestamp, '
                                                            'that describes when the event was triggered.\n'
        # 'The list of valid activities is:'
        # f'{self._activities}'
        # 'The list of valid resources is:'
        # f'{self._resources}'
                                                            'Complete traces, so that they are similar to the ones '
                                                            'you created already, and only use Activities and '
                                                            'Resources you already used in previous messages.\n'
                                                            'You should not change the initial trace prefix, '
                                                            'only add more events.\n'
                                                    )

    def _get_producer(self) -> base.BaseChatModel:
        llm = chat_models.ChatOpenAI(model_name='gpt-3.5-turbo-0301')
        return llm

    @staticmethod
    def format_input_trace(input_trace: pd.DataFrame) -> str:
        return log_utils.format_trace(event_log_utils.get_trace_prefix(input_trace))
