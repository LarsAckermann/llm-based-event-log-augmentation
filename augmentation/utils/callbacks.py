import json
import os.path
import typing
from typing import Dict, Any, List, Optional
from uuid import UUID

from langchain_core import messages as lc_messages
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult, ChatGeneration


class GetAIResponseMessageCallback(BaseCallbackHandler):

    def __init__(self):
        super().__init__()
        self._ai_response = None

    def on_llm_end(self, response: LLMResult, **kwargs: typing.Any) -> typing.Any:
        self._ai_response = response.generations[0][0].message
        return self._ai_response

    def get_ai_response(self) -> lc_messages.AIMessage:
        return self._ai_response


class LogInputAndOutputMessages(BaseCallbackHandler):

    def __init__(self, logging_path: str):
        super().__init__()
        self._logging_folder_path = logging_path
        self._no_of_chat_model_starts = 0
        self._no_of_chat_model_completions = 0

    def on_chat_model_start(self, serialized: Dict[str, Any], messages: List[List[lc_messages.BaseMessage]], *,
                            run_id: UUID,
                            parent_run_id: Optional[UUID] = None, tags: Optional[List[str]] = None,
                            metadata: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:

        log_file_path = os.path.join(self._logging_folder_path, f'{self._no_of_chat_model_starts}_input_{run_id}.json')
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        with open(log_file_path, 'w') as f:
            to_log = {}
            for group_index, message_group in enumerate(messages):
                to_log[f'{group_index}'] = [message.__dict__ for message in message_group]
                json.dump(to_log, f)
        self._no_of_chat_model_starts += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, parent_run_id: Optional[UUID] = None,
                   **kwargs: Any) -> Any:
        log_file_path = os.path.join(self._logging_folder_path, f'{self._no_of_chat_model_completions}_output_{run_id}.json')
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        with open(log_file_path, 'w') as f:
            to_log = {}
            for gen_index, generations_list in enumerate(response.generations):
                to_log[f'{gen_index}'] = [generation.message.__dict__ for generation in generations_list]
                json.dump(to_log, f)
        self._no_of_chat_model_completions += 1

def message_to_dict(message: lc_messages.BaseMessage):
    pass
