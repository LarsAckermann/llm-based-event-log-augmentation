import dataclasses
import json
import os.path
import typing
from typing import Dict, Any, List, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


@dataclasses.dataclass
class RawResult:
    text: str = None


class GetRawResultCallback(BaseCallbackHandler):

    def __init__(self):
        self._raw_result = RawResult()
        super().__init__()

    def on_llm_end(self, response: LLMResult, **kwargs: typing.Any) -> typing.Any:
        self._raw_result.text = response.generations[0][0].text
        return response

    def get_raw_result_text(self) -> str:
        return self._raw_result.text


class LogInputMessages(BaseCallbackHandler):

    def __init__(self, logging_path: str):
        super().__init__()
        self._logging_folder_path = logging_path
        self._no_of_chat_model_starts = 0

    def on_chat_model_start(self, serialized: Dict[str, Any], messages: List[List[BaseMessage]], *, run_id: UUID,
                            parent_run_id: Optional[UUID] = None, tags: Optional[List[str]] = None,
                            metadata: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        log_file_path = os.path.join(self._logging_folder_path, f'{self._no_of_chat_model_starts}_{run_id}.json')
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        with open(log_file_path, 'w') as f:
            to_log = {}
            for group_index, message_group in enumerate(messages):
                to_log[f'{group_index}'] = [message.__dict__ for message in message_group]
                json.dump(to_log, f)
        self._no_of_chat_model_starts = self._no_of_chat_model_starts + 1

        # with open(self._logging_path, 'w') as f:
        # for g_idx, message_group in enumerate(messages):
        #     print(g_idx)
        #     f.write(f'{g_idx}\n')
        #     f.write('#' * 50)
        #     f.write('\n')
        #     for m_idx, message in enumerate(message_group):
        #         print(f'\t{message.content}')
        #         f.write(f'\t{message.content}\n')
        #         f.write('-' * 20)
        #     f.write('\n')
        #     f.write('#' * 50)
        #     f.write('\n')
