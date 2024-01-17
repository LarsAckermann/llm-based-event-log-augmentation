import dataclasses
import typing

from langchain.memory import ConversationBufferMemory
from langchain_core.callbacks import BaseCallbackHandler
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
