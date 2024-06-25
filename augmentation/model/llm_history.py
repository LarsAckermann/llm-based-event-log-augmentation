import typing
from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage


class SlidingWindowChatMessageHistory(BaseChatMessageHistory):
    _messages = []

    def __init__(self, history_window_size: int):
        """
        Initializes the history with a window size.
        Args:
            history_window_size: 0 for no history, -1 for full history, n > 0 for history with n messages
        """
        self._history_window_size = history_window_size
        super().__init__()

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        self._messages.extend(messages)

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        self.add_messages(messages)

    @property
    def messages(self) -> typing.List[BaseMessage]:
        """Retrieve the last '_history_window_size' messages from the local file."""
        if self._history_window_size == 0:
            return []
        elif self._history_window_size == -1:
            return super().messages
        return self._messages[-self._history_window_size:]

    async def aget_messages(self) -> typing.List[BaseMessage]:
        return self.messages

    def clear(self) -> None:
        self._messages.clear()

    async def aclear(self) -> None:
        self.clear()
