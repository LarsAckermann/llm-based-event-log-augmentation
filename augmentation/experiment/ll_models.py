import dataclasses
from enum import Enum


@dataclasses.dataclass
class ModelInformation:
    model_name: str
    max_tokens: int
    max_context_size: int


class Models(Enum):
    GPT_3_5 = ModelInformation(model_name='gpt-3.5-turbo', max_tokens=4096, max_context_size=4096)
    GPT_3_5_updated = ModelInformation(model_name='gpt-3.5-turbo-1106', max_tokens=4096, max_context_size=16385)
    GPT_4 = ModelInformation(model_name='gpt-4-0125-preview', max_tokens=4096, max_context_size=128000)
    GPT_4o = ModelInformation(model_name='gpt-4o-2024-05-13', max_tokens=4096, max_context_size=128000)
