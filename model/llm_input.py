import langchain.pydantic_v1 as lc_pydantic
import pandas as pd
from langchain.prompts import chat as lc_chat
import typing

input_prompt_template = lc_chat.HumanMessagePromptTemplate(template='Input:\n {input}')


class EventLog(lc_pydantic.BaseModel):
    events: typing.List[typing.List[str]] = lc_pydantic.Field(
        description='Traces consisting of events described in terms of attributes in the ordering: Activity, Resource, '
                    'Timestamp with format yyyy-MM-dd HH:mm')

    @lc_pydantic.validator('events')
    def all_attributes_present(cls, trace):
        for event in trace:
            if len(event) != 3:
                raise ValueError("Events always need to consist of three fields: Activity, Resource, Timestamp")
            return trace


def input_prompt_template(input_as_string: str) -> lc_chat.BaseMessage:
    return input_prompt_template.format(input=input_as_string)
