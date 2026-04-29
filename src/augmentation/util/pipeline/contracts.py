from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import pandas as pd


@dataclass
class PipelineContext:
    """Shared pipeline state containing only step outputs."""

    event_log: pd.DataFrame | None = None
    split_data: dict[str, pd.DataFrame] | None = None
    augmented_data: pd.DataFrame | None = None
    evaluation_result: dict | None = None
    output_path: str | None = None


class Step(ABC):
    requires: ClassVar[set[str]] = set()
    produces: ClassVar[set[str]] = set()

    @classmethod
    def required_fields(cls) -> set[str]:
        return {
            requirement.split(":", 1)[1]
            for requirement in cls.requires
            if requirement.startswith("field:")
        }

    @classmethod
    def produced_fields(cls) -> set[str]:
        return {
            production.split(":", 1)[1]
            for production in cls.produces
            if production.startswith("field:")
        }

    def validate_context(self, ctx: PipelineContext) -> None:
        for field_name in self.required_fields():
            if getattr(ctx, field_name) is None:
                raise ValueError(
                    f"{self.__class__.__name__} requires context field '{field_name}' to be available."
                )

        for requirement in self.requires:
            if not requirement.startswith("col:"):
                continue

            _, field_name, column_name = requirement.split(":", 2)
            frame = getattr(ctx, field_name)
            if frame is None:
                raise ValueError(
                    f"{self.__class__.__name__} requires DataFrame field '{field_name}' but it is None."
                )
            if column_name not in frame.columns:
                raise ValueError(
                    f"{self.__class__.__name__} requires column '{column_name}' in '{field_name}'."
                )

    @abstractmethod
    def __call__(self, ctx: PipelineContext) -> PipelineContext:
        raise NotImplementedError