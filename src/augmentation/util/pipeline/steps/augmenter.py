from __future__ import annotations

from abc import abstractmethod

from ..contracts import PipelineContext, Step


class Augmenter(Step):
    requires = {"field:split_data"}
    produces = {"field:augmented_data"}

    @abstractmethod
    def __call__(self, context: PipelineContext) -> PipelineContext:
        raise NotImplementedError


class LLMAugmenter(Augmenter):
    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)
        # Placeholder: pass through the train partition as augmented data.
        context.augmented_data = context.split_data["train"]
        return context


class EDAugmenter(Augmenter):
    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)
        # Placeholder: pass through the train partition as augmented data.
        context.augmented_data = context.split_data["train"]
        return context


def create_augmenter(augmenter_type: str) -> Augmenter:
    augmenter_factories: dict[str, type[Augmenter]] = {
        "llm": LLMAugmenter,
        "ed": EDAugmenter,
    }

    try:
        return augmenter_factories[augmenter_type.lower()]()
    except KeyError as exc:
        available = ", ".join(sorted(augmenter_factories))
        raise ValueError(
            f"Unknown augmenter type '{augmenter_type}'. Expected one of: {available}."
        ) from exc