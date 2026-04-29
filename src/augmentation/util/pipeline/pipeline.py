from .contracts import PipelineContext, Step
from .steps import DataSplitter, EventPreprocessor, Evaluator, XESLoader, XESWriter, create_augmenter


class AugmentationPipeline:
    def __init__(
        self,
        file_path: str,
        output_path: str | None = None,
        show_progress: bool = True,
        augmenter_type: str = "llm",
        training_size: float = 0.8,
    ):
        self.steps: list[Step] = [
            XESLoader(file_path),
            EventPreprocessor(),
            DataSplitter(training_size=training_size),
            create_augmenter(augmenter_type),
            Evaluator(),
            XESWriter(output_path),
        ]
        self.show_progress = show_progress
        self._validate_step_dependencies()

    def _print_progress(self, step_index: int, total_steps: int, step_name: str) -> None:
        bar_width = 30
        filled = int((step_index / total_steps) * bar_width)
        bar = "#" * filled + "-" * (bar_width - filled)
        print(f"[{bar}] {step_index}/{total_steps} {step_name}")

    def _validate_step_dependencies(self) -> None:
        available_fields: set[str] = set()
        for step in self.steps:
            missing_fields = step.required_fields() - available_fields
            if missing_fields:
                missing_fields_str = ", ".join(sorted(missing_fields))
                raise ValueError(
                    f"Invalid pipeline order: {step.__class__.__name__} is missing required fields: "
                    f"{missing_fields_str}."
                )
            available_fields |= step.produced_fields()

    def run(self) -> PipelineContext:
        context = PipelineContext()

        total_steps = len(self.steps)
        for idx, step in enumerate(self.steps, start=1):
            context = step(context)
            if self.show_progress:
                self._print_progress(idx, total_steps, step.__class__.__name__)
        return context
