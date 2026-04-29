from __future__ import annotations

import pandas as pd

from ....evaluation.metrics import PrefixSuffixGainMetric
from ..contracts import PipelineContext, Step


class Evaluator(Step):
    requires = {
        "field:event_log",
        "field:split_data",
        "field:augmented_data",
        "col:event_log:case:concept:name",
        "col:event_log:concept:name",
        "col:event_log:time:timestamp",
    }
    produces = {"field:evaluation_result"}

    def __init__(self, print_results: bool = True):
        self.print_results = print_results

    def __call__(self, context: PipelineContext) -> PipelineContext:
        self.validate_context(context)

        full_event_log = context.event_log
        scarce_event_log = context.split_data["train"]
        augmented_event_log = context.augmented_data

        self._assert_required_columns(full_event_log, "event_log")
        self._assert_required_columns(scarce_event_log, "split_data['train']")
        self._assert_required_columns(augmented_event_log, "augmented_data")

        # Evaluate on scarce + synthetic traces, which matches the pipeline objective.
        scarce_plus_augmented_log = self._merge_logs_without_case_id_collisions(
            scarce_event_log=scarce_event_log,
            augmented_event_log=augmented_event_log,
        )

        trace_variant_metrics = self._compute_trace_variant_metrics(
            full_event_log=full_event_log,
            scarce_event_log=scarce_event_log,
            scarce_plus_augmented_log=scarce_plus_augmented_log,
        )
        prefix_suffix_gain = PrefixSuffixGainMetric.calculate(
            full_event_log=full_event_log,
            scarce_event_log=scarce_event_log,
            augmented_event_log=scarce_plus_augmented_log,
        )

        context.evaluation_result = {
            "trace_variant_metrics": trace_variant_metrics,
            "trace_variant_metrics_legacy_labels": self._build_legacy_metric_labels(trace_variant_metrics),
            "prefix_suffix_gain": prefix_suffix_gain,
            "summary": {
                "num_full_rows": len(full_event_log),
                "num_scarce_rows": len(scarce_event_log),
                "num_augmented_rows": len(augmented_event_log),
                "num_scarce_plus_augmented_rows": len(scarce_plus_augmented_log),
            },
        }

        if self.print_results:
            self._print_to_console(
                novel_valid_variants=trace_variant_metrics["novel_valid_variants"],
                legacy_metrics=context.evaluation_result["trace_variant_metrics_legacy_labels"],
                metrics=trace_variant_metrics["metrics"],
            )

        return context

    def _build_legacy_metric_labels(self, trace_variant_metrics: dict) -> dict[str, float]:
        metrics = trace_variant_metrics["metrics"]
        return {
            "Discovery status (Recall) baseline data [What percentage of all valid variants were discovered?]": metrics["recall_scarce"],
            "Discovery status (Recall) current (baseline data + aug) [What percentage of all valid variants were discovered?]": metrics["recall_current"],
            "Precision baseline data [How many variants in the baseline data are correct]": metrics["precision_scarce"],
            "Precision [how many newly found variants are correct] (aug)": metrics["precision_novel_augmented"],
            "Precision current (baseline data + aug) [how many variants are correct]": metrics["precision_current"],
            "F1 Score (baseline data)": metrics["f1_scarce"],
            "F1 Score (baseline data + aug)": metrics["f1_current"],
            "Found [what percentage of variants-to-find were found]": metrics["discovery_rate"],
            "Error rate [how many newly found variants are wrong] (aug)": metrics["error_rate_novel_augmented"],
        }

    @staticmethod
    def _format_signed(value: float) -> str:
        return f"{value:+.6f}"

    def _print_to_console(
        self,
        novel_valid_variants: list[list[str]],
        legacy_metrics: dict[str, float],
        metrics: dict[str, float],
    ) -> None:
        report = "\n########################################\n TRACE VARIANTS EVALUATION \n########################################\n"

        report += f"Aug. Factor current: {len(novel_valid_variants)} new and valid variants found\n"
        for variant in novel_valid_variants:
            report += f"\t\t {tuple(variant)} \n"

        report += "----------------------------------------------------\n"
        report += "Aug. Factor current:\n"
        for metric_name, metric_value in legacy_metrics.items():
            report += f"\t\t {metric_name}: {metric_value} \n"

        report += "---------------- GAIN ----------------\n"
        report += f"\t\t Precision gain (baseline + aug - baseline): {self._format_signed(metrics['precision_gain'])} \n"
        report += f"\t\t Recall gain (baseline + aug - baseline): {self._format_signed(metrics['recall_gain'])} \n"
        report += f"\t\t F1 gain (baseline + aug - baseline): {self._format_signed(metrics['f1_gain'])} \n"

        print(report)

    @staticmethod
    def _safe_div(numerator: int, denominator: int) -> float:
        if denominator <= 0:
            return 0.0
        return numerator / denominator

    @staticmethod
    def _f1(precision: float, recall: float) -> float:
        if precision == 0 and recall == 0:
            return 0.0
        return 2 * ((precision * recall) / (precision + recall))

    @staticmethod
    def _get_trace_variants(event_log: pd.DataFrame) -> set[tuple[str, ...]]:
        variants: set[tuple[str, ...]] = set()

        sorted_log = event_log.sort_values(["case:concept:name", "time:timestamp"])
        for _, trace in sorted_log.groupby("case:concept:name"):
            variants.add(tuple(trace["concept:name"].tolist()))

        return variants

    def _assert_required_columns(self, event_log: pd.DataFrame, label: str) -> None:
        required_columns = {"case:concept:name", "concept:name", "time:timestamp"}
        missing = sorted(required_columns - set(event_log.columns))
        if missing:
            raise ValueError(
                f"{self.__class__.__name__} requires columns {missing} in '{label}'."
            )

    @staticmethod
    def _merge_logs_without_case_id_collisions(
        scarce_event_log: pd.DataFrame,
        augmented_event_log: pd.DataFrame,
    ) -> pd.DataFrame:
        scarce_copy = scarce_event_log.copy()
        augmented_copy = augmented_event_log.copy()

        scarce_case_ids = set(scarce_copy["case:concept:name"].astype(str).unique())
        augmented_copy["case:concept:name"] = (
            "aug_" + augmented_copy["case:concept:name"].astype(str)
        )

        # If an augmented case id still collides, add a numeric suffix until unique.
        while not set(augmented_copy["case:concept:name"].unique()).isdisjoint(scarce_case_ids):
            augmented_copy["case:concept:name"] = augmented_copy["case:concept:name"] + "_1"

        return pd.concat([scarce_copy, augmented_copy], ignore_index=True)

    def _compute_trace_variant_metrics(
        self,
        full_event_log: pd.DataFrame,
        scarce_event_log: pd.DataFrame,
        scarce_plus_augmented_log: pd.DataFrame,
    ) -> dict:
        variants_full = self._get_trace_variants(full_event_log)
        variants_scarce = self._get_trace_variants(scarce_event_log)
        variants_scarce_plus_augmented = self._get_trace_variants(scarce_plus_augmented_log)

        variants_scarce_valid = variants_scarce.intersection(variants_full)
        variants_scarce_plus_augmented_valid = variants_scarce_plus_augmented.intersection(variants_full)

        variants_to_find = variants_full.difference(variants_scarce)
        variants_novel = variants_scarce_plus_augmented.difference(variants_scarce)
        variants_novel_and_valid = variants_novel.intersection(variants_full)
        variants_novel_and_invalid = variants_novel.difference(variants_full)

        precision_scarce = self._safe_div(len(variants_scarce_valid), len(variants_scarce))
        recall_scarce = self._safe_div(len(variants_scarce_valid), len(variants_full))

        precision_current = self._safe_div(
            len(variants_scarce_plus_augmented_valid),
            len(variants_scarce_plus_augmented),
        )
        recall_current = self._safe_div(
            len(variants_scarce_plus_augmented_valid),
            len(variants_full),
        )
        precision_gain = precision_current - precision_scarce
        recall_gain = recall_current - recall_scarce
        f1_scarce = self._f1(precision_scarce, recall_scarce)
        f1_current = self._f1(precision_current, recall_current)

        return {
            "counts": {
                "n_full_variants": len(variants_full),
                "n_scarce_variants": len(variants_scarce),
                "n_scarce_plus_augmented_variants": len(variants_scarce_plus_augmented),
                "n_novel_variants": len(variants_novel),
                "n_novel_valid_variants": len(variants_novel_and_valid),
                "n_novel_invalid_variants": len(variants_novel_and_invalid),
            },
            "metrics": {
                "recall_scarce": recall_scarce,
                "recall_current": recall_current,
                "recall_gain": recall_gain,
                "precision_scarce": precision_scarce,
                "precision_current": precision_current,
                "precision_gain": precision_gain,
                "precision_novel_augmented": self._safe_div(
                    len(variants_novel_and_valid),
                    len(variants_novel),
                ),
                "discovery_rate": self._safe_div(
                    len(variants_novel_and_valid),
                    len(variants_to_find),
                ),
                "error_rate_novel_augmented": 0.0
                if len(variants_novel) == 0
                else self._safe_div(
                    len(variants_novel_and_invalid),
                    len(variants_novel),
                ),
                "f1_scarce": f1_scarce,
                "f1_current": f1_current,
                "f1_gain": f1_current - f1_scarce,
            },
            "novel_valid_variants": [list(variant) for variant in sorted(variants_novel_and_valid)],
        }