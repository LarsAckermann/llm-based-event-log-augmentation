import pandas as pd
import typing
from utils import event_log_utils
from pipelines.evaluation.steps.evaluation_step import BaseEvaluationPipelineStep


class SyntacticalEvaluation(BaseEvaluationPipelineStep):

    def run(self, original_event_log: pd.DataFrame,
            augmented_event_logs: typing.List[pd.DataFrame],
            augmentation_factors: typing.List[str], test_event_log: pd.DataFrame) -> typing.Dict:

        assert len(augmented_event_logs) == len(augmentation_factors), f'Number of augmented event logs and ' \
                                                                       f'augmentation factors must be identical, ' \
                                                                       f'but was {len(augmented_event_logs)} ' \
                                                                       f'and {len(augmentation_factors)}'

        valid_train_activities = event_log_utils.get_activities(original_event_log)
        valid_test_activities = event_log_utils.get_activities(test_event_log)

        test_only_activities = valid_test_activities.difference(valid_train_activities)

        valid_activities = valid_train_activities.union(valid_test_activities)

        results = {}
        for event_log, aug_factor in zip(augmented_event_logs, augmentation_factors):
            n_traces = event_log_utils.get_num_traces(event_log)
            only_valid_activities, invalid_activity_traces = self.check_activity_correctness(event_log,
                                                                                             valid_activities)
            _, invalid_ordered_traces = self.check_event_order(event_log)
            used_test_only_activities = self.used_test_only_activities(event_log, test_only_activities)
            empty_traces = self.check_emptiness(event_log)
            result = {
                'n_traces': n_traces,
                'only_valid_activities': only_valid_activities,
                'invalid_activity_traces': invalid_activity_traces,
                'used_test_only_activities': used_test_only_activities,
                'n_empty_traces': len(empty_traces),
                'empty_traces': empty_traces,
                'n_invalid_ordered_traces': len(invalid_ordered_traces),
                'invalid_ordered_traces': invalid_ordered_traces
            }
            results[aug_factor] = result

        self.print_to_console(results)
        return results

    @staticmethod
    def print_to_console(results):
        template = 'Augmentation Factor {aug_factor}: ' \
                   '\n\t Used only valid activities: {only_valid_activities}' \
                   '\n\t Traces with invalid activities: {invalid_activity_traces}' \
                   '\n\t Used test only activities: {used_test_only_activities}' \
                   '\n\t Empty traces: {n_empty_traces} / {n_traces}' \
                   '\n\t Empty traces: {empty_traces}' \
                   '\n\t Traces with incorrect timestamp: {n_invalid_ordered_traces} / {n_traces}' \
                   '\n\t Traces with incorrect order: {invalid_ordered_traces} ' \
                   '\n########################################\n'

        report = ''
        for aug_factor in results.keys():
            instantiated_template = template.format(
                aug_factor=aug_factor,
                only_valid_activities=results[aug_factor]['only_valid_activities'],
                invalid_activity_traces=results[aug_factor]['invalid_activity_traces'],
                used_test_only_activities=results[aug_factor]['used_test_only_activities'],
                n_empty_traces=results[aug_factor]['n_empty_traces'],
                n_traces=results[aug_factor]['n_traces'],
                empty_traces=results[aug_factor]['empty_traces'],
                n_invalid_ordered_traces=results[aug_factor]['n_invalid_ordered_traces'],
                invalid_ordered_traces=results[aug_factor]['invalid_ordered_traces']
            )

            report = report + instantiated_template

        print(report)

    @staticmethod
    def check_activity_correctness(event_log: pd.DataFrame,
                                   valid_activities: typing.Set[str]) -> typing.Tuple[bool, typing.List]:
        violations = []
        if set(event_log['concept:name'].unique()).issubset(valid_activities):
            return True, violations
        else:
            event_log_grouped = event_log.groupby('case:concept:name')
            for case_id, trace in event_log_grouped:
                for _, event in trace.iterrows():
                    if event['concept:name'] not in valid_activities:
                        violations.append(case_id)
                        break
            return False, violations

    @staticmethod
    def check_event_order(event_log: pd.DataFrame):
        violations = []
        event_log_grouped = event_log.groupby('case:concept:name')
        for case_id, trace in event_log_grouped:
            for i, (_, event) in enumerate(trace.iterrows()):
                current_timestamp = event['time:timestamp']
                if i + 1 < len(trace):
                    next_timestamp = trace.iloc[i + 1]['time:timestamp']
                    if (next_timestamp - current_timestamp).total_seconds() < 0:
                        violations.append(case_id)
                        break

        if len(violations) == 0:
            return True, violations
        return False, violations

    @staticmethod
    def used_test_only_activities(event_log: pd.DataFrame, test_only_activities: typing.Set[str]) -> typing.Set[str]:
        return set(event_log['concept:name'].unique()).intersection(test_only_activities)

    @staticmethod
    def check_emptiness(event_log: pd.DataFrame) -> typing.List:
        return [case_id for case_id, x in event_log.groupby('case:concept:name') if len(x) == 0]

    @staticmethod
    def get_name(self) -> str:
        return 'SyntacticalEvaluation'
