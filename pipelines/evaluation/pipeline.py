import os
import typing
import pm4py
import math

from pipelines.evaluation.steps.event_log_evaluation import EventLogCharacteristicEvaluation
from pipelines.evaluation.steps.prediction_model_evaluation import PredictionModelEvaluation
from pipelines.evaluation.steps.training_process_evaluation import TrainingProcessEvaluation
from pipelines.evaluation.steps.duration_evaluation import DurationEvaluation
from pipelines.evaluation.steps.directly_follow_duration_evaluation import DirectlyFollowDurationEvaluation
from pipelines.evaluation.steps.syntactical_evaluation import SyntacticalEvaluation
from pipelines.evaluation.steps.conformance_evaluation import ConformanceEvaluation
from utils import event_log_utils
from utils.viz import PlotExporter
from tqdm import tqdm

COMPLETE_LOG = 'preprocessed.xes'
TEST_LOG = 'test.xes'
TRAIN_LOG = 'train.xes'
TEST_PREFIXES = 'test_pref.xes'
TEST_SUFFIXES = 'test_suf.xes'
GROUND_TRUTH_FILE = 'true_result.csv'

ADDITIONAL_MEASUREMENTS = 'additional_measurements.json'
DETAILED_NEXT_ACTIVITY_PREDICTION = 'detailed_next_activity_results.jsonl'
RESULT_FILE = 'result.csv'
SYSTEM_INFO = 'system_info.json'
TF_CONFIG_FILE = 'tf_config.json'


class EvaluationPipeline:

    def __init__(self, result_dir: str, evaluation_dir: str, steps: typing.List[str]):
        self._result_dir = result_dir
        self._evaluation_dir = evaluation_dir
        self._steps = []
        self.initialize_pipeline(steps)

    def collect_files(self):
        common_files = [d for d in os.listdir(self._result_dir) if os.path.isfile(os.path.join(self._result_dir, d))]
        self.check_completeness_of_common_files(common_files)

        augmentation_factors = [d for d in os.listdir(self._result_dir)
                                if os.path.isdir(os.path.join(self._result_dir, d))]
        augmentation_factors.remove('10')
        augmentation_factors.sort()

        assert self.check_completeness(augmentation_factors)

        original_train_log_path = os.path.join(self._result_dir, f'train_10.xes')
        original_train_log = pm4py.read_xes(original_train_log_path)

        test_log_path = os.path.join(self._result_dir, 'test.xes')
        test_log = pm4py.read_xes(test_log_path)

        complete_log_path = os.path.join(self._result_dir, 'preprocessed.xes')
        complete_log = pm4py.read_xes(complete_log_path)

        augmented_event_logs = []
        for augmentation_factor in augmentation_factors:
            train_log_path = os.path.join(self._result_dir, f'train_{augmentation_factor}.xes')
            train_log_df = pm4py.read_xes(train_log_path)
            augmented_event_logs.append(train_log_df)

        return original_train_log, augmented_event_logs, augmentation_factors, complete_log, test_log

    def initialize_pipeline(self, steps):
        original_train_log, augmented_event_logs, augmentation_factors, complete_log, test_log = self.collect_files()
        self._steps = []
        if 'ConformanceEvaluation' in steps:
            self._steps.append(ConformanceEvaluation(original_train_log, augmented_event_logs, augmentation_factors,
                                                     reference_log=complete_log))
        if 'SyntacticalEvaluation' in steps:
            self._steps.append(
                SyntacticalEvaluation(original_train_log, augmented_event_logs, augmentation_factors, test_log))
        if 'DirectlyFollowDurationEvaluation' in steps:
            self._steps.append(
                DirectlyFollowDurationEvaluation(original_train_log, augmented_event_logs, augmentation_factors))
        if 'TimeFeatureEvaluation' in steps:
            self._steps.append(DurationEvaluation(original_train_log, augmented_event_logs, augmentation_factors))
        if 'EventLogCharacteristicEvaluation' in steps:
            self._steps.append(
                EventLogCharacteristicEvaluation(original_train_log, augmented_event_logs, augmentation_factors))
        if 'TrainingProcessEvaluation' in steps:
            self._steps.append(TrainingProcessEvaluation(self._result_dir))
        if 'PredictionModelEvaluation' in steps:
            self._steps.append(PredictionModelEvaluation(self._result_dir))

    @staticmethod
    def get_available_steps():
        return ['ConformanceEvaluation', 'SyntacticalEvaluation',
                'DirectlyFollowDurationEvaluation', 'TimeFeatureEvaluation', 'EventLogCharacteristicEvaluation',
                'TrainingProcessEvaluation', 'PredictionModelEvaluation']

    def run(self):
        plot_exporter = PlotExporter()
        for step in tqdm(self._steps):
            step.run()
            step.print_to_console()
            step.store_results(self._evaluation_dir, plot_exporter)

    def conformance_evaluation(self):
        # Load complete preprocessed log
        preprocessed_log = pm4py.read_xes(os.path.join(self._result_dir, 'preprocessed.xes'))
        all_variants = event_log_utils.get_variants(preprocessed_log)
        print(f'Number of trace variants all: ', len(all_variants))

        # Already known trace variant (variants of the base)
        base_train_log = pm4py.read_xes(os.path.join(self._result_dir, 'train_0.xes'))
        base_variants = event_log_utils.get_variants(base_train_log)
        print(f'Number of trace variants in base: ', len(base_variants))

        # Tracevariants new in aug (all variants - base variants)
        aug_train_log = pm4py.read_xes(os.path.join(self._result_dir, 'train_12.xes'))
        aug_variants = event_log_utils.get_variants(aug_train_log)
        print(f'Number of trace variants in aug: ', len(aug_variants))

        novel_variants = aug_variants.difference(base_variants)

        # Intersection of tracevariant news with all (d.h. get valid new variants
        conformant_variants = novel_variants.intersection(all_variants)

        incorrect_variants = novel_variants - conformant_variants

        print('Conformant trace variants: ')
        for t in conformant_variants:
            print(t)

        print('Invalid trace variants:')
        for t in incorrect_variants:
            print(t)

    @staticmethod
    def get_subplot_axes(axes, n_rows, n_cols, index):
        row = math.ceil(index / n_cols) - 1
        return axes[index] if n_rows == 1 else axes[row][index % n_cols]

    def check_completeness(self, augmentation_factors: typing.List[str]) -> bool:
        if len(augmentation_factors) < 2:
            print("At least two factors are required for comparison")
            return False

        # Get the list of files for each folder
        approach_lists = [set(os.listdir(os.path.join(self._result_dir, approach))) for approach in
                          augmentation_factors]

        # Check if all file lists are the same
        return all(approach_lists[0] == approach_list for approach_list in approach_lists)

    @staticmethod
    def contains_train_string(file_names: typing.List[str]) -> bool:
        for file in file_names:
            if file.startswith('train_'):
                return True
        return False

    @staticmethod
    def check_completeness_of_common_files(common_files: typing.List[str]):
        assert COMPLETE_LOG in common_files, f'Missing {COMPLETE_LOG} file'
        assert TEST_LOG in common_files, f'Missing {TEST_LOG} file'
        assert TEST_PREFIXES in common_files, f'Missing {TEST_PREFIXES} file'
        assert TEST_SUFFIXES in common_files, f'Missing {TEST_SUFFIXES} file'
        assert GROUND_TRUTH_FILE in common_files, f'Missing {GROUND_TRUTH_FILE} file'

        assert EvaluationPipeline.contains_train_string(common_files), f'Requires at least one train_ file'

    @staticmethod
    def check_completeness_of_approach_specific_files(approach_dir: str):
        approach_files = [d for d in os.listdir(approach_dir) if os.path.isfile(os.path.join(approach_dir, d))]

        assert ADDITIONAL_MEASUREMENTS in approach_files, f'Missing {ADDITIONAL_MEASUREMENTS} file in {approach_dir}'
        # assert DETAILED_NEXT_ACTIVITY_PREDICTION in approach_files, f'Missing {DETAILED_NEXT_ACTIVITY_PREDICTION} file in {approach_dir}'
        assert RESULT_FILE in approach_files, f'Missing {RESULT_FILE} file in {approach_dir}'
        assert SYSTEM_INFO in approach_files, f'Missing {SYSTEM_INFO} file in {approach_dir}'
        assert TF_CONFIG_FILE in approach_files, f'Missing {TF_CONFIG_FILE} file in {approach_dir}'


p = EvaluationPipeline(
    r'D:\Workspace\llm-based-event-log-augmentation\data\Helpdesk_first_trial_gpt_4_af_1.2_split_0.05_with_refreshing\exp',
    r'D:\erg', EvaluationPipeline.get_available_steps())
p.run()
