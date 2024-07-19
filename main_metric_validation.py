import os
import yaml

from pathlib import Path

from pipelines.metric_validation.pipeline import MetricValidationPipeline
from creator.groundtruth_creator import PredictionTask, TimeUnit
from model.approach import Approach
from executor.determinism_mode import DeterminismMode, ReproducibilityMode


PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


if __name__ == '__main__':

    input_dir = r'D:\LLM_Experiments\ablation_studies\augmentation_factor\input'
    output_dir = r'D:\LLM_Experiments\ablation_studies\augmentation_factor\output'

    event_logs = [
        'Form_Process']
  #   'Helpdesk']

    approaches_dir = LOCAL_APPROACHES_WORKSPACE
    with open(PBPM_APPROACHES_CONFIG_PATH, 'r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = DeterminismMode(seed=SEED, mode=ReproducibilityMode.CPU_MODE)

    for event_log in event_logs:
        print(f'\t{event_log}')
        source_event_log_dir = os.path.join(input_dir, event_log)
        target_event_log_dir = os.path.join(output_dir, event_log)

        validation_pipeline = MetricValidationPipeline(
            input_dir=source_event_log_dir,
            output_dir=target_event_log_dir,
            min_pref_length=2,
            training_size=0.7,
            approaches=approaches_to_use,
            prediction_tasks=[PredictionTask.NEXT_ACTIVITY_PREDICTION, PredictionTask.NEXT_TIMESTAMP_PREDICTION],
            time_unit=TimeUnit.DAYS,
            determinism=determinism_mode
        )

        validation_pipeline.run()




