import argparse
import os
import typing
import yaml

from creator.groundtruth_creator import PredictionTask, TimeUnit
from pipelines.ppm.approach import Approach
from pathlib import Path

from pipelines.ppm.executor.determinism_mode import DeterminismMode, ReproducibilityMode
from pipelines.ppm.pipeline import PpmPipeline


PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


def get_parser() -> argparse.ArgumentParser:
    """
        Create argument parser and return parser.

        Returns:
        parser
    """

    parser = argparse.ArgumentParser(description='LLM Based Event Log Augmentation - PBPM Evaluation')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--local',
                        action=argparse.BooleanOptionalAction)
    parser.add_argument('--determinism',
                        action=argparse.BooleanOptionalAction)

    return parser


def run_ppm_pipeline(input_dir: str,
                     output_dir: str,
                     approaches: typing.List[Approach],
                     min_pref_length: int = 2,
                     training_size: float = 0.7,
                     determinism: DeterminismMode = None):
    assert os.path.exists(input_dir), f'The given directory {input_dir} does not exist'

    os.makedirs(output_dir, exist_ok=True)

    ppm_pipeline = PpmPipeline(
        input_dir=input_dir,
        min_pref_length=min_pref_length,
        training_size=training_size,
        approaches=approaches,
        prediction_tasks=[PredictionTask.NEXT_ACTIVITY_PREDICTION, PredictionTask.NEXT_TIMESTAMP_PREDICTION],
        time_unit=TimeUnit.DAYS,
        determinism=determinism,
        output_dir=output_dir
    )

    ppm_pipeline.run()


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()

    if args.local:
        approaches_dir = LOCAL_APPROACHES_WORKSPACE
    else:
        approaches_dir = SERVER_APPROACHES_WORKSPACE

    with PBPM_APPROACHES_CONFIG_PATH.open('r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = None
    if args.determinism is not None:
        determinism_mode = DeterminismMode(seed=SEED,
                                           mode=ReproducibilityMode.CPU_MODE)

    run_ppm_pipeline(input_dir=args.input_dir,
                     output_dir=args.output_dir,
                     approaches=approaches_to_use,
                     determinism=determinism_mode)
