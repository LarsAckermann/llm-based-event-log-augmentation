import yaml
import os

from pathlib import Path
from model.approach import Approach
from executor.determinism_mode import DeterminismMode, ReproducibilityMode


PBPM_APPROACHES_CONFIG_PATH = Path(__file__).parent / 'data/approaches/approaches_config.yaml'
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42


if __name__ == '__main__':
    input_dir = r'D:\LLM_Experiments\validation\input'
    output_dir = r'D:\LLM_Experiments\validation\output'

    event_logs = ['Order_to_Cash_Process', 'Form_Process']

    approaches_dir = LOCAL_APPROACHES_WORKSPACE
    with open(PBPM_APPROACHES_CONFIG_PATH, 'r') as f:
        model_config = yaml.safe_load(f)

    approaches_to_use = []
    for approach_name in model_config:
        approach = Approach.from_dict(model_config[approach_name])
        approach.dir = os.path.join(approaches_dir, approach.dir)

        approaches_to_use.append(approach)

    determinism_mode = DeterminismMode(seed=SEED, mode=ReproducibilityMode.CPU_MODE)

    print(approaches_to_use)
