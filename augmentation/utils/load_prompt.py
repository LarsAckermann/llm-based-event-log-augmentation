import os

from augmentation.experiment.prompts import TaskInitAndRefreshPrompt

CUR_DIR = os.path.dirname(os.path.realpath(__file__))
PROMPT_DIR = os.path.normpath(os.path.join(CUR_DIR, "..", "..", "res", "prompts"))


def load(prompt_path: str) -> TaskInitAndRefreshPrompt:
    file_path = os.path.join(PROMPT_DIR, prompt_path)
    with open(file_path, "r") as f:
        prompt = f.read()
        return TaskInitAndRefreshPrompt(task_prompt=prompt, refresh_prompt=prompt)
