import os

from augmentation.experiment.prompts import TaskInitAndRefreshPrompt

CUR_DIR = os.path.dirname(os.path.realpath(__file__))
PROMPT_DIR = os.path.normpath(os.path.join(CUR_DIR, "..", "..", "res"))


def load_file_content(prompt_path: str) -> str:
    file_path = os.path.join(PROMPT_DIR, prompt_path)
    with open(file_path, "r") as f:
        return f.read()


def load(prompt_path: str) -> TaskInitAndRefreshPrompt:
    prompt = load_file_content(prompt_path)
    return TaskInitAndRefreshPrompt(task_prompt=prompt, refresh_prompt=prompt)
