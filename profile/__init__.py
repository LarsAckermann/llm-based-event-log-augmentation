import abc
import os


class AbstractProfile(abc.ABC):

    def __init__(self):
        self._WORKSPACE_DIR = ''
        self._APPROACH_DIR = ''
        self._APPROACHES = {}
        self._DATASETS = {}

    def get_approach_dir(self, name: str) -> str:
        return os.path.join(self._APPROACH_DIR, self._APPROACHES[name])