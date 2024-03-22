import json
import os
import typing


class ConfigLogger:

    def __init__(self, storage: str):
        super().__init__()
        self._storage = storage
        basedir = os.path.dirname(storage)
        if not os.path.exists(basedir):
            os.makedirs(basedir)
        with open(storage, mode='w', encoding="utf8") as f:
            json.dump({}, f)

    def log(self, config_to_log: typing.Dict | typing.List | str, config_to_log_key: str):
        with open(self._storage, "r", encoding="utf8") as log:
            current_content = json.load(log)

        current_content.update({
            config_to_log_key: config_to_log
        })
        with open(self._storage, "w", encoding="utf8") as log:
            json.dump(current_content, log, indent=4)
