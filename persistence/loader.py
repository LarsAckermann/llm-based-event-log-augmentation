import gzip
import os
import typing
from zipfile import ZipFile

import pandas as pd
import pm4py

from pipelines.augmentation import AbstractPipelineContext
from pipelines.augmentation.step import BasePipelineStep


class Loader(BasePipelineStep):
    XES_FILE_EXTENSION = '.xes'
    ZIP_FILE_EXTENSION = '.zip'
    GZ_FILE_EXTENSION = '.gz'

    SUPPORTED_FILE_EXTENSIONS = {XES_FILE_EXTENSION, ZIP_FILE_EXTENSION, GZ_FILE_EXTENSION}

    def __init__(self, file_path: str, verbose=False):
        self._file_path = file_path
        self._verbose = verbose

    @classmethod
    def can_import_from(cls, file_path: str) -> bool:
        if len(file_path) == 0 or os.path.exists(file_path) is not True:
            return False
        extension = os.path.splitext(file_path)[-1].lower()
        if extension not in Loader.SUPPORTED_FILE_EXTENSIONS:
            return False
        return True

    @staticmethod
    def _load_from_zip_archive(file_path: str) -> pd.DataFrame:
        with ZipFile(file_path, 'r') as zipObj:
            content = zipObj.namelist()
            if len(content) == 1:
                if os.path.splitext(content[0])[-1].lower() == Loader.XES_FILE_EXTENSION:
                    zipObj.extractall(os.path.dirname(file_path))
                    return pm4py.read_xes(os.path.join(os.path.dirname(file_path), zipObj.namelist()[0]))
                raise ValueError(f'Archive {file_path} does not contain a .xes file')
            else:
                raise ValueError(f'The archive {file_path} contains no or more than one event log')

    @staticmethod
    def _load_from_gz_archive(file_path: str) -> pd.DataFrame:
        splitted = file_path.split(Loader.GZ_FILE_EXTENSION)

        if len(splitted[0].split(Loader.XES_FILE_EXTENSION)) == 2:
            with gzip.open(file_path, 'rb') as file_in:
                with open(splitted[0], 'w') as file_out:
                    for line in file_in:
                        file_out.write(line.decode('utf-8'))
            return pm4py.read_xes(splitted[0])
        else:
            raise ValueError(f'Archive {file_path} does not contain a .xes file')

    def run(self, train_aug: typing.Union[typing.List[pd.DataFrame], pd.DataFrame], context: AbstractPipelineContext,
            dry_run: bool = False) -> pd.DataFrame:
        if self._verbose:
            print(f' Load event log from {self._file_path}')
        if Loader.can_import_from(self._file_path):
            extension = os.path.splitext(self._file_path)[-1].lower()
            if extension == Loader.XES_FILE_EXTENSION:
                return pm4py.read_xes(self._file_path)
            elif extension == Loader.ZIP_FILE_EXTENSION:
                return Loader._load_from_zip_archive(self._file_path)
            else:
                return Loader._load_from_gz_archive(self._file_path)

        raise NotImplementedError(f'Could not load event log from given file {self._file_path}')

    def get_logging_content(self) -> typing.Dict | typing.List | str:
        return {
            'input path': self._file_path
        }

    @staticmethod
    def get_name() -> str:
        return 'Loader'
