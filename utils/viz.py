import unicodedata
import re
import os
import matplotlib.pyplot as plt

from enum import Enum


class ExportFormat(Enum):
    PDF = '.pdf'
    SVG = '.svg'
    PNG = '.png'


class PlotExporter:
    def __init__(self, export_format: ExportFormat = ExportFormat.PDF):
        self._export_format = export_format

    def _slugify(self, value, allow_unicode=False):
        """
        Taken from https://github.com/django/django/blob/master/django/utils/text.py
        Convert to ASCII if 'allow_unicode' is False. Convert spaces or repeated
        dashes to single dashes. Remove characters that aren't alphanumerics,
        underscores, or hyphens. Convert to lowercase. Also strip leading and
        trailing whitespace, dashes, and underscores.
        """
        value = str(value)
        if allow_unicode:
            value = unicodedata.normalize('NFKC', value)
        else:
            value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
        value = re.sub(r'[^\w\s-]', '', value.lower())
        return re.sub(r'[-\s]+', '-', value).strip('-_')

    def export(self, figure, export_dir: str, file_name: str, silent_mode: bool = True):
        if silent_mode:
            self._save_plot(export_dir, file_name, figure)
        else:
            plt.show()

    def _save_plot(self, export_dir: str, file_name: str, figure):
        if export_dir is not None:
            os.makedirs(export_dir, exist_ok=True)
            file_name = self._slugify(file_name)
            figure.figure.savefig(os.path.join(export_dir, f'{file_name}{self._export_format.value}'))