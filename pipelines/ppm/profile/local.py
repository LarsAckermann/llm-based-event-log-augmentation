import os.path

from profile import AbstractProfile


class LocalProfile(AbstractProfile):
    approaches = {}

    def __init__(self):
        super().__init__()
        self._WORKSPACE_DIR = 'D:/Workspace/llm-augmentation-pbpm'
        self._APPROACH_DIR = 'D:/PBPM_Approaches'
        self._APPROACHES = {
            'Buksh': 'processtransformer/main_augmentation.py',
            'Pasquadibisceglie': os.path.join(self._APPROACH_DIR, 'pasquadibisceglie/main_augmentation.py'),
            'Camargo': os.path.join(self._APPROACH_DIR, 'camargo/main_augmentation.py'),
            'Theis': os.path.join(self._APPROACH_DIR, 'theis-pydream/main_augmentation.py'),
            'Tax': os.path.join(self._APPROACH_DIR, 'tax/main_augmentation.py'),
            'Khan': os.path.join(self._APPROACH_DIR, 'pbpm-khan/main_augmentation.py'),
            'Mauro': os.path.join(self._APPROACH_DIR, 'mauro/main_augmentation.py')
        }
        self._DATASETS = {
            'BPIC15_1': 'D:/Data/Real_Life_Event_Logs/BPIC15_1.xes',
            'BPIC15_2': 'D:/Data/Real_Life_Event_Logs/BPIC15_2.xes',
            'BPIC15_3': 'D:/Data/Real_Life_Event_Logs/BPIC15_3.xes',
            'BPIC15_4': 'D:/Data/Real_Life_Event_Logs/BPIC15_4.xes',
            'BPIC15_5': 'D:/Data/Real_Life_Event_Logs/BPIC15_5.xes',
            'BPIC12': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2012.xes',
            'BPIC13_closed_problems': 'D:/Data/Real_Life_Event_Logs/preprocessed.xes',
            'BPIC13_incidents': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2013_incidents.xes',
            'BPIC17': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2017.xes',
            'BPIC18': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2018.xes',
            'Helpdesk': 'D:/Data/Real_Life_Event_Logs/Helpdesk.xes',
            'Hospital': 'D:/Data/Real_Life_Event_Logs/Hospital.xes',
            'NASA': 'D:/Data/Real_Life_Event_Logs/NASA.xes',
            'Sepsis': 'D:/Data/Real_Life_Event_Logs/Sepsis.xes'
        }
