from profile import AbstractProfile


class ServerProfile(AbstractProfile):

    def __init__(self):
        super().__init__()
        self._WORKSPACE_DIR = '/home/ai4-admin/workspace/llm-augmentation-pbpm'
        self._APPROACH_DIR = '/home/ai4-admin/workspace/'
        self._APPROACHES = {
            'Buksh': 'pbpm-processtransformer/main_augmentation.py',
            'Pasquadibisceglie': 'pbpm-pasquadibisceglie/main_augmentation.py',
            'Camargo': 'pbpm-camargo/main_augmentation.py',
            'Theis': 'pbpm-theis/main_augmentation.py',
            'Tax': 'pbpm-tax/main_augmentation.py',
            'Khan': 'pbpm-khan/main_augmentation.py',
            'Mauro': 'pbpm-mauro/main_augmentation.py'
        }
        self._DATASETS = {
            'BPIC15_1': '',
            'BPIC15_2': '',
            'BPIC15_3': '',
            'BPIC15_4': '',
            'BPIC15_5': '',
            'BPIC12': '',
            'BPIC13_closed_problems': '',
            'BPIC13_incidents': '',
            'BPIC17': '',
            'BPIC18': '',
            'Helpdesk': '',
            'Hospital': '',
            'NASA': '',
            'Sepsis': ''
        }




